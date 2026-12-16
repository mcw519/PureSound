"""Offline moving-source rendering in a static room.

Each coherent path (direct sound and image reflections up to the scene's
order) is split into a short path filter and a travel time.  The filter —
spreading, directivity, wall reflection, obstacle insertion loss — is
evaluated every 40 ms at the source's emission-time pose and interpolated on
the 10 ms geometry grid.  The travel time is applied as a continuous
emission-to-reception time map read with a band-limited fractional delay, so
Doppler and arrival times follow the motion without frame switching.  The
diffuse late field is the project's energy-matched PathEvent-FDN coupling
evaluated at poses along each path and blended between them.  The algorithm,
its references and limits are documented in
``docs/algorithms/audio/dynamic_scene.md``.
"""

from __future__ import annotations

from collections import OrderedDict
from copy import copy, deepcopy
import json
from dataclasses import asdict, dataclass, replace
from typing import Callable
import hashlib

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import fftconvolve

from puresound.audio.rir.scene.device import DeviceSettings
from puresound.audio.rir.render.device import (
    DEVICE_PROCESSING_POLICY,
    DEVICE_REFERENCE_POLICY,
    device_reference,
    process_device,
)
from puresound.audio.rir.path_events import (
    generate_scene_shoebox_path_events,
    material_absorption_relaxation_models,
    receiver_support_reflector,
    render_path_events,
)
from puresound.audio.rir.path_events.band_filter import BAND_FILTER_TAPS
from puresound.audio.rir.path_events.geometry import shoebox_image_position
from puresound.audio.rir.path_events.fractional_delay import (
    WINDOWED_SINC_BETA,
    WINDOWED_SINC_HALF_WIDTH,
    fractional_read,
    windowed_sinc_kernel,
)
from puresound.audio.rir.scene.openings import opening_state, opening_tracks, panel_geometry
from puresound.audio.rir.physics.propagation import air_adjusted_rt60_s, make_path_air_absorption_filter
from puresound.audio.rir.render.coupling import (
    PATH_EVENT_FDN_COUPLING_POLICY,
    couple_path_event_rir_with_fdn,
    transition_samples,
)
from puresound.audio.rir.render.dynamic_sampling import adaptive_grid, filter_frames, resolve_screen_filters
from puresound.audio.rir.render.directional_decay import estimate_directional_decay
from puresound.audio.rir.scene.dynamic import MAX_SPEED_M_S, TALKER_ROLES, DynamicRenderSettings, DynamicSceneSpec
from puresound.audio.rir.scene.schema import Pose

DYNAMIC_RENDER_VERSION = "puresound.dynamic_geometric_fdn.v2.1"
EARLY_WINDOW_S = 0.05
DIRECT_WINDOW_S = 0.006
# How long after its direct sound each reference type keeps a source's
# arrivals, as training's wav_apply_rir does; None keeps everything and 0
# nothing (the anechoic reference is the dry signal moved to the arrival).
REFERENCE_WINDOWS_S = {
    "early": EARLY_WINDOW_S,
    "direct": DIRECT_WINDOW_S,
    "full": None,
    "anechoic": 0.0,
}
LEGACY_SETTINGS = DynamicRenderSettings()
# Version the acoustic path, optional modal model and reference processing
# independently. A device reference change need not change microphone audio.
V2_RENDER_VERSION = "puresound.dynamic_geometric_fdn.v2.4"
ACOUSTIC_REFERENCE_POLICY = "puresound.acoustic_reference.v1"


def near_weights(distance, radius=1.0):
    """Raised cosine across a 0.2 metre band centred on the near boundary."""
    x = np.clip((np.asarray(distance) - (radius - 0.1)) / 0.2, 0, 1)
    return 0.5 * (1 + np.cos(np.pi * x))


def transport(signals, delay_samples, length, *, block_size=4096):
    """Move emitted samples to their reception times.

    ``delay_samples[e]`` is the travel time of the sample emitted at ``e``;
    output sample ``r`` reads the emission instant ``e`` solving
    ``e + delay(e) = r`` with a windowed-sinc fractional read.  No energy
    Jacobian is applied: at walking speeds (Mach < 0.006) the Doppler
    amplitude factor is below 0.05 dB.
    """
    values = np.asarray(signals, dtype=np.float64)
    delay = np.broadcast_to(np.asarray(delay_samples, dtype=np.float64), values.shape[-1:])
    if np.ptp(delay) == 0.0:
        # A constant delay is a time-invariant filter: convolve with its kernel.
        start, kernel = windowed_sinc_kernel(float(delay[0]))
        moved = np.zeros(values.shape[:-1] + (length,))
        if start >= length:
            return moved
        full = fftconvolve(np.atleast_2d(values), kernel[None, :], axes=-1)
        lo, hi = max(start, 0), min(length, start + full.shape[-1])
        moved.reshape(-1, length)[:, lo:hi] = full[:, lo - start : hi - start]
        return moved
    received = np.arange(values.shape[-1], dtype=np.float64) + delay
    if np.any(np.diff(received) <= 0):
        raise ValueError("non-monotone propagation time map")
    return fractional_read(
        values, _emission_positions(received, length), block_size=block_size
    )


@dataclass
class DynamicSceneRender:
    """The microphone mixture, each source at the microphone (``stems``), each
    source's reference of the scene's RIR type (``reference_stems``), and the
    three references a model is scored against: ``target`` (target talkers),
    ``speech`` (every talker) and ``near`` (talkers in the near region).
    With a device stage, ``mixture`` is its output and ``ideal_mixture`` its
    input. The scoring tracks (``references``, ``reference_stems``) include
    device filtering and gain. The acoustic tracks retain the windowed room
    response before electronics. Ideal renders share both sets of arrays.
    A stored regression case may contain only the scored tracks."""

    mixture: np.ndarray
    stems: dict[str, np.ndarray]
    reference_stems: dict[str, np.ndarray]
    references: dict[str, np.ndarray]
    timeline: dict
    metadata: dict
    source_audio: dict[str, np.ndarray]
    ideal_mixture: np.ndarray | None = None
    acoustic_references: dict[str, np.ndarray] | None = None
    acoustic_reference_stems: dict[str, np.ndarray] | None = None

    @property
    def device_references(self) -> dict[str, np.ndarray] | None:
        """Scoring references when the device stage is present."""
        if self.metadata.get("reference_domain") == "device":
            return self.references
        return None

    @property
    def device_reference_stems(self) -> dict[str, np.ndarray] | None:
        if self.device_references is not None and self.reference_stems:
            return self.reference_stems
        return None

    def audio(self):
        tracks = {
            "input": self.mixture,
            **({"ideal": self.ideal_mixture} if self.ideal_mixture is not None else {}),
            **{f"source-{k}": v for k, v in self.stems.items()},
            **{f"reference-source-{k}": v for k, v in self.reference_stems.items()},
            **{f"reference-{k}": v for k, v in self.references.items()},
        }
        # Preserve the public scoring keys. Only export a second set when
        # electronics were applied and the pre-device audio is available.
        if self.device_references is not None:
            for key, signal in (self.acoustic_references or {}).items():
                tracks[f"acoustic-reference-{key}"] = signal
            for key, signal in (self.acoustic_reference_stems or {}).items():
                tracks[f"acoustic-reference-source-{key}"] = signal
        return tracks


class DynamicRenderCache:
    """Bounded, serial reuse within one job. Never share between requests."""

    def __init__(self, max_stems=16):
        if type(max_stems) is not int or max_stems < 1:
            raise ValueError("max_stems must be positive")
        self.max_stems = max_stems
        self._stems = OrderedDict()
        self._context = None

    def context(self, spec, settings, rt60, length, block_size):
        shared = spec.to_dict()
        sources = shared.pop("sources")
        shared.pop("device", None)
        shared["key_times"] = sorted({
            key["time_s"] for source in sources for key in source["keyframes"]
        })
        if settings.adaptive_sampling:
            shared["motion"] = [
                (s["source_id"], s["keyframes"], s.get("trajectory", "linear")) for s in sources
            ]
        # Deserialization may convert integral coordinates to equal floats.
        # Compare by value and retain a snapshot independent of the caller.
        if self._context is None or self._context.signature != shared:
            self.clear()
            context = _RenderContext(spec, settings, rt60, length, block_size)
            context.signature = deepcopy(shared)
            context.paths = OrderedDict()
            context.filters = OrderedDict()
            self._context = context
        # Keep the per-render scene and chunk size out of the shared state.
        context = copy(self._context)
        context.spec = spec
        context.block_size = block_size
        return context

    def clear(self):
        self._stems.clear()
        self._context = None

    def source(self, context, source, dry, seed, notify, digest):
        # All source keyframe times contribute to the shared geometry grid.
        # The other sources' gains and trajectories do not affect this stem.
        key = (digest, seed, json.dumps(asdict(source), sort_keys=True))
        if key not in self._stems:
            result = _render_source(context, source, dry, seed, notify)
            if len(self._stems) >= self.max_stems:
                self._stems.popitem(last=False)
            self._stems[key] = result
        else:
            self._stems.move_to_end(key)
            notify(1, "reflections")
        return self._stems[key]


def _mix_stems(spec, length, stems, reference_stems, near_stems):
    """Apply one limiter gain to all tracks and build role references."""
    mixture = sum(stems.values(), np.zeros(length))
    gain = min(1.0, 0.95 / max(np.max(np.abs(mixture)), 1e-12))
    for group in (stems, reference_stems, near_stems):
        for key in group:
            group[key] = (group[key] * gain).astype(np.float32)
    mixture = sum(stems.values(), np.zeros(length, dtype=np.float32))

    def total(group, roles):
        keys = [s.source_id for s in spec.sources if s.role in roles]
        return sum((group[k] for k in keys), np.zeros(length, dtype=np.float32))

    references = {
        "target": total(reference_stems, ("target",)),
        "speech": total(reference_stems, TALKER_ROLES),
        "near": total(near_stems, TALKER_ROLES),
    }
    return mixture, gain, references


def render_dynamic_scene(
    spec: DynamicSceneSpec,
    assets: dict[str, np.ndarray],
    *,
    progress: Callable[[float, str], None] | None = None,
    block_size: int = 4096,
    cache: DynamicRenderCache | None = None,
    path_observer: Callable | None = None,
) -> DynamicSceneRender:
    """Render 16 kHz mono source assets; source audio is never looped implicitly.

    Travel times follow the geometry every 10 ms; path filters are evaluated
    every 40 ms and interpolated. ``block_size`` bounds read temporaries
    without changing the resulting audio.
    """
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be positive")
    if path_observer is not None and cache is not None:
        raise ValueError("individual path capture needs an uncached render")
    notify = progress or (lambda value, phase: None)
    notify(0, "geometry")
    sr = spec.sample_rate
    n = int(round(spec.duration_s * sr))
    environment = spec.room.environment
    v2 = spec.rir_algorithm == "v2"
    settings = spec.render_settings if v2 else LEGACY_SETTINGS
    air_absorption = not v2 or settings.air_absorption
    # Material decay plus air absorption, the target the static FDN backends use.
    rt60 = {
        float(k): air_adjusted_rt60_s(
            float(v),
            float(k),
            float(environment.sound_speed_m_s),
            temperature_c=float(environment.temperature_c),
            relative_humidity_percent=float(environment.relative_humidity_percent),
            pressure_pa=float(environment.pressure_pa),
        ) if air_absorption else float(v)
        for k, v in spec.room.predicted_octave_rt60_s(
            [125, 250, 500, 1000, 2000, 4000], include_transmission=v2,
        ).items()
    }
    if max(rt60.values()) > 10:
        raise ValueError("room decay exceeds the supported 10 second tail")
    sound_speed = environment.sound_speed_m_s
    diagonal_delay = np.linalg.norm(spec.room.dimensions_m) / sound_speed
    boundary_tail_s = settings.boundary_tail_ms / 1000
    if v2 and air_absorption:
        boundary_tail_s += (settings.air_filter_taps // 2) / sr
    max_path_delay = max(max(3, spec.max_order + 1) * diagonal_delay, diagonal_delay + boundary_tail_s)
    tail = max(max(rt60.values()) if spec.late_reverb else 0, boundary_tail_s)
    length = n + int(np.ceil((tail + max_path_delay) * sr)) + 4
    make_context = cache.context if cache is not None else _RenderContext
    context = make_context(spec, settings, rt60, length, block_size)
    context.path_observer = path_observer
    stems, reference_stems, near_stems, timeline = {}, {}, {}, {}
    hashes, source_audio, seeds = {}, {}, {}
    channel_gains = dict(zip((source.transducer_id for source in spec.room.sources),
                             spec.room.transducer_channel_gains(reference_source_spl_db=65.0))) if v2 else {}
    for si, source in enumerate(spec.sources):
        raw = np.asarray(assets[source.asset_id], dtype=np.float32).astype(np.float64)
        if raw.ndim != 1 or not np.isfinite(raw).all() or raw.size > 120 * sr:
            raise ValueError("assets must be finite mono audio of at most two minutes")
        source_audio[source.asset_id] = raw.astype(np.float32)
        hashes[source.asset_id] = hashlib.sha256(
            raw.astype("<f4").tobytes()
        ).hexdigest()
        # The optional correlated field shares the scene seed across sources.
        seeds[source.source_id] = int(
            np.random.SeedSequence([spec.seed, si]).generate_state(1)[0] & 0x7FFFFFFF
        )
        if settings.spatial_late_correlation:
            seeds[source.source_id] = spec.seed
        low, high = si / len(spec.sources), (si + 1) / len(spec.sources)
        # A cache entry represents a unit source gain. Apply the requested
        # gain before mixing, preserving the original uncached reference path.
        unit = replace(source, gain_db=0.0) if cache is not None else source
        args = (
            context,
            unit,
            _emission(spec, unit, raw, n) * channel_gains.get(source.source_id, 1.0),
            seeds[source.source_id],
            lambda value, phase: notify(low + value * (high - low), phase),
        )
        if cache is None:
            rendered = _render_source(*args)
        else:
            rendered = cache.source(*args, hashes[source.asset_id])
        for group, track in ((stems, "full"), (reference_stems, "reference"), (near_stems, "near")):
            samples = rendered[track]
            if cache is not None and source.gain_db:
                samples = samples * 10 ** (source.gain_db / 20)
            group[source.source_id] = samples
        timeline[source.source_id] = (
            deepcopy(rendered["timeline"]) if cache is not None else rendered["timeline"]
        )
    mixture, gain, references = _mix_stems(spec, length, stems, reference_stems, near_stems)
    metadata = {
        "renderer": V2_RENDER_VERSION if v2 else DYNAMIC_RENDER_VERSION,
        "rir_algorithm": spec.rir_algorithm,
        "render_settings": asdict(settings),
        "scene": spec.to_dict(),
        "sample_rate": sr,
        "source_duration_s": spec.duration_s,
        "speech_playback": "complete_clips_only; repeat fits whole clips then silence",
        "duration_s": length / sr,
        "tail_s": (length - n) / sr,
        "max_propagation_and_predelay_s": max_path_delay,
        "input_gain": gain,
        "asset_hashes": hashes,
        "geometry_step_s": settings.geometry_step_ms / 1000,
        "path_filter_step_s": settings.path_filter_step_ms / 1000,
        "reference_rir": spec.reference_rir,
        "reference_policy": ACOUSTIC_REFERENCE_POLICY,
        "reference_domain": "acoustic",
        "reference_window_domain": "acoustic",
        "reference_window_s": REFERENCE_WINDOWS_S[spec.reference_rir],
        "fractional_delay": (
            f"kaiser_windowed_sinc_{2 * WINDOWED_SINC_HALF_WIDTH}"
            f"_beta{WINDOWED_SINC_BETA:g}"
        ),
        "occlusion_model": settings.occlusion,
        "source_directivity": {
            tr.transducer_id: tr.directivity_id for tr in spec.room.sources
        },
        "late_field": (
            "energy-matched PathEvent-FDN coupling at poses along each path, "
            "blended with energy-preserving weights"
            if spec.late_reverb
            else "none"
        ),
        "late_coupling_policy": PATH_EVENT_FDN_COUPLING_POLICY,
        "late_field_path_order": settings.late_field_order,
        "late_pose_spacing": {"metres": settings.late_pose_spacing_m, "degrees": settings.late_pose_turn_deg},
        "mixing_time_s": settings.mixing_time_ms / 1000,
        "transition_s": settings.transition_ms / 1000,
        "fdn_seeds": seeds,
        "wave_solver": False,
        "rt60_s": dict(rt60),
    }
    if settings.adaptive_sampling:
        metadata["sampling_policy"] = "puresound.motion_adaptive.v1"
    if spec.late_reverb and (settings.band_energy_compensation or settings.spatial_late_correlation):
        from puresound.audio.rir.render.dynamic_late import (
            BAND_INTERPOLATION_POLICY, SPATIAL_CORRELATION_POLICY,
        )
        if settings.band_energy_compensation:
            metadata["late_interpolation_policy"] = BAND_INTERPOLATION_POLICY
        if settings.spatial_late_correlation:
            metadata["late_spatial_policy"] = SPATIAL_CORRELATION_POLICY
    if spec.max_order > 2:
        metadata["early_path_pruning"] = {
            "active": context.prune_early,
            "order": spec.max_order,
            "transition_end_samples": context.transition[1],
        }
    if context.modal is not None:
        from .dynamic_modal import MODAL_MODEL_VERSION

        metadata["hybrid_modal"] = {
            "model": MODAL_MODEL_VERSION,
            "crossover": "causal_linkwitz_riley_fourth_order",
            "crossover_hz": settings.modal_crossover_hz,
            "frequencies_hz": context.modal.frequencies.tolist(),
            "decay_rates_s_inv": context.modal.decay.tolist(),
            "truncated": context.modal.truncated,
        }
    # The 6/50 ms windows have already been applied to each emission.
    # A causal microphone filter can ring past them. Preserve both signals.
    acoustic_references, acoustic_reference_stems = references, reference_stems
    ideal = None
    if spec.device != DeviceSettings():
        ideal = mixture
        mixture, gain = process_device(
            ideal.copy(), sr, spec.device, spec.seed, return_gain=True
        )
        # The references stay the talkers inside the input: the device's
        # filters, gain and the AGC gain the mixture produced, without the
        # noise and non-linear stages the model is to remove.
        references, reference_stems = (
            {k: device_reference(v, sr, spec.device, gain) for k, v in group.items()}
            for group in (acoustic_references, acoustic_reference_stems)
        )
        metadata["device_policy"] = DEVICE_PROCESSING_POLICY
        metadata["reference_policy"] = DEVICE_REFERENCE_POLICY
        metadata["reference_domain"] = "device"
    if context.receiver:
        timeline_receiver = {"receiver": context.receiver.pose_at(context.times).tolist()}
    else:
        timeline_receiver = {}
    return DynamicSceneRender(
        mixture,
        stems,
        reference_stems,
        references,
        {"times_s": context.times.tolist(), "sources": timeline, **timeline_receiver},
        metadata,
        source_audio,
        ideal,
        acoustic_references=acoustic_references,
        acoustic_reference_stems=acoustic_reference_stems,
    )


class _RenderContext:
    """Per-scene constants and helpers shared by every source."""

    def __init__(self, spec, settings, rt60, length, block_size):
        self.paths = self.filters = None
        self.spec = spec
        self.settings = settings
        self.modal = None
        if settings.hybrid_modal and spec.late_reverb:
            from .dynamic_modal import modal_bank

            self.modal = modal_bank(spec.room, settings.modal_crossover_hz, settings.modal_limit)
        self.rt60 = dict(rt60)
        self.length = length
        self.block_size = block_size
        self.sr = spec.sample_rate
        self.sound_speed = spec.room.environment.sound_speed_m_s
        self.mic = np.array(spec.room.mic_pos)
        self.times = np.unique(
            np.r_[
                np.arange(0, spec.duration_s, settings.geometry_step_ms / 1000),
                spec.duration_s,
                [k.time_s for s in spec.sources for k in s.keyframes],
            ]
        )
        if settings.adaptive_sampling:
            self.times, self.crossings = adaptive_grid(spec)
        self.openings = opening_tracks(spec)
        self.opening_times = {k.time_s for k in spec.opening_keyframes}
        if self.openings:
            self.times = np.union1d(self.times, sorted(self.opening_times))
        self.receiver = spec.receiver_track() if spec.receiver_keyframes else None
        if self.receiver:
            self.times = np.union1d(self.times, [k.time_s for k in spec.receiver_keyframes])
        self.boundary_tail = int(settings.boundary_tail_ms / 1000 * self.sr)
        air_tail = settings.air_filter_taps // 2 if spec.rir_algorithm == "v2" and settings.air_absorption else 0
        self.taps = self.boundary_tail + BAND_FILTER_TAPS + air_tail + 4
        # Filtered signals run one filter length past the source end.
        # Leave room for the LR4 impulse tail even with short wall filters.
        self.hybrid = self.modal is not None and bool(len(self.modal.indices))
        self.filter_span = max(self.taps, round(EARLY_WINDOW_S * self.sr)) if self.hybrid else self.taps
        self.filtered_length = int(round(spec.duration_s * self.sr)) + self.filter_span
        self.boundaries, _ = material_absorption_relaxation_models(
            spec.room, rir_algorithm=spec.rir_algorithm, reference_frequency_hz=settings.admittance_reference_hz,
        )
        self.surface_models = {
            s.surface_id: self.boundaries[s.boundary] for s in spec.room.surfaces
        }
        self.propagation_filter = None
        if spec.rir_algorithm == "v2":
            if (support := receiver_support_reflector(spec.room)) is not None:
                self.surface_models[support[1]] = support[2]
            if settings.air_absorption:
                env = spec.room.environment
                self.propagation_filter = make_path_air_absorption_filter(
                    self.sr, temperature_c=env.temperature_c,
                    relative_humidity_percent=env.relative_humidity_percent, pressure_pa=env.pressure_pa,
                    num_taps=settings.air_filter_taps,
                )
        origin = max(10 * self.taps, int(self.sr * (settings.mixing_time_ms + settings.transition_ms) / 1000) + 1)
        _, start, end = transition_samples(
            2 * origin, self.sr, origin, settings.mixing_time_ms / 1000, settings.transition_ms / 1000,
        )
        self.transition = (start - origin, end - origin)
        self.prune_early = settings.prune_early_paths and spec.late_reverb and spec.max_order > 2

    def reception(self, images, times):
        """Solve c * delay = |image(emission) - mic(emission + delay)|."""
        delay = np.linalg.norm(images - self.mic, axis=1) / self.sound_speed
        if self.receiver is None:
            return delay, None
        for _ in range(6):
            mic = self.receiver.pose_at(times + delay)
            delay = np.linalg.norm(images - mic[:, :3], axis=1) / self.sound_speed
        return delay, mic

    def events_at(self, source, state, max_order=None, receiver=None, panels=()):
        """Path events of ``source`` at pose ``(x, y, z, yaw, pitch)``."""
        order = self.spec.max_order if max_order is None else max_order
        prune = self.prune_early and max_order is None
        key = (source.source_id, order, prune, panels, tuple(state), None if receiver is None else tuple(receiver))
        if self.paths is not None and key in self.paths:
            self.paths.move_to_end(key)
            return self.paths[key]
        transducers = list(self.spec.room.sources)
        index = next(
            i
            for i, tr in enumerate(transducers)
            if tr.transducer_id == source.source_id
        )
        transducers[index] = replace(
            transducers[index],
            pose=Pose(state[:3].tolist(), [float(state[3]), float(state[4]), 0]),
        )
        receivers = self.spec.room.receivers
        if receiver is not None:
            receivers = [replace(receivers[0], pose=Pose(receiver[:3].tolist(), [*receiver[3:], 0]))]
        room = replace(self.spec.room, sources=transducers, receivers=receivers)
        if panels:
            room = replace(room, objects=panel_geometry(room.objects, panels))
        if (receiver is not None or panels) and (support := receiver_support_reflector(room)) is not None:
            self.surface_models[support[1]] = support[2]
        maximum_distance = None
        if prune:
            # Receiver geometry is evaluated at direct arrival. During the
            # transition it can approach an image by at most vmax * duration.
            mic = self.mic if receiver is None else receiver[:3]
            reach = (self.sound_speed + MAX_SPEED_M_S) * (self.transition[1] + 1) / self.sr
            maximum_distance = np.linalg.norm(state[:3] - mic) + reach
        events = generate_scene_shoebox_path_events(
            room,
            maximum_distance_m=maximum_distance,
            panel_openings=panels,
            source_index=index,
            max_order=order,
            occlusion_model="fresnel_kirchhoff" if self.settings.occlusion == "fresnel_kirchhoff" else "visibility",
            resolve_object_visibility=self.settings.occlusion != "none",
            include_scene_interactions=self.settings.occlusion in ("interactions", "prism"),
            prism_diffraction=self.settings.occlusion == "prism",
            rir_algorithm=self.spec.rir_algorithm,
            boundary_admittance_models=self.boundaries,
        ).events
        if self.paths is not None:
            if len(self.paths) >= 128:
                self.paths.popitem(last=False)
            self.paths[key] = events
        return events

    def early_weight(self, offsets):
        """The coupling's equal-power early weight ``offsets`` samples after
        the direct arrival (1 everywhere without a late field)."""
        if not self.spec.late_reverb:
            return np.ones_like(offsets)
        start, end = self.transition
        phase = np.clip((offsets - start) / (end - start), 0.0, 1.0)
        return np.cos(0.5 * np.pi * phase)


def near_speech_shares(spec, render):
    """Mean near weight per talker, weighted by emitted sample energy.

    Reuse the renderer's actual grid (including moving receivers), clip timing
    and loop fades. A silent talker has no preferred stress direction.
    """
    n = int(round(spec.duration_s * spec.sample_rate))
    times = np.arange(n) / spec.sample_rate
    grid = render.timeline["times_s"]
    shares = {}
    for source in spec.sources:
        if source.role not in TALKER_ROLES:
            continue
        raw = render.source_audio[source.asset_id].astype(np.float64)
        power = np.square(_emission(spec, source, raw, n))
        total = power.sum()
        weights = render.timeline["sources"][source.source_id]["near_weight"]
        share = (power * np.interp(times, grid, weights)).sum() / total if total else 0.5
        # Roundoff at the cosine midpoint must not flip a talker by 180°.
        shares[source.source_id] = 0.5 if abs(share - 0.5) < 1e-12 else float(share)
    return shares


def _emission(spec, source, raw, n):
    """Place complete speech clips; noise may fill a partial final cycle.

    Speech that cannot fit even once is an editing error, not permission to
    cut an utterance. After the last complete repetition the source is quiet;
    propagation and reverberation still render normally over the tail.
    """
    sr = spec.sample_rate
    dry = np.zeros(n)
    start = int(round(source.start_s * sr))
    available = n - start
    speech = source.role in TALKER_ROLES
    if speech and len(raw) > available:
        raise ValueError(
            f"{source.source_id}: complete speech clip needs "
            f"{len(raw) / sr:.3f} s after its start; only {available / sr:.3f} s "
            "remain. Increase scene duration, move the start earlier, or choose "
            "a shorter complete recording."
        )
    count = min(len(raw), n - start)
    emission = raw[:count]
    if source.repeat and raw.size:
        # Repetition is explicit in the scene. Taper loop seams without
        # normalizing source energy or changing the saved original asset.
        cycle = raw.copy()
        ramp = min(int(0.01 * sr), len(cycle) // 2)
        if ramp:
            fade = 0.5 - 0.5 * np.cos(np.pi * np.arange(ramp) / ramp)
            cycle[:ramp] *= fade
            cycle[-ramp:] *= fade[::-1]
        count = (available // len(raw)) * len(raw) if speech else available
        emission = np.resize(cycle, count)
    dry[start : start + count] = emission * 10 ** (source.gain_db / 20)
    return dry


def _render_source(context, source, dry, seed, notify):
    """One source at the microphone: its full stem, its reference of the
    scene's RIR type, and that reference weighted by the near region."""
    spec, sr, times = context.spec, context.sr, context.times
    window = REFERENCE_WINDOWS_S[spec.reference_rir]
    pose = source.pose_at(times)
    distance = np.linalg.norm(pose[:, :3] - context.mic, axis=1)
    direct = distance / context.sound_speed * sr
    receivers = None
    if context.receiver:
        distance = np.linalg.norm(pose[:, :3] - context.receiver.pose_at(times)[:, :3], axis=1)
        delay, receivers = context.reception(pose[:, :3], times)
        direct = delay * sr
    weight = (
        near_weights(distance, spec.near_radius_m)
        if source.role in TALKER_ROLES
        else np.zeros(len(times))
    )
    emitted = np.zeros(context.filtered_length)
    emitted[: len(dry)] = dry
    emission_times = np.arange(context.filtered_length) / sr
    weighted = emitted * np.interp(emission_times, times, weight)
    near_active = bool(np.any(weighted))
    direct_delay = np.interp(emission_times, times, direct)

    # A path keeps its identity (type and image order) along the trajectory;
    # the order in which a second-order path meets its two walls can swap as
    # the source moves, so it is not part of the identity.  The filter is
    # evaluated on update frames and interpolated between them; the image
    # position is affine in source position for shoebox images. Eased
    # motion needs interpolation by distance along the segment, not time.
    update = _update_frames(context, source)
    events_by_pose, tracks = {}, {}
    for count, j in enumerate(update):
        key = tuple(np.round(pose[j], 9))
        receiver = None if receivers is None else receivers[j]
        if receiver is not None:
            key += tuple(receiver)
        panels = opening_state(context.openings, times[j])
        key += panels
        if key not in events_by_pose:
            events_by_pose[key] = context.events_at(source, pose[j], receiver=receiver, panels=panels)
        for event in events_by_pose[key]:
            # Object and support bounces have no shoebox image order.
            # Preserve their distinct paths even at the same update instant.
            identity = (event.path_type, tuple(event.image_order_xyz) or event.event_id)
            tracks.setdefault(identity, {})[j] = (key, event)
        notify(0.3 * (count + 1) / len(update), "geometry")

    # The filter changes linearly between update frames, so those frames are
    # the cross-fade knots; the last kernel holds over the filter tail.
    knots = np.r_[np.round(times[update] * sr).astype(int), context.filtered_length]
    inputs = _SegmentFilter(np.stack([emitted, weighted]), knots, context.filter_span)
    out = np.zeros((3, context.length))
    kernels_by_pose = {} if context.filters is None else context.filters
    # Refinement of a direct-ray shadow should not change the interpolation
    # grid of unrelated reflected paths. Their own filters and propagation
    # times follow the motion grid, including keyframes.
    reflection_grid = np.ones(len(times), dtype=bool)
    if context.settings.adaptive_sampling:
        extra = set().union(*context.crossings.values())
        extra.difference_update(k.time_s for s in spec.sources for k in s.keyframes)
        extra.difference_update(k.time_s for k in spec.receiver_keyframes)
        extra.difference_update(context.opening_times)
        reflection_grid = np.array([t not in extra or abs(t*200-round(t*200)) < 1e-8 for t in times])
        reflection_grid[[0, -1]] = True
    for pi, slots in enumerate(tracks.values()):
        reflected = next(iter(slots.values()))[1].path_type != "direct"
        if reflected and not reflection_grid.all():
            slots = {j: record for j, record in slots.items() if reflection_grid[j]}
            if not slots:
                continue
        occupied = np.array(sorted(slots))
        images = np.array(
            [
                (context.mic if receivers is None else receivers[j, :3])
                - slots[j][1].distance_m * np.asarray(slots[j][1].arrival_direction_unit)
                for j in occupied
            ]
        )
        image_track = np.stack(
            [np.interp(times, times[occupied], images[:, axis]) for axis in range(3)],
            axis=1,
        )
        if source.trajectory != "linear" and len(occupied) > 1:
            # For specular shoebox paths the image is a signed translation
            # of the source. Interpolate by the actual fraction traversed.
            right = np.clip(np.searchsorted(occupied, np.arange(len(times))), 1, len(occupied)-1)
            a, b = occupied[right-1], occupied[right]
            segment = pose[b, :3] - pose[a, :3]
            fraction = np.sum((pose[:, :3]-pose[a, :3])*segment, axis=1)
            fraction /= np.maximum(np.sum(segment**2, axis=1), 1e-20)
            image_track = images[right-1] + np.clip(fraction, 0, 1)[:,None] * (images[right]-images[right-1])
        image_order = next(iter(slots.values()))[1].image_order_xyz
        if spec.max_order > 2 and image_order:
            # Exact image positions remain defined even outside the retained
            # time range, so pruning cannot drag the last delay into a gap.
            image_track = shoebox_image_position(
                pose[:, :3], np.asarray(spec.room.dimensions_m), image_order
            )
        delays = context.reception(image_track, times)[0] * sr
        if reflected and not reflection_grid.all():
            delays = np.interp(times, times[reflection_grid], delays[reflection_grid])
        update_kernels = np.zeros((len(update), context.taps))
        for row, j in enumerate(update):
            if j not in slots:
                continue
            key, event = slots[j]
            cache_key = (source.source_id, event.event_id, tuple(pose[j]), key)
            if context.filters is not None:
                if cache_key in kernels_by_pose:
                    kernels_by_pose.move_to_end(cache_key)
                elif len(kernels_by_pose) >= 2048:
                    kernels_by_pose.popitem(last=False)
            if cache_key not in kernels_by_pose:
                kernels_by_pose[cache_key] = render_path_events(
                    [event],
                    sample_rate_hz=sr,
                    num_samples=context.taps,
                    include_propagation_delay=False,
                    surface_admittance_models=context.surface_models,
                    maximum_boundary_filter_tail_samples=context.boundary_tail,
                    propagation_filter=context.propagation_filter,
                )
            update_kernels[row] = kernels_by_pose[cache_key]
        if context.settings.adaptive_sampling and context.settings.occlusion == "fresnel_kirchhoff":
            resolve_screen_filters(
                times[update], update_kernels, context.crossings[source.source_id],
                {k.time_s for k in (*source.keyframes, *spec.receiver_keyframes)} | context.opening_times,
            )
        # A missing object route means the current geometry no longer supports
        # it. Only shoebox images have removable edge/corner singularities.
        if image_order:
            present = np.isin(update, occupied)
            if context.prune_early:
                # Retain zeros outside the early window. Bridge only true
                # edge/corner degeneracies inside it.
                present |= delays[update] - direct[update] >= context.transition[1]
            _bridge_gaps(update_kernels, times[update], present)
        after_direct = (
            delays[update, None]
            + np.arange(context.taps)[None, :]
            - direct[update, None]
        )
        coherent = update_kernels * context.early_weight(after_direct)
        if not np.any(coherent):
            continue
        if context.hybrid and window:
            from .dynamic_modal import windowed_kernel

            reference = windowed_kernel(coherent, context, window, low=None)
            relative = delays[update, None] - direct[update, None]
            reference *= relative + np.arange(reference.shape[-1]) < window * sr
        else:
            reference = coherent if window is None else coherent * (after_direct < window * sr)
        if reflected and not reflection_grid.all():
            for kernels in (coherent, reference):
                _bridge_gaps(kernels, times[update], reflection_grid[update])
        coherent = np.vstack([coherent, coherent[-1:]])
        reference = np.vstack([reference, reference[-1:]])
        filtered_full = inputs.apply(0, coherent)
        # With a late field the coherent part fades out 32 ms after the direct
        # sound, so an early (or full) reference usually equals it.
        same = np.array_equal(reference, coherent)
        channels = [filtered_full]
        if not same and np.any(reference):
            channels.append(inputs.apply(0, reference))
        if near_active and np.any(reference):
            channels.append(inputs.apply(1, reference))
        moved = transport(
            np.stack(channels),
            np.interp(emission_times, times, delays),
            context.length,
            block_size=context.block_size,
        )
        if context.path_observer is not None:
            # The observer is for frozen-pose inspection, before late sound,
            # optional crossover, device processing and the common limiter.
            context.path_observer(next(iter(slots.values()))[1], moved[0])
        out[0] += moved[0]
        if same:
            out[1] += moved[0]
        elif np.any(reference):
            out[1] += moved[1]
        if near_active and np.any(reference):
            out[2] += moved[-1]
        notify(0.3 + 0.6 * (pi + 1) / len(tracks), "reflections")
    if spec.late_reverb:
        notify(0.9, "reverberation")
        if not context.hybrid:
            out += _late_field(context, source, emitted, weighted, direct_delay, seed, window)
        else:
            from .dynamic_modal import blend_hybrid, moving_modal_tail

            excitation = transport(
                np.stack([emitted, weighted]), direct_delay, context.length, block_size=context.block_size
            )
            positions = _emission_positions(np.arange(context.filtered_length) + direct_delay, context.length)
            diffuse = _late_field(context, source, emitted, weighted, direct_delay, seed, window, excitation)
            modal = moving_modal_tail(
                context, source, excitation, positions, window,
                lambda progress: notify(0.92 + 0.07 * progress, "reverberation"),
            )
            out = blend_hybrid(context, out, modal, diffuse)
    if spec.reference_rir == "anechoic":
        dry_at_arrival = transport(
            np.stack([emitted, weighted]), direct_delay, context.length, block_size=context.block_size
        )
        out[1] += dry_at_arrival[0]
        out[2] += dry_at_arrival[1]
    return {
        "full": out[0],
        "reference": out[1],
        "near": out[2],
        "timeline": {
            "poses": pose.tolist(),
            "distance_m": distance.tolist(),
            "near_weight": weight.tolist(),
            "role": source.role,
        },
    }


def _late_field(context, source, emitted, weighted, direct_delay, seed, window, excitation=None):
    """Diffuse field from coupled responses along the path, blended on input.

    At poses along the path (the keyframes, plus enough between them that
    neighbours are at most 1 m and 45 degrees apart) the static PathEvent RIR
    is coupled to an FDN whose tail energy follows the room's RT60
    (``couple_path_event_rir_with_fdn``); its diffuse component, re-timed to
    start at the direct arrival, is that pose's late response.  An emitted
    sample drives the two responses around its emission time with linear
    weights rescaled so the blend's energy, too, is linear between them:
    neighbouring responses are only partly correlated, and plain linear
    weights would lose up to 3 dB half-way.  Returns the full, reference and
    near-reference contributions; the references keep the field's first
    ``window`` seconds after the direct sound (all of it for None).
    """
    sr, settings = context.sr, context.settings
    v2 = context.spec.rir_algorithm == "v2"
    times, poses = _late_poses(source, settings)
    spatial = v2 and settings.spatial_late_correlation
    moving_spatial = False
    if context.openings:
        times = np.union1d(times, sorted(context.opening_times | {0.0}))
        poses = source.pose_at(times)
    receivers = None
    if context.receiver:
        receive_times, receive_poses = _late_poses(context.receiver, settings)
        moving_spatial = spatial and len(receive_times) > 1
        if not moving_spatial:
            times = np.union1d(times, receive_times)
            poses = source.pose_at(times)
        _, receivers = context.reception(poses[:, :3], times)
    duration = max(context.rt60.values())
    if v2:
        duration = max(duration, (settings.mixing_time_ms + settings.transition_ms) / 1000)
    response_length = int(np.ceil(duration * sr)) + context.taps
    directional_decay = None
    if v2 and settings.directional_decay:
        room = context.spec.room
        source_index = next(i for i, transducer in enumerate(room.sources) if transducer.transducer_id == source.source_id)
        directional_decay = estimate_directional_decay(
            room, sample_rate=sr, duration_s=response_length / sr,
            centers_hz=tuple(context.rt60), filter_order=settings.fdn_filter_order,
            minimum_center_hz=500.0, source_index=source_index, surface_models=context.surface_models,
            include_scattering=True, air_absorption=settings.air_absorption,
        )
    responses = []
    for i, state in enumerate(poses):
        receiver = None if receivers is None else receivers[i]
        mic = context.mic if receiver is None else receiver[:3]
        arrival = np.linalg.norm(state[:3] - mic) / context.sound_speed * sr
        start = int(np.floor(arrival)) if v2 else int(round(arrival))
        events = context.events_at(source, state, settings.late_field_order, receiver, opening_state(context.openings, times[i]))
        if not events:
            responses.append(np.zeros(response_length))
            continue
        if spatial:
            # Calibrate the shared pressure field before receiver projection.
            events = [replace(event, receiver_directivity_gain=1.0) for event in events]
        direct_visible = any(event.path_type == "direct" for event in events)
        rir = render_path_events(
            events,
            sample_rate_hz=sr,
            num_samples=start + response_length,
            fractional_delay="arrival_safe_sinc" if v2 and direct_visible else "windowed_sinc",
            surface_admittance_models=context.surface_models,
            maximum_boundary_filter_tail_samples=context.boundary_tail,
            propagation_filter=context.propagation_filter,
        )
        diffuse = couple_path_event_rir_with_fdn(
            rir,
            sr,
            start,
            context.rt60,
            mixing_time_s=settings.mixing_time_ms / 1000,
            transition_duration_s=settings.transition_ms / 1000,
            delay_line_count=settings.fdn_delay_lines,
            filter_order=settings.fdn_filter_order,
            directional_decay=directional_decay,
            rir_algorithm=context.spec.rir_algorithm,
            seed=context.spec.seed if spatial else seed,
        ).diffuse_component
        responses.append(
            fractional_read(diffuse, np.arange(response_length) + arrival)
        )
    received = np.arange(context.filtered_length) + direct_delay
    if excitation is None:
        excitation = transport(
            np.stack([emitted, weighted]),
            direct_delay,
            context.length,
            block_size=context.block_size,
        )
    positions = _emission_positions(received, context.length)
    def reference_kernel(kernel):
        if window is None:
            return kernel
        if context.hybrid:
            from .dynamic_modal import windowed_kernel

            return windowed_kernel(kernel, context, window, low=False)
        return kernel[:round(window * sr)]

    if moving_spatial:
        from puresound.audio.rir.render.dynamic_late import render_moving_spatial_late

        transducer = next(t for t in context.spec.room.sources if t.transducer_id == source.source_id)
        sensor = context.spec.room.receivers[0]
        return render_moving_spatial_late(
            excitation, positions, times * sr, responses, poses,
            receive_times * sr, receive_poses, receivers,
            sample_rate=sr, sound_speed=context.sound_speed, seed=context.spec.seed,
            source_pattern=transducer.directivity_id, receiver_pattern=sensor.directivity_id,
            window=window, reference_kernel=reference_kernel, compensate=settings.band_energy_compensation, blend_weights=_blend_weights,
        )
    pressure = None
    if spatial:
        from puresound.audio.rir.render.dynamic_late import spatial_responses

        transducer = next(t for t in context.spec.room.sources if t.transducer_id == source.source_id)
        sensor = context.spec.room.receivers[0]
        if receivers is None:
            stationary = [*sensor.pose.position_m, *sensor.pose.orientation_ypr_deg[:2]]
            receivers = np.broadcast_to(stationary, (len(poses), 5))
        responses, pressure = spatial_responses(
            responses, poses, sr, sound_speed=context.sound_speed,
            seed=context.spec.seed, directivity=transducer.directivity_id,
            receivers=receivers, receiver_pattern=sensor.directivity_id, return_pressure=True,
        )
    if v2 and settings.band_energy_compensation:
        from puresound.audio.rir.render.dynamic_late import render_band_compensated

        return render_band_compensated(
            excitation, positions, times * sr,
            responses, sr, window, _blend_weights, pressure=pressure, reference_kernel=reference_kernel,
        )
    shares = _blend_weights(
        positions, times * sr,
        responses if pressure is None else pressure,
    )
    out = np.zeros((3, context.length))
    for response, (support, share) in zip(responses, shares):
        if not np.any(share):
            continue
        drives = np.zeros_like(excitation)
        drives[:, support] = excitation[:, support] * share[None, :]
        drive, drive_near = drives
        out[0] += fftconvolve(drive, response)[: context.length]
        kept = reference_kernel(response)
        if not kept.size:
            continue
        out[1] += fftconvolve(drive, kept)[: context.length]
        out[2] += fftconvolve(drive_near, kept)[: context.length]
    return out


def _late_poses(source, settings):
    """Times and poses for late responses: every keyframe, and evenly spaced
    poses between two keyframes that move or turn far apart."""
    keys = source.keyframes
    if all((k.position_m, k.yaw_deg, k.pitch_deg) ==
           (keys[0].position_m, keys[0].yaw_deg, keys[0].pitch_deg) for k in keys[1:]):
        times = np.array([keys[0].time_s])
        return times, source.pose_at(times)
    times = []
    for a, b in zip(keys, keys[1:]):
        moved = np.linalg.norm(np.subtract(b.position_m, a.position_m))
        turned = max(
            abs((b.yaw_deg - a.yaw_deg + 180.0) % 360.0 - 180.0),
            abs((b.pitch_deg - a.pitch_deg + 180.0) % 360.0 - 180.0),
        )
        steps = max(
            1,
            int(np.ceil(source.peak_speed_factor * moved / settings.late_pose_spacing_m)),
            int(np.ceil(source.peak_speed_factor * turned / settings.late_pose_turn_deg)),
        )
        times.extend(np.linspace(a.time_s, b.time_s, steps + 1)[:-1])
    times = np.array([*times, keys[-1].time_s])
    return times, source.pose_at(times)


def _blend_weights(positions, knots, responses):
    """Return (support slice, weights) for each response at sorted positions.

    Adjacent responses share energy-compensated linear weights, held past the
    endpoints. Each position contributes to at most two supports, bounding
    weight storage by twice the number of positions regardless of pose count.
    """
    if len(responses) == 1:
        return [(slice(0, len(positions)), np.ones_like(positions))]
    energy = np.array([np.dot(r, r) for r in responses])
    cross = np.array([np.dot(a, b) for a, b in zip(responses, responses[1:])])
    index = np.clip(np.searchsorted(knots, positions, side="right") - 1, 0, len(knots) - 2)
    u = np.clip((positions - knots[index]) / (knots[index + 1] - knots[index]), 0.0, 1.0)
    e0, e1, c = energy[index], energy[index + 1], cross[index]
    plain = (1 - u) ** 2 * e0 + u**2 * e1 + 2 * u * (1 - u) * c
    floor = 0.25 * ((1 - u) ** 2 * e0 + u**2 * e1)
    scale = np.sqrt(((1 - u) * e0 + u * e1) / np.maximum(plain, np.maximum(floor, 1e-30)))
    shares = []
    for k in range(len(responses)):
        start = int(np.searchsorted(index, max(0, k - 1), side="left"))
        stop = int(np.searchsorted(index, min(k, len(responses) - 2), side="right"))
        support = slice(start, stop)
        left = index[support] == k
        share = np.where(left, 1 - u[support], u[support]) * scale[support]
        shares.append((support, share))
    return shares


def _bridge_gaps(kernels, times, present):
    """Interpolate rows missing between present ones: a path drops out of one
    update frame only where its reflection point sits exactly on an edge."""
    rows = np.flatnonzero(present)
    gaps = np.flatnonzero(~present)
    gaps = gaps[(gaps > rows[0]) & (gaps < rows[-1])] if rows.size else gaps[:0]
    if not gaps.size:
        return
    upper = rows[np.searchsorted(rows, gaps)]
    lower = rows[np.searchsorted(rows, gaps) - 1]
    fraction = ((times[gaps] - times[lower]) / (times[upper] - times[lower]))[:, None]
    kernels[gaps] = kernels[lower] * (1 - fraction) + kernels[upper] * fraction


def _update_frames(context, source):
    """Filter update frames, including the last frame and keyframe instants."""
    times, settings = context.times, context.settings
    receiver_keys = np.searchsorted(times, [k.time_s for k in context.spec.receiver_keyframes])
    if context.openings:
        receiver_keys = np.union1d(receiver_keys, np.searchsorted(times, sorted(context.opening_times)))
    if settings.adaptive_sampling:
        return np.union1d(filter_frames(context, source), receiver_keys)
    if context.spec.rir_algorithm == "v2":
        offsets = np.arange(0, times[-1], settings.path_filter_step_ms / 1000)
        scheduled = np.searchsorted(times, offsets - 1e-9)
    else:
        stride = max(1, int(round(settings.path_filter_step_ms / settings.geometry_step_ms)))
        scheduled = np.arange(0, len(times), stride)
    keyframes = np.searchsorted(times, [k.time_s for k in source.keyframes])
    return np.unique(
        np.r_[scheduled, len(times) - 1, keyframes, receiver_keys]
    )


class _SegmentFilter:
    """Overlap-save filtering whose FIR changes linearly between knots.

    Segment ``j`` spans ``[knots[j], knots[j + 1])`` and cross-fades the
    outputs of kernels ``j`` and ``j + 1``; because filtering is linear in the
    taps this equals filtering with linearly interpolated taps.  The input
    segments are transformed once and shared by every path.
    """

    def __init__(self, signals, knots, taps):
        self.signals = signals
        self.length = signals.shape[1]
        starts, stops = knots[:-1], np.minimum(knots[1:], self.length)
        keep = stops > starts
        self.rows = np.flatnonzero(keep)
        starts, counts = starts[keep], (stops - starts)[keep]
        self.size = next_fast_len(int(counts.max()) + taps - 1)
        index = starts[:, None] - (taps - 1) + np.arange(self.size)[None, :]
        inside = (index >= 0) & (index < self.length)
        segments = np.where(
            inside[None], signals[:, np.clip(index, 0, self.length - 1)], 0.0
        )
        self.spectra = rfft(segments, axis=-1)
        within = np.arange(self.size)[None, :] - (taps - 1)
        self.mask = (within >= 0) & (within < counts[:, None])
        self.fade = np.where(self.mask, within / counts[:, None], 0.0)
        self.target = (starts[:, None] + within)[self.mask]

    def apply(self, signal_index, kernels):
        """Filter input ``signal_index`` with one kernel row per knot."""
        if np.all(kernels == kernels[0]):
            return fftconvolve(self.signals[signal_index], kernels[0])[: self.length]
        response = rfft(kernels, n=self.size, axis=-1)
        spectra = self.spectra[signal_index]
        first = irfft(spectra * response[self.rows], n=self.size, axis=-1)
        second = irfft(spectra * response[self.rows + 1], n=self.size, axis=-1)
        out = np.zeros(self.length)
        out[self.target] = (first + self.fade * (second - first))[self.mask]
        return out


def _emission_positions(received, length):
    """Emission instant of each output sample; constant delay off the ends."""
    output = np.arange(length, dtype=np.float64)
    emitted = np.arange(received.size, dtype=np.float64)
    positions = np.interp(output, received, emitted)
    before, after = output < received[0], output > received[-1]
    positions[before] = output[before] - received[0]
    positions[after] = emitted[-1] + output[after] - received[-1]
    return positions
