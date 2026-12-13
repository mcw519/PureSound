"""Bounded acoustic snapshots of moving shoebox scenes without audio assets."""

from dataclasses import replace
from math import exp, isfinite, log, log10, pi

import numpy as np

from puresound.audio.rir.path_events.generator import generate_scene_shoebox_path_events
from puresound.audio.rir.path_events.geometry import segment_intersects_scene_object
from puresound.audio.rir.path_events.schema import material_absorption_relaxation_models
from puresound.audio.rir.path_events.surface_scattering import surface_profiles
from puresound.audio.rir.physics.propagation import atmospheric_absorption_db_per_m
from puresound.audio.rir.render.dynamic import LEGACY_SETTINGS
from puresound.audio.rir.render.dynamic_modal import modal_bank
from puresound.audio.rir.scene.dynamic import MIN_MIC_DISTANCE_M, DynamicSceneSpec
from puresound.audio.rir.scene.openings import (
    opening_state,
    opening_tracks,
    panel_geometry,
)
from puresound.audio.rir.scene.schema import Pose

MAX_MAP_SIZE = 17
MAX_MAP_ORDER = 2
MIN_DB = -120.0
MODE_LIMIT_HZ = 250.0


def _path_powers(events, frequency, air_loss, transition):
    """Sum mean-square pressures by path, ignoring inter-path interference phase."""
    direct_power = reflected_power = 0.0
    for event in events:
        if not event.visible:
            continue
        gain = (
            abs(event.gain_spectrum.at(frequency))
            * event.source_directivity_gain
            * event.receiver_directivity_gain
        )
        if event.band_gain is not None:
            gain *= float(
                np.interp(
                    frequency, event.band_gain.frequencies_hz, event.band_gain.magnitude
                )
            )
        power = gain**2 * 10 ** (-air_loss * event.distance_m / 10)
        # A transmission path uses the unobstructed distance and represents
        # the direct wave after passing through a panel.
        if event.path_type in ("direct", "transmission"):
            direct_power += power
        else:
            if transition is not None:
                start, end = transition
                phase = np.clip((event.delay_s - start) / (end - start), 0.0, 1.0)
                power *= float(np.cos(pi / 2 * phase)) ** 2
            reflected_power += power
    return direct_power, reflected_power


def _db(power):
    return max(MIN_DB, 10 * log10(power)) if power > 0 else MIN_DB


def _mode_slice(room, positions, frequency):
    if frequency > MODE_LIMIT_HZ or not positions.size:
        return (None, None)
    bank = modal_bank(room, MODE_LIMIT_HZ / 1.3, 512)
    if not bank.frequencies.size or (
        bank.truncated and frequency > bank.frequencies[-1]
    ):
        return (None, None)
    frequency_index = np.argmin(abs(bank.frequencies - frequency))
    actual_frequency = bank.frequencies[frequency_index]
    same_frequency = np.isclose(bank.frequencies, actual_frequency, rtol=0, atol=1e-8)
    # Degenerate modes share a frequency. Report their normalized combined
    # envelope, independent of the order in which modal indices were found.
    shapes = bank.shapes(positions)[:, same_frequency]
    return float(actual_frequency), np.sqrt(np.mean(shapes**2, axis=1))


def acoustic_map(
    spec: DynamicSceneSpec,
    time_s: float,
    source_id: str,
    frequency_hz: float,
    size: int = 9,
) -> dict:
    """Sample the scene at one emission time on a horizontal receiver grid.

    The relative levels use equal dry power per started source with source
    and transducer gains. DRR estimates use finite-order early paths and an
    optional isotropic diffuse proxy. They describe acoustic transfer, and
    do not use source recordings, device processing, or enhancement models.
    """
    if (
        type(time_s) not in (int, float)
        or not isfinite(time_s)
        or not 0 <= time_s <= spec.duration_s
    ):
        raise ValueError("map time must be within the scene")
    if (
        type(frequency_hz) not in (int, float)
        or not isfinite(frequency_hz)
        or not 0 < frequency_hz < spec.sample_rate / 2
    ):
        raise ValueError("map frequency must be positive and below Nyquist")
    if type(size) is not int or not 3 <= size <= MAX_MAP_SIZE:
        raise ValueError(f"map size must be an integer from 3 to {MAX_MAP_SIZE}")
    sources = {source.source_id: source for source in spec.sources}
    if not isinstance(source_id, str) or source_id not in sources:
        raise ValueError("unknown map source")

    room = spec.room
    receiver = room.receivers[0]
    mic_pose = spec.receiver_track().pose_at(time_s)
    azimuth, elevation = map(float, mic_pose[3:5])
    height = float(mic_pose[2])
    # Cell centers stay strictly inside the shoebox.
    samples = (np.arange(size) + 0.5) / size
    xs = (samples * room.dimensions_m[0]).tolist()
    ys = (samples * room.dimensions_m[1]).tolist()
    positions = np.asarray([(x, y, height) for y in ys for x in xs])
    openings = opening_state(opening_tracks(spec), time_s)
    objects = panel_geometry(room.objects, openings)
    v2 = spec.rir_algorithm == "v2"
    settings = spec.render_settings if v2 else LEGACY_SETTINGS
    active_sources = {
        key for key, source in sources.items() if source.start_s <= time_s
    }
    evaluated = active_sources | {source_id}
    transducers = []
    for source in room.sources:
        pose = sources[source.transducer_id].pose_at(time_s)
        transducers.append(
            replace(source, pose=Pose(pose[:3].tolist(), [*pose[3:], 0]))
        )
    settings_order = min(spec.max_order, MAX_MAP_ORDER)
    boundaries, _ = material_absorption_relaxation_models(
        room,
        rir_algorithm=spec.rir_algorithm,
        reference_frequency_hz=settings.admittance_reference_hz,
    )
    scattering = surface_profiles(room) if settings.surface_scattering else None
    channel_gains = (
        room.transducer_channel_gains(reference_source_spl_db=65.0)
        if v2
        else np.ones(len(transducers))
    )
    strengths = {
        source.transducer_id: float(gain) ** 2
        * 10 ** (sources[source.transducer_id].gain_db / 10)
        for source, gain in zip(transducers, channel_gains)
    }
    environment = room.environment
    sound_speed = float(environment.sound_speed_m_s)
    decay_rate = late_scale = air_loss = 0.0
    transition_relative = None
    if v2 and settings.air_absorption:
        air_loss = float(
            atmospheric_absorption_db_per_m(
                frequency_hz,
                temperature_c=environment.temperature_c,
                relative_humidity_percent=environment.relative_humidity_percent,
                pressure_pa=environment.pressure_pa,
            )
        )
    if spec.late_reverb:
        transition_relative = (
            (settings.mixing_time_ms - settings.transition_ms / 2) / 1000,
            (settings.mixing_time_ms + settings.transition_ms / 2) / 1000,
        )
        rt60 = next(
            iter(
                room.predicted_octave_rt60_s(
                    [frequency_hz], include_transmission=v2
                ).values()
            )
        )
        # Image density 4πr²/V multiplied by the squared 1/r spreading
        # gives 4πc/V per second. Integrate its exponential decay from the
        # transition midpoint. This diffuse proxy assumes omni radiation.
        decay_rate = log(10) * (6 / rt60 + air_loss * sound_speed / 10)
        late_scale = (
            4 * pi * sound_speed / (float(np.prod(room.dimensions_m)) * decay_rate)
        )
    interaction_mode = settings.occlusion in ("interactions", "prism")
    results = {
        key: [[None for _ in xs] for _ in ys]
        for key in ("levels_db", "snr_db", "drr_db", "occlusion", "mode")
    }

    mode_hz, mode = _mode_slice(room, positions, frequency_hz)
    selected = next(s for s in transducers if s.transducer_id == source_id)
    for index, point in enumerate(positions):
        if any(obj.contains_point(point) for obj in objects):
            continue
        row, column = divmod(index, size)
        if mode is not None:
            results["mode"][row][column] = float(mode[index])
        if any(
            np.linalg.norm(point - source.pose.position_m) < MIN_MIC_DISTANCE_M - 1e-9
            for source in transducers
            if source.transducer_id in evaluated
        ):
            continue
        results["occlusion"][row][column] = int(
            any(
                segment_intersects_scene_object(selected.pose.position_m, point, obj)
                for obj in objects
            )
        )
        if source_id not in active_sources:
            continue
        snapshot = replace(
            room,
            sources=transducers,
            objects=objects,
            receivers=[
                replace(receiver, pose=Pose(point.tolist(), [azimuth, elevation, 0]))
            ],
        )
        direct = reverberant = interference = 0.0
        for source_index, source in enumerate(transducers):
            key = source.transducer_id
            if key not in active_sources:
                continue
            travel_time = (
                float(np.linalg.norm(point - source.pose.position_m)) / sound_speed
            )
            transition = None
            if transition_relative is not None:
                start, end = transition_relative
                transition = (travel_time + start, travel_time + end)
            events = generate_scene_shoebox_path_events(
                snapshot,
                source_index=source_index,
                max_order=settings_order,
                panel_openings=openings,
                resolve_object_visibility=settings.occlusion != "none",
                occlusion_model=(
                    "fresnel_kirchhoff"
                    if settings.occlusion == "fresnel_kirchhoff"
                    else "visibility"
                ),
                include_scene_interactions=interaction_mode,
                prism_diffraction=settings.occlusion == "prism",
                scattering_profiles=scattering,
                scattering_branch_count=settings.scattering_branches,
                rir_algorithm=spec.rir_algorithm,
                boundary_admittance_models=boundaries,
                reflection_frequencies_hz=(frequency_hz,),
            ).events
            direct_power, reflection_power = _path_powers(
                events, frequency_hz, air_loss, transition
            )
            diffuse = late_scale * exp(
                -decay_rate * (travel_time + settings.mixing_time_ms / 1000)
            )
            if key == source_id:
                direct = strengths[key] * direct_power
                reverberant = strengths[key] * (reflection_power + diffuse)
            else:
                interference += strengths[key] * (
                    direct_power + reflection_power + diffuse
                )
        level = direct + reverberant
        results["levels_db"][row][column] = _db(level)
        if interference > 0:
            results["snr_db"][row][column] = _db(level / interference)
        if reverberant > 0:
            results["drr_db"][row][column] = _db(direct / reverberant)

    return {
        "x_m": xs,
        "y_m": ys,
        "z_m": height,
        "mode_hz": mode_hz,
        **results,
        "method": {
            "id": "puresound.acoustic_map.v1",
            "frequency_hz": frequency_hz,
            "time_s": time_s,
            "source_id": source_id,
            "max_order": settings_order,
            "active_sources": sorted(active_sources),
            "occlusion": "geometric straight-ray prism intersection (0 clear, 1 blocked)",
            "levels": "incoherent path power relative to unit pressure at 1 m, equal dry power and configured gains",
            "snr": "selected source power over other started sources, no asset analysis",
            "drr": "direct plus through-panel power over reflected and diffracted power, with isotropic Sabine tail if enabled",
            "mode": "nearest rigid shoebox mode from up to 512 modes through 250 Hz, combined RMS for equal frequencies",
            "late_reverb": spec.late_reverb,
            "floor_db": MIN_DB,
        },
    }
