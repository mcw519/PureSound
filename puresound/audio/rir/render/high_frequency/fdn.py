"""High-frequency backend: coherent PathEvent early field, multiband FDN tail.

Subclasses the PathEvent backend and replaces the sparse late field with a
deterministic feedback-delay-network tail, crossfaded at the estimated mixing
time.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from itertools import count
from typing import Any, Optional

import numpy as np

from puresound.audio.rir.contracts import HybridRIRConfig
from puresound.audio.rir.path_events import receiver_support_reflector
from puresound.audio.rir.path_events.fractional_delay import WINDOWED_SINC_HALF_WIDTH
from puresound.audio.rir.path_events.geometry import (
    nearest_shoebox_image_distance,
    shoebox_first_image_above_order_distance,
)
from puresound.audio.rir.path_events.renderer import render_path_events
from puresound.audio.rir.path_events.schema import NormalizedAdmittanceModel, PathEventSet
from puresound.audio.rir.render.high_frequency.path_event import (
    PathEventHighFrequencyBackend,
)
from puresound.audio.rir.scene.sampling import HybridRIRScene
from puresound.audio.rir.scene.schema import RoomSceneV2
from puresound.audio.rir.physics.propagation import air_adjusted_rt60_s
from puresound.audio.rir.render.coupling import (
    PATH_EVENT_FDN_COUPLING_POLICY,
    couple_path_event_rir_with_fdn,
    transition_samples,
)
from puresound.audio.rir.render.directional_decay import estimate_directional_decay
from puresound.audio.rir.metrics import valid_octave_centers


@dataclass
class PathEventFDNHighFrequencyBackend(PathEventHighFrequencyBackend):
    """Opt-in PathEvent early / deterministic multiband-FDN late backend."""

    _LATE_PATH_AIR_ABSORPTION_POLICY = (
        "FDN_RT60_adds_sound_speed_times_atmospheric_loss"
    )

    mixing_time_s: float = 0.024
    transition_duration_s: float = 0.016
    delay_line_count: int = 16
    fdn_seed: int = 20260731
    fdn_filter_order: int = 4
    minimum_fdn_center_hz: float = 500.0
    last_late_field_metadata: Optional[dict[str, Any]] = field(
        default=None,
        init=False,
        repr=False,
    )
    last_coherent_transition: dict[int, tuple[np.ndarray, np.ndarray]] = field(
        default_factory=dict, init=False, repr=False,
    )

    def _target_rt60_s_by_hz(
        self,
        scene: RoomSceneV2,
        config: HybridRIRConfig,
    ) -> dict[float, float]:
        predicted = {
            float(center): float(rt60_s)
            for center, rt60_s in scene.predicted_octave_rt60_s(
                include_transmission=config.rir_algorithm == "v2",
            ).items()
        }
        if self.air_absorption:
            predicted = {
                center: air_adjusted_rt60_s(
                    rt60_s,
                    center,
                    float(scene.environment.sound_speed_m_s),
                    temperature_c=float(scene.environment.temperature_c),
                    relative_humidity_percent=float(
                        scene.environment.relative_humidity_percent
                    ),
                    pressure_pa=float(scene.environment.pressure_pa),
                )
                for center, rt60_s in predicted.items()
            }
        valid = set(valid_octave_centers(config.sample_rate, predicted))
        lower = max(
            float(self.minimum_fdn_center_hz),
            0.5 * float(config.crossover_hz),
        )
        targets = {
            center: predicted[center]
            for center in sorted(valid)
            if center >= lower
        }
        if not targets:
            raise ValueError(
                "no material octave target remains below Nyquist and above "
                "the M4 FDN lower frequency"
            )
        return targets

    def _channel_seed(self, scene: RoomSceneV2, source_index: int) -> int:
        payload = (
            f"{int(self.fdn_seed)}\0{scene.scene_id}\0{int(source_index)}"
        ).encode("utf-8")
        digest = hashlib.blake2b(payload, digest_size=8).digest()
        return int.from_bytes(digest, byteorder="little", signed=False) & 0x7FFFFFFF

    def _path_distance_limits(
        self,
        scene: RoomSceneV2,
        config: HybridRIRConfig,
        direct_samples: list[int],
        coherent_sources: set[int],
    ) -> dict[int, float]:
        """Find reflections the crossfade and the causal tail fit cannot use."""
        if not 0 <= int(self.max_order) <= 20:
            return {}  # The base renderer reports the invalid order.
        dimensions = np.asarray(scene.dimensions_m)
        receiver = np.asarray(scene.mic_pos)
        metres_per_sample = scene.environment.sound_speed_m_s / config.sample_rate
        # A valid support mirror is below the receiver and above the floor.
        # Moving the receiver can bring the nearest omitted image closer by
        # at most that vertical displacement, even with repeated mirrors.
        support_shift_bound = receiver[2] if receiver_support_reflector(scene) else 0.0
        limits = {}
        for index, (source, direct) in enumerate(zip(scene.source_pos, direct_samples)):
            if index in coherent_sources:
                # These channels also report the full lattice's first excluded
                # edge/corner image for the shared-pressure handoff.
                continue
            _, _, end = transition_samples(
                config.num_samples, config.sample_rate, direct,
                self.mixing_time_s, self.transition_duration_s,
            )
            first_omitted = shoebox_first_image_above_order_distance(
                dimensions, np.asarray(source), receiver, int(self.max_order),
            )
            earliest_cut = (
                math.floor((first_omitted - support_shift_bound) / metres_per_sample)
                - (WINDOWED_SINC_HALF_WIDTH - 1)
            )
            if earliest_cut > end:
                # Any longer path's sinc starts at or after the fitting cut.
                # Keep a one-sample margin for the cutoff's floor and rounding.
                limits[index] = first_omitted + metres_per_sample
        return limits

    def simulate(
        self,
        scene: HybridRIRScene | RoomSceneV2,
        config: HybridRIRConfig,
    ) -> np.ndarray:
        self.last_coherent_transition = {}
        if not isinstance(scene, RoomSceneV2):
            raise ValueError(
                "PathEventFDNHighFrequencyBackend requires a v2 material-first "
                "scene"
            )
        if not np.isfinite(self.mixing_time_s) or self.mixing_time_s <= 0.0:
            raise ValueError("FDN mixing_time_s must be finite and positive")
        if (
            not np.isfinite(self.transition_duration_s)
            or self.transition_duration_s <= 0.0
        ):
            raise ValueError(
                "FDN transition_duration_s must be finite and positive"
            )
        distances = scene.source_distances()
        sound_speed = float(scene.environment.sound_speed_m_s)
        direct_samples = [
            int(round(distance / max(sound_speed, 1e-9) * float(config.sample_rate)))
            for distance in distances
        ]
        first_excluded_image_distances: dict[int, float | None] = {}
        complete_until_samples: dict[int, int] = {}
        supports_spatially_matched_pressure = (
            config.rir_algorithm == "v2"
            and not scene.objects
            and scene.receivers[0].directivity_id == "omnidirectional"
        )
        coherent_sources = {
            index for index, source in enumerate(scene.sources)
            if supports_spatially_matched_pressure and source.directivity_id == "omnidirectional"
        }
        directional_sources = coherent_sources if self.include_scene_interactions else set()
        surface_models: dict[str, NormalizedAdmittanceModel] = {}
        rendered_channels = count()

        def render_and_record_geometry(event_set: PathEventSet, **options: Any) -> np.ndarray:
            channel = next(rendered_channels)
            # The first image the order bound omits would start its sinc kernel
            # here; every earlier sample is the full image sum.
            complete_until_samples[channel] = math.floor(
                event_set.metadata["first_image_above_max_order_distance_m"]
                / sound_speed * config.sample_rate
            ) - (WINDOWED_SINC_HALF_WIDTH - 1)
            if directional_sources and not surface_models:
                surface_models.update(options["surface_admittance_models"])
            if channel in coherent_sources:
                first_excluded_image_distances[channel] = nearest_shoebox_image_distance(
                    np.asarray(scene.dimensions_m),
                    np.asarray(scene.source_pos[channel]),
                    np.asarray(scene.mic_pos),
                    np.asarray(event_set.metadata["excluded_edge_or_corner_image_orders"]),
                )
            return render_path_events(event_set, **options)

        if config.rir_algorithm == "v2":
            coherent = self._simulate(
                scene, config, render_and_record_geometry,
                path_distance_limits_m=self._path_distance_limits(
                    scene, config, direct_samples, coherent_sources,
                ),
            )
        else:
            coherent = super().simulate(scene, config)
        coherent = np.asarray(coherent, dtype=np.float64)
        targets = self._target_rt60_s_by_hz(scene, config)
        outputs: list[np.ndarray] = []
        channel_metadata: list[dict[str, Any]] = []
        for source_index, channel in enumerate(coherent):
            directional_decay = (
                estimate_directional_decay(
                    scene,
                    sample_rate=config.sample_rate,
                    duration_s=config.num_samples / config.sample_rate,
                    centers_hz=tuple(targets),
                    filter_order=self.fdn_filter_order,
                    minimum_center_hz=config.crossover_hz,
                    source_index=source_index,
                    surface_models=surface_models,
                    include_scattering=self.include_scene_interactions,
                    air_absorption=self.air_absorption,
                )
                if source_index in directional_sources and max(targets) >= config.crossover_hz
                else None
            )
            result = couple_path_event_rir_with_fdn(
                channel,
                sample_rate=int(config.sample_rate),
                direct_sample=direct_samples[source_index],
                target_rt60_s_by_hz=targets,
                mixing_time_s=float(self.mixing_time_s),
                transition_duration_s=float(self.transition_duration_s),
                delay_line_count=int(self.delay_line_count),
                seed=self._channel_seed(scene, source_index),
                filter_order=int(self.fdn_filter_order),
                directional_decay=directional_decay,
                rir_algorithm=config.rir_algorithm,
                complete_until_sample=complete_until_samples.get(source_index),
            )
            outputs.append(result.rir)
            report = {
                "channel": int(source_index),
                "source_id": scene.sources[source_index].transducer_id,
                **result.metadata,
            }
            if source_index in coherent_sources:
                report["first_excluded_edge_or_corner_image_distance_m"] = (
                    first_excluded_image_distances[source_index]
                )
                window = slice(
                    report["transition_start_sample"], report["transition_end_sample"],
                )
                self.last_coherent_transition[source_index] = (
                    result.coherent_component[window].copy(), result.early_weight[window].copy(),
                )
            channel_metadata.append(report)
        self.last_late_field_metadata = {
            "policy": PATH_EVENT_FDN_COUPLING_POLICY,
            "renderer": "path_event_early_multiband_fdn_late",
            # Both fields describe generate_hybrid_rir itself, whose default
            # high backend stays pyroomacoustics. A bank script that wants
            # this backend selects it explicitly with --high-backend.
            "opt_in": True,
            "production_default_changed": False,
            "target_rt60_origin": "scene_material_predicted_octave_rt60_s",
            "target_rt60_s_by_hz": {
                f"{center:g}": value for center, value in targets.items()
            },
            "mixing_time_s_after_direct": float(self.mixing_time_s),
            "transition_duration_s": float(self.transition_duration_s),
            "delay_line_count": int(self.delay_line_count),
            "base_seed": int(self.fdn_seed),
            "channels": channel_metadata,
        }
        return np.asarray(outputs, dtype=np.float32)


__all__ = ["PathEventFDNHighFrequencyBackend"]
