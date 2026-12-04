"""Coherent PathEvent high-frequency backend.

Renders ordered image-source path events with fractional delays and
angle-aware boundary gains.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Optional

import numpy as np

from puresound.audio.rir.contracts import HybridRIRConfig
from puresound.audio.rir.scene.sampling import HybridRIRScene
from puresound.audio.rir.scene.schema import RoomSceneV2
from puresound.audio.rir.physics.propagation import (
    AIR_ABSORPTION_POLICY,
    PATH_AIR_ABSORPTION_POLICY,
    apply_air_absorption,
    make_path_air_absorption_filter,
)
from puresound.audio.rir.path_events import (
    generate_scene_shoebox_path_events,
    material_absorption_relaxation_models,
    receiver_support_reflector,
    render_path_events,
)


@dataclass
class PathEventHighFrequencyBackend:
    """Opt-in inspectable geometric backend for material-first scenes."""

    #: Late-path policy recorded in the air-absorption metadata.  A plain class
    #: attribute rather than an ``isinstance`` check against the FDN subclass:
    #: without it the base class would depend on its own subclass, which stops
    #: the two from living in separate modules.  Not annotated, so ``dataclass``
    #: does not turn it into a field.
    _LATE_PATH_AIR_ABSORPTION_POLICY: ClassVar[str | None] = None

    max_order: int = 12
    edge_corner_policy: str = "exclude"
    include_scene_interactions: bool = True
    material_reference_frequency_hz: float = 1000.0
    fractional_delay_order: int = 3
    boundary_filter_tail_ms: float = 24.0
    air_absorption: bool = True
    air_absorption_filter_taps: int = 129
    last_boundary_metadata: Optional[dict[str, Any]] = field(
        default=None,
        init=False,
        repr=False,
    )
    last_air_absorption_metadata: Optional[dict[str, Any]] = field(
        default=None,
        init=False,
        repr=False,
    )

    def _boundary_models(
        self,
        scene: RoomSceneV2,
        config: HybridRIRConfig,
    ) -> dict[str, Any]:
        models, metadata = material_absorption_relaxation_models(
            scene,
            reference_frequency_hz=(
                self.material_reference_frequency_hz
            ),
            rir_algorithm=config.rir_algorithm,
        )
        self.last_boundary_metadata = metadata
        return models

    def simulate(
        self,
        scene: HybridRIRScene | RoomSceneV2,
        config: HybridRIRConfig,
    ) -> np.ndarray:
        return self._simulate(scene, config, render_path_events)

    def _simulate(
        self,
        scene: HybridRIRScene | RoomSceneV2,
        config: HybridRIRConfig,
        render_channel: Callable[..., np.ndarray],
        *,
        path_distance_limits_m: dict[int, float] | None = None,
    ) -> np.ndarray:
        if not isinstance(scene, RoomSceneV2):
            raise ValueError(
                "PathEventHighFrequencyBackend requires a v2 material-first "
                "scene"
            )
        if not 0 <= int(self.max_order) <= 20:
            raise ValueError("PathEvent max_order must be in [0, 20]")
        boundary_models = self._boundary_models(scene, config)
        surface_models = {
            surface.surface_id: boundary_models[surface.boundary]
            for surface in scene.surfaces
        }
        support = receiver_support_reflector(scene) if config.rir_algorithm == "v2" else None
        if support is not None:
            surface_models[support[1]] = support[2]
        propagation_filter = None
        if self.air_absorption and config.rir_algorithm == "v2":
            environment = scene.environment
            propagation_filter = make_path_air_absorption_filter(
                config.sample_rate,
                temperature_c=environment.temperature_c,
                relative_humidity_percent=environment.relative_humidity_percent,
                pressure_pa=environment.pressure_pa,
                num_taps=self.air_absorption_filter_taps,
            )
        outputs = []
        render_options = dict(
            sample_rate_hz=config.sample_rate,
            num_samples=config.num_samples,
            fractional_delay=(
                "arrival_safe_sinc" if config.rir_algorithm == "v2" else "lagrange"
            ),
            fractional_delay_order=self.fractional_delay_order,
            surface_admittance_models=surface_models,
            propagation_filter=propagation_filter,
            maximum_boundary_filter_tail_samples=max(
                1, round(float(self.boundary_filter_tail_ms) * 1e-3 * config.sample_rate)
            ),
        )
        distance_limits = path_distance_limits_m or {}
        for source_index in range(len(scene.sources)):
            event_set = generate_scene_shoebox_path_events(
                scene,
                source_index=source_index,
                max_order=int(self.max_order),
                maximum_distance_m=distance_limits.get(source_index),
                edge_corner_policy=self.edge_corner_policy,
                resolve_object_visibility=True,
                include_scene_interactions=self.include_scene_interactions,
                rir_algorithm=config.rir_algorithm,
                boundary_admittance_models=boundary_models,
                _for_render=config.rir_algorithm == "v2" and path_distance_limits_m is not None,
                reflection_frequencies_hz=(
                    60.0,
                    125.0,
                    250.0,
                    500.0,
                    1000.0,
                    2000.0,
                    4000.0,
                    8000.0,
                ),
            )
            outputs.append(render_channel(event_set, **render_options))
        if propagation_filter is not None:
            self.last_air_absorption_metadata = {
                "policy": PATH_AIR_ABSORPTION_POLICY,
                "early_path_distance_policy": "each_path_distance",
                "filter_distance_grid_m": 1.0,
                "filter_taps": (int(self.air_absorption_filter_taps) + 1) // 2,
                "late_path_policy": self._LATE_PATH_AIR_ABSORPTION_POLICY or "each_path_distance",
            }
        elif self.air_absorption:
            filtered_outputs = []
            channel_metadata = []
            distances = scene.source_distances()
            for source_index, output in enumerate(outputs):
                filtered, air_metadata = apply_air_absorption(
                    output,
                    int(config.sample_rate),
                    float(distances[source_index]),
                    temperature_c=float(scene.environment.temperature_c),
                    relative_humidity_percent=float(
                        scene.environment.relative_humidity_percent
                    ),
                    pressure_pa=float(scene.environment.pressure_pa),
                    num_taps=int(self.air_absorption_filter_taps),
                )
                filtered_outputs.append(filtered)
                channel_metadata.append(
                    {
                        "channel": int(source_index),
                        "source_id": scene.sources[
                            source_index
                        ].transducer_id,
                        **air_metadata,
                    }
                )
            outputs = filtered_outputs
            self.last_air_absorption_metadata = {
                "policy": AIR_ABSORPTION_POLICY,
                "early_path_distance_policy": (
                    "causal_minimum_phase_filter_at_direct_distance"
                ),
                "late_path_policy": self._LATE_PATH_AIR_ABSORPTION_POLICY or "direct_distance_lower_bound",
                "channels": channel_metadata,
            }
        else:
            self.last_air_absorption_metadata = {
                "policy": "disabled",
            }
        return np.asarray(outputs, dtype=np.float32)


__all__ = ["PathEventHighFrequencyBackend"]
