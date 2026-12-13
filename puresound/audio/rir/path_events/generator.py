"""Shoebox and scene path-event generation.

Enumerates the ordered image-source lattice, attaches angle-aware complex
boundary gains, and applies visibility, interactions and directivity for a
material-first scene.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from typing import Any

import numpy as np

from puresound.audio.rir.contracts import RIRAlgorithm, validate_rir_algorithm
from puresound.audio.rir.path_events.directivity import (
    FREQUENCY_DEPENDENT_DIRECTIVITIES,
    directivity_band_gain,
    directivity_pressure_gain,
)
from puresound.audio.rir.path_events.geometry import (
    _batch_shoebox_image_paths,
    _ordered_shoebox_image_path,
    shoebox_image_position,
    _shoebox_reflection_orders,
    _validate_shoebox_position,
    apply_scene_object_visibility,
    shoebox_first_image_above_order_distance,
)
from puresound.audio.rir.path_events.interactions import (
    _gain_spectrum,
    augment_scene_path_events_with_interactions,
)
from puresound.audio.rir.path_events.occlusion import (
    apply_fresnel_kirchhoff_occlusion,
)
from puresound.audio.rir.path_events.schema import (
    ComplexPathGainSpectrum,
    NormalizedAdmittanceModel,
    PathEvent,
    PathEventSet,
    _finite_float_list,
    _real_admittance_from_diffuse_absorption,
    locally_reacting_reflection_coefficient,
)
from puresound.audio.rir.physics.impedance.admittance import (
    FirstOrderRelaxationAdmittance,
)
from puresound.audio.rir.scene.schema import RoomSceneV2, SceneObject, SHOEBOX_BOUNDARIES


def generate_shoebox_path_events(
    *,
    dimensions_m: Iterable[float],
    source_position_m: Iterable[float],
    receiver_position_m: Iterable[float],
    sound_speed_m_s: float,
    scene_id: str = "shoebox",
    source_id: str = "source",
    receiver_id: str = "receiver",
    surface_ids: Mapping[str, str] | None = None,
    source_directivity_id: str = "omnidirectional",
    receiver_directivity_id: str = "omnidirectional",
    source_directivity_gain: float = 1.0,
    receiver_directivity_gain: float = 1.0,
    max_order: int = 1,
    maximum_distance_m: float | None = None,
    edge_corner_policy: str = "exclude",
    boundary_admittance_models: (
        Mapping[str, NormalizedAdmittanceModel] | None
    ) = None,
    reflection_frequencies_hz: Iterable[float] = (
        60.0,
        80.0,
        120.0,
        160.0,
        200.0,
        240.0,
    ),
    _path_directivity: Callable[[list[float], list[float]], dict[str, Any]] | None = None,
    _cache_reflections: bool = False,
    _keep_reflection: Callable[[list[np.ndarray], np.ndarray], bool] | None = None,
    _use_boundary_filters: bool = False,
) -> PathEventSet:
    """Generate ordered shoebox images through an order and optional distance bound."""
    dimensions = np.asarray(
        _finite_float_list("shoebox dimension", dimensions_m), dtype=np.float64
    )
    if dimensions.shape != (3,) or np.any(dimensions <= 0.0):
        raise ValueError("shoebox dimensions must contain three positive values")
    source = _validate_shoebox_position(
        "source position", source_position_m, dimensions
    )
    receiver = _validate_shoebox_position(
        "receiver position", receiver_position_m, dimensions
    )
    if np.array_equal(source, receiver):
        raise ValueError("source and receiver positions must differ")
    sound_speed = float(sound_speed_m_s)
    if not math.isfinite(sound_speed) or sound_speed <= 0.0:
        raise ValueError("sound speed must be finite and positive")
    if (
        int(max_order) != max_order
        or int(max_order) < 0
        or int(max_order) > 20
    ):
        raise ValueError("shoebox max_order must be an integer in [0, 20]")
    if edge_corner_policy not in {
        "exclude",
        "sequential_face_product_diagnostic",
    }:
        raise ValueError("unsupported shoebox edge/corner policy")
    frequencies = _finite_float_list(
        "reflection frequency", reflection_frequencies_hz
    )
    if (
        not frequencies
        or frequencies[0] < 0.0
        or any(b <= a for a, b in zip(frequencies, frequencies[1:]))
    ):
        raise ValueError(
            "reflection frequencies must be non-negative and increasing"
        )
    if surface_ids is not None and set(surface_ids) != set(SHOEBOX_BOUNDARIES):
        raise ValueError("surface_ids must define exactly six shoebox boundaries")
    resolved_surface_ids = {
        boundary: (
            str(surface_ids[boundary])
            if surface_ids is not None
            else boundary
        )
        for boundary in SHOEBOX_BOUNDARIES
    }
    admittance_models = dict(boundary_admittance_models or {})
    unknown_boundaries = set(admittance_models).difference(SHOEBOX_BOUNDARIES)
    if unknown_boundaries:
        raise ValueError(
            f"unknown shoebox admittance boundaries: {sorted(unknown_boundaries)}"
        )

    direct_vector = receiver - source
    direct_distance = float(np.linalg.norm(direct_vector))
    direct_direction = direct_vector / direct_distance
    shared = {
        "source_id": source_id,
        "receiver_id": receiver_id,
        "source_position_m": source.astype(float).tolist(),
        "receiver_position_m": receiver.astype(float).tolist(),
        "sound_speed_m_s": sound_speed,
        "source_directivity_id": source_directivity_id,
        "receiver_directivity_id": receiver_directivity_id,
        "source_directivity_gain": float(source_directivity_gain),
        "receiver_directivity_gain": float(receiver_directivity_gain),
        "visible": True,
        "diffraction_model": "none",
        "scattering_model": "specular",
    }
    # This cache is local to one lattice and its fixed frequency grid.
    reflection_cache = (
        {} if _cache_reflections and all(
            type(model) is FirstOrderRelaxationAdmittance for model in admittance_models.values()
        ) else None
    )
    use_boundary_filters = _use_boundary_filters and reflection_cache is not None and (
        set(admittance_models) == set(SHOEBOX_BOUNDARIES)
    )

    def make_event(departure_direction_unit, arrival_direction_unit, **fields):
        directivity = (
            _path_directivity(departure_direction_unit, arrival_direction_unit)
            if _path_directivity is not None else {}
        )
        return PathEvent(
            departure_direction_unit=departure_direction_unit,
            arrival_direction_unit=arrival_direction_unit,
            **fields,
            **(shared | directivity),
        )

    events = [
        make_event(
            event_id=f"{source_id}->{receiver_id}:direct",
            path_type="direct",
            distance_m=direct_distance,
            delay_s=direct_distance / sound_speed,
            departure_direction_unit=direct_direction.astype(float).tolist(),
            arrival_direction_unit=direct_direction.astype(float).tolist(),
            surface_ids=[],
            interaction_types=[],
            interaction_group_ids=[],
            interaction_points_m=[],
            incidence_cosines=[],
            gain_spectrum=_gain_spectrum(
                distance_m=direct_distance,
                incidence_cosines=[],
                frequencies_hz=frequencies,
                admittance_models=[],
            ),
            image_order_xyz=[0, 0, 0],
        )
    ]
    excluded_degenerate_orders: list[list[int]] = []
    included_edge_or_corner_orders: list[list[int]] = []
    reflection_orders = _shoebox_reflection_orders(int(max_order))
    if maximum_distance_m is not None:
        if not math.isfinite(maximum_distance_m) or maximum_distance_m <= 0.0:
            raise ValueError("maximum_distance_m must be finite and positive")
        orders = np.asarray(reflection_orders, dtype=np.int64).reshape(-1, 3)
        images = shoebox_image_position(source, dimensions, orders)
        in_range = np.linalg.norm(images - receiver, axis=1) <= maximum_distance_m
        reflection_orders = tuple(
            order for order, keep in zip(reflection_orders, in_range) if keep
        )
    if _use_boundary_filters and edge_corner_policy == "exclude" and len(reflection_orders) >= 32:
        paths = _batch_shoebox_image_paths(source, receiver, dimensions, reflection_orders)
    else:
        paths = (
            (order, _ordered_shoebox_image_path(
                source_position_m=source,
                receiver_position_m=receiver,
                dimensions_m=dimensions,
                image_order_xyz=order,
                edge_corner_policy=edge_corner_policy,
            ))
            for order in reflection_orders
        )
    for image_order, path in paths:
        if path is None:
            excluded_degenerate_orders.append(list(image_order))
            continue
        if path["has_edge_or_corner_hit"]:
            included_edge_or_corner_orders.append(list(image_order))
        if _keep_reflection is not None and not _keep_reflection(
            path["interaction_points_m"], receiver,
        ):
            continue
        boundaries = path["boundaries"]
        distance = float(path["distance_m"])
        events.append(
            make_event(
                event_id=(
                    f"{source_id}->{receiver_id}:image:"
                    f"{image_order[0]:+d},{image_order[1]:+d},"
                    f"{image_order[2]:+d}"
                ),
                path_type="specular_reflection",
                distance_m=distance,
                delay_s=distance / sound_speed,
                departure_direction_unit=path[
                    "departure_direction_unit"
                ].astype(float).tolist(),
                arrival_direction_unit=path[
                    "arrival_direction_unit"
                ].astype(float).tolist(),
                surface_ids=[
                    resolved_surface_ids[boundary]
                    for boundary in boundaries
                ],
                interaction_types=["reflection"] * len(boundaries),
                interaction_group_ids=path["interaction_group_ids"],
                interaction_points_m=[
                    point.astype(float).tolist()
                    for point in path["interaction_points_m"]
                ],
                incidence_cosines=path["incidence_cosines"],
                gain_spectrum=None if use_boundary_filters else _gain_spectrum(
                    distance_m=distance,
                    incidence_cosines=path["incidence_cosines"],
                    frequencies_hz=frequencies,
                    admittance_models=[
                        admittance_models.get(boundary)
                        for boundary in boundaries
                    ],
                    reflection_cache=reflection_cache,
                ),
                image_order_xyz=list(image_order),
            )
        )

    return PathEventSet(
        scene_id=str(scene_id),
        source_id=str(source_id),
        receiver_id=str(receiver_id),
        events=events,
        metadata={
            "geometry": "shoebox_unfolded_image_source_ordered_specular_paths",
            "max_order": int(max_order),
            "dimensions_m": dimensions.astype(float).tolist(),
            "enumerated_image_count": 1 + len(reflection_orders),
            "first_image_above_max_order_distance_m": shoebox_first_image_above_order_distance(
                dimensions, source, receiver, max_order,
            ),
            "excluded_edge_or_corner_image_orders": (
                excluded_degenerate_orders
            ),
            "included_diagnostic_edge_or_corner_image_orders": (
                included_edge_or_corner_orders
            ),
            "edge_corner_policy": edge_corner_policy,
            "complex_boundary_spectra_rendered_in_time_domain": False,
        },
    )


def generate_scene_shoebox_path_events(
    scene: RoomSceneV2,
    *,
    source_index: int = 0,
    receiver_index: int = 0,
    max_order: int = 1,
    maximum_distance_m: float | None = None,
    edge_corner_policy: str = "exclude",
    resolve_object_visibility: bool = True,
    object_visibility_tolerance_m: float = 1e-10,
    occlusion_model: str = "visibility",
    panel_openings: tuple = (),
    include_scene_interactions: bool = False,
    prism_diffraction: bool = False,
    scattering_profiles=None,
    scattering_branch_count: int = 4,
    rir_algorithm: RIRAlgorithm = "legacy",
    boundary_admittance_models: (
        Mapping[str, NormalizedAdmittanceModel] | None
    ) = None,
    reflection_frequencies_hz: Iterable[float] = (
        60.0,
        80.0,
        120.0,
        160.0,
        200.0,
        240.0,
    ),
    _for_render: bool = False,
    _support_footprint: SceneObject | None = None,
) -> PathEventSet:
    """Adapt a :class:`RoomSceneV2` channel to exact shoebox path events.

    ``occlusion_model="visibility"`` hides paths whose segments cross a scene
    object (when ``resolve_object_visibility``); ``"fresnel_kirchhoff"``
    keeps them and attaches a continuous band insertion loss instead
    (``path_events.occlusion``).  A ``speech_human`` source attaches its
    frequency-dependent directivity as a band gain. The distance bound, when
    supplied, only filters shoebox reflections. Direct-path interactions are
    still evaluated, and support images use the same bound on their own length.
    """
    validate_rir_algorithm(rir_algorithm)
    render_only = _for_render and rir_algorithm == "v2" and scattering_profiles is None
    reflection_frequencies_hz = tuple(reflection_frequencies_hz)
    if occlusion_model not in {"visibility", "fresnel_kirchhoff"}:
        raise ValueError("occlusion_model must be visibility or fresnel_kirchhoff")
    if prism_diffraction and not include_scene_interactions:
        raise ValueError("prism diffraction requires include_scene_interactions")
    if occlusion_model == "fresnel_kirchhoff" and include_scene_interactions:
        raise ValueError(
            "fresnel_kirchhoff occlusion already models object diffraction; "
            "it cannot be combined with include_scene_interactions"
        )
    index = int(source_index)
    if index != source_index or not 0 <= index < len(scene.sources):
        raise ValueError("source_index is outside the scene source list")
    receiver_list_index = int(receiver_index)
    if (
        receiver_list_index != receiver_index
        or not 0 <= receiver_list_index < len(scene.receivers)
    ):
        raise ValueError("receiver_index is outside the scene receiver list")
    source = scene.sources[index]
    receiver = scene.receivers[receiver_list_index]
    if source.directivity_id not in {
        "omnidirectional",
        "speech_cardioid",
        *FREQUENCY_DEPENDENT_DIRECTIVITIES,
        "cardioid",
        "supercardioid",
        "hypercardioid",
        "figure_eight",
    }:
        raise NotImplementedError(
            f"unsupported source directivity: {source.directivity_id}"
        )
    if receiver.directivity_id not in {
        "omnidirectional",
        "cardioid",
        "supercardioid",
        "hypercardioid",
        "figure_eight",
    }:
        raise NotImplementedError(
            f"unsupported receiver directivity: {receiver.directivity_id}"
        )
    boundary_surface_ids = {
        surface.boundary: surface.surface_id for surface in scene.surfaces
    }
    banded = source.directivity_id in FREQUENCY_DEPENDENT_DIRECTIVITIES
    directional = (
        source.directivity_id != "omnidirectional"
        or receiver.directivity_id != "omnidirectional"
    )

    def path_directivity(departure, arrival):
        return {
            "source_directivity_gain": (
                1.0 if banded else directivity_pressure_gain(
                    source.directivity_id, source.pose.orientation_ypr_deg, departure,
                )
            ),
            "band_gain": (
                directivity_band_gain(
                    source.directivity_id, source.pose.orientation_ypr_deg, departure,
                )
                if banded else None
            ),
            "receiver_directivity_gain": (
                1.0 if receiver.directivity_id == "omnidirectional"
                else directivity_pressure_gain(
                    receiver.directivity_id,
                    receiver.pose.orientation_ypr_deg,
                    -np.asarray(arrival, dtype=np.float64),
                )
            ),
        }

    event_set = generate_shoebox_path_events(
        dimensions_m=scene.dimensions_m,
        source_position_m=source.pose.position_m,
        receiver_position_m=receiver.pose.position_m,
        sound_speed_m_s=float(scene.environment.sound_speed_m_s),
        scene_id=scene.scene_id,
        source_id=source.transducer_id,
        receiver_id=receiver.transducer_id,
        surface_ids=boundary_surface_ids,
        source_directivity_id=source.directivity_id,
        receiver_directivity_id=receiver.directivity_id,
        max_order=max_order,
        maximum_distance_m=maximum_distance_m,
        edge_corner_policy=edge_corner_policy,
        boundary_admittance_models=boundary_admittance_models,
        reflection_frequencies_hz=reflection_frequencies_hz,
        _path_directivity=path_directivity if directional else None,
        _cache_reflections=rir_algorithm == "v2",
        _use_boundary_filters=render_only,
        _keep_reflection=(
            (lambda points, target: _support_hit(points[-1], target, _support_footprint) is not None)
            if render_only and _support_footprint is not None else None
        ),
    )
    if directional:
        event_set = replace(
            event_set,
            metadata={
                **event_set.metadata,
                "source_directivity_model": (
                    "monson2012_with_ellipsoid_torso_v1"
                    if source.directivity_id == "speech_body_3d"
                    else "monson2012_octave_band_table"
                    if banded
                    else "first_order_cardioid_pressure_gain"
                    if source.directivity_id == "speech_cardioid"
                    else "first_order_real_pressure_gain"
                ),
                "source_directivity_id": source.directivity_id,
                "source_orientation_ypr_deg": list(
                    source.pose.orientation_ypr_deg
                ),
                "receiver_directivity_model": (
                    "first_order_real_pressure_gain"
                ),
                "receiver_directivity_id": receiver.directivity_id,
                "receiver_orientation_ypr_deg": list(
                    receiver.pose.orientation_ypr_deg
                ),
            },
        )
    if occlusion_model == "visibility" and resolve_object_visibility:
        event_set = apply_scene_object_visibility(
            event_set,
            scene.objects,
            tolerance_m=object_visibility_tolerance_m,
            _for_render=render_only,
        )
    if include_scene_interactions or scattering_profiles is not None:
        surface_models = {
            surface.surface_id: boundary_admittance_models[
                surface.boundary
            ]
            for surface in scene.surfaces
            if (
                boundary_admittance_models is not None
                and surface.boundary in boundary_admittance_models
            )
        }
        event_set = augment_scene_path_events_with_interactions(
            event_set,
            scene,
            boundary_admittance_models=surface_models,
            include_scattering=rir_algorithm == "legacy" or scattering_profiles is not None,
            include_diffraction=include_scene_interactions,
            prism_diffraction=prism_diffraction,
            include_transmission=include_scene_interactions,
            scattering_profiles=scattering_profiles,
            scattering_branch_count=scattering_branch_count,
            check_scatter_visibility=resolve_object_visibility and occlusion_model == "visibility",
            rir_algorithm=rir_algorithm,
        )
    if occlusion_model == "fresnel_kirchhoff":
        # Apply each branch's own insertion gain after splitting the wall path.
        event_set = apply_fresnel_kirchhoff_occlusion(event_set, scene, panel_openings=panel_openings)
    support = (
        receiver_support_reflector(scene, receiver_list_index)
        if rir_algorithm == "v2" else None
    )
    if support is None:
        return event_set

    # Every arrival also reaches the receiver by one bounce off the surface it
    # rests on. Those are the arrivals at its mirror image in that surface,
    # found with the surface's object taken out of the way.
    obstacle, surface_id, model = support
    position = receiver.pose.position_m
    if 2.0 * obstacle.z_max - position[2] <= 0.0:
        # At least the top's height above a low top, the mirror image lies on
        # or below the floor, outside the shoebox whose images build the paths.
        return replace(event_set, metadata={
            **event_set.metadata,
            "receiver_support_reflection": {
                "object_id": obstacle.object_id,
                "surface_id": surface_id,
                "event_count": 0,
                "skipped": "receiver image in the top lies on or below the floor",
            },
        })
    image = replace(
        receiver,
        pose=replace(
            receiver.pose,
            position_m=[position[0], position[1], 2.0 * obstacle.z_max - position[2]],
        ),
    )
    mirrored = replace(
        scene,
        receivers=[
            image if index == receiver_list_index else other
            for index, other in enumerate(scene.receivers)
        ],
        objects=[other for other in scene.objects if other is not obstacle],
    )
    reflected = generate_scene_shoebox_path_events(
        mirrored,
        source_index=source_index,
        receiver_index=receiver_index,
        max_order=max_order,
        maximum_distance_m=maximum_distance_m,
        edge_corner_policy=edge_corner_policy,
        resolve_object_visibility=resolve_object_visibility,
        object_visibility_tolerance_m=object_visibility_tolerance_m,
        occlusion_model=occlusion_model,
        include_scene_interactions=include_scene_interactions,
        prism_diffraction=prism_diffraction,
        scattering_profiles=scattering_profiles,
        scattering_branch_count=scattering_branch_count,
        rir_algorithm=rir_algorithm,
        boundary_admittance_models=boundary_admittance_models,
        reflection_frequencies_hz=reflection_frequencies_hz,
        _for_render=render_only,
        # Nested reflections have a different final leg. The early test can
        # only use the final leg of the shoebox path at the innermost mirror.
        _support_footprint=(
            obstacle if render_only and receiver_support_reflector(mirrored, receiver_list_index) is None
            else None
        ),
    )
    specular = 1.0 - float(obstacle.scattering)
    bounced: list[PathEvent] = []
    for event in reflected.events:
        last = np.asarray(
            event.interaction_points_m[-1] if event.interaction_points_m
            else event.source_position_m,
            dtype=np.float64,
        )
        target = np.asarray(event.receiver_position_m, dtype=np.float64)
        hit = _support_hit(last, target, obstacle)
        if hit is None:
            continue
        arrival = [
            event.arrival_direction_unit[0],
            event.arrival_direction_unit[1],
            -event.arrival_direction_unit[2],
        ]
        spectrum = event.gain_spectrum
        if spectrum is not None:
            gain = spectrum.values * math.sqrt(specular) * np.array([
                locally_reacting_reflection_coefficient(
                    model.normalized_admittance(frequency), abs(arrival[2])
                )
                for frequency in spectrum.frequencies_hz
            ])
            spectrum = ComplexPathGainSpectrum(
                frequencies_hz=list(spectrum.frequencies_hz),
                real=gain.real.tolist(),
                imag=gain.imag.tolist(),
                provenance=f"{spectrum.provenance}; support reflection",
                quantity=spectrum.quantity,
                interpolation=spectrum.interpolation,
            )
        bounced.append(
            replace(
                event,
                event_id=f"{event.event_id}:support",
                path_type=(
                    "specular_reflection" if event.path_type == "direct" else event.path_type
                ),
                receiver_position_m=list(position),
                arrival_direction_unit=arrival,
                surface_ids=[*event.surface_ids, surface_id],
                interaction_types=[*event.interaction_types, "reflection"],
                interaction_group_ids=[
                    *event.interaction_group_ids,
                    max(event.interaction_group_ids, default=-1) + 1,
                ],
                # A hair above the top, so the closed-prism visibility test
                # does not read the bounce as passing through the object.
                interaction_points_m=[
                    *event.interaction_points_m,
                    [float(hit[0]), float(hit[1]), float(obstacle.z_max) + 1e-6],
                ],
                incidence_cosines=[*event.incidence_cosines, abs(arrival[2])],
                gain_spectrum=spectrum,
                receiver_directivity_gain=float(
                    directivity_pressure_gain(
                        receiver.directivity_id,
                        receiver.pose.orientation_ypr_deg,
                        -np.asarray(arrival, dtype=np.float64),
                    )
                ),
                energy_partition_fraction=event.energy_partition_fraction * specular,
                # No longer an image of the empty room.
                image_order_xyz=[],
            )
        )
    # Earlier legs of a bounced path can still cross the supporting object.
    bounced = apply_scene_object_visibility(
        replace(reflected, events=bounced), [obstacle],
        tolerance_m=object_visibility_tolerance_m,
        _for_render=render_only,
    ).events
    return replace(
        event_set,
        events=[*event_set.events, *bounced],
        metadata={
            **event_set.metadata,
            # The bounced paths come from the mirror image's own lattice.
            "first_image_above_max_order_distance_m": min(
                event_set.metadata["first_image_above_max_order_distance_m"],
                reflected.metadata["first_image_above_max_order_distance_m"],
            ),
            "receiver_support_reflection": {
                "object_id": obstacle.object_id,
                "surface_id": surface_id,
                "event_count": len(bounced),
            },
        },
    )


def _support_hit(last: np.ndarray, target: np.ndarray, obstacle: SceneObject) -> np.ndarray | None:
    if last[2] <= obstacle.z_max:
        return None
    hit = last + (target - last) * (last[2] - obstacle.z_max) / (last[2] - target[2])
    return hit if obstacle.contains_xy(hit[:2]) else None


#: A receiver this close above an object top rests on it, acoustically.
_SUPPORT_REFLECTION_MAX_HEIGHT_M = 0.30


def receiver_support_reflector(
    scene: RoomSceneV2,
    receiver_index: int = 0,
) -> tuple[SceneObject, str, NormalizedAdmittanceModel] | None:
    """The object top a receiver rests on, as a locally reacting reflector.

    The top behaves as an infinite plane wherever the reflection point falls
    on it. That holds while the first Fresnel zone, of radius about
    ``sqrt(wavelength * height / sin(elevation))``, fits on the top.
    """
    position = scene.receivers[receiver_index].pose.position_m
    below = [
        item for item in scene.objects
        if 0.0 < position[2] - item.z_max <= _SUPPORT_REFLECTION_MAX_HEIGHT_M
        and item.contains_xy(position[:2])
    ]
    if not below:
        return None
    obstacle = max(below, key=lambda item: item.z_max)
    admittance, _ = _real_admittance_from_diffuse_absorption(
        scene.materials[obstacle.material_id].reflection_loss_at(1000.0)
        if obstacle.use_material_spectrum
        else min(1.0, float(obstacle.absorption) + float(obstacle.transmission))
    )
    return obstacle, f"{obstacle.object_id}:top", FirstOrderRelaxationAdmittance(
        normalized_admittance_infinite=admittance,
        normalized_admittance_relaxation=0.0,
        relaxation_frequency_hz=1000.0,
    )


__all__ = [
    "generate_scene_shoebox_path_events",
    "generate_shoebox_path_events",
    "receiver_support_reflector",
]
