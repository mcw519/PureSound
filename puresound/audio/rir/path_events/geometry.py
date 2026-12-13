"""Visibility, segment intersection, and shoebox image-source geometry.

Pure geometry over scene objects and rooms; no gain spectra and no rendering.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import replace
from functools import lru_cache
from typing import Any

import numpy as np

from puresound.audio.rir.path_events.schema import (
    PathEvent,
    PathEventSet,
    _vector3,
)
from puresound.audio.rir.scene.schema import SceneObject


OBJECT_VISIBILITY_POLICY = (
    "puresound.closed_vertical_prism_segment_visibility.v1"
)


_BOUNDARY_GEOMETRY: dict[str, tuple[int, bool, tuple[float, float, float]]] = {
    "west": (0, False, (-1.0, 0.0, 0.0)),
    "east": (0, True, (1.0, 0.0, 0.0)),
    "south": (1, False, (0.0, -1.0, 0.0)),
    "north": (1, True, (0.0, 1.0, 0.0)),
    "floor": (2, False, (0.0, 0.0, -1.0)),
    "ceiling": (2, True, (0.0, 0.0, 1.0)),
}

_BOUNDARY_BY_AXIS_AND_UPPER = {
    (axis, upper): boundary
    for boundary, (axis, upper, _normal) in _BOUNDARY_GEOMETRY.items()
}


def _point_on_segment_2d(
    point: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    *,
    tolerance: float,
) -> bool:
    vector = end - start
    relative = point - start
    if np.linalg.norm(vector) <= tolerance:
        return bool(np.linalg.norm(relative) <= tolerance)
    cross = float(vector[0] * relative[1] - vector[1] * relative[0])
    if abs(cross) > tolerance * max(1.0, float(np.linalg.norm(vector))):
        return False
    dot = float(np.dot(relative, vector))
    return bool(
        dot >= -tolerance
        and dot <= float(np.dot(vector, vector)) + tolerance
    )


def _segments_intersect_2d(
    first_start: np.ndarray,
    first_end: np.ndarray,
    second_start: np.ndarray,
    second_end: np.ndarray,
    *,
    tolerance: float,
) -> bool:
    ax, ay = map(float, first_start)
    bx, by = map(float, first_end)
    cx, cy = map(float, second_start)
    dx, dy = map(float, second_end)
    abx, aby = bx - ax, by - ay
    cdx, cdy = dx - cx, dy - cy
    o1 = abx * (cy - ay) - aby * (cx - ax)
    o2 = abx * (dy - ay) - aby * (dx - ax)
    o3 = cdx * (ay - cy) - cdy * (ax - cx)
    o4 = cdx * (by - cy) - cdy * (bx - cx)
    if (
        ((o1 > tolerance and o2 < -tolerance) or (
            o1 < -tolerance and o2 > tolerance
        ))
        and ((o3 > tolerance and o4 < -tolerance) or (
            o3 < -tolerance and o4 > tolerance
        ))
    ):
        return True
    return any(
        abs(orientation_value) <= tolerance
        and _point_on_segment_2d(
            point,
            segment_start,
            segment_end,
            tolerance=tolerance,
        )
        for orientation_value, point, segment_start, segment_end in (
            (o1, second_start, first_start, first_end),
            (o2, second_end, first_start, first_end),
            (o3, first_start, second_start, second_end),
            (o4, first_end, second_start, second_end),
        )
    )


def segment_intersects_scene_object(
    start_m: Iterable[float],
    end_m: Iterable[float],
    scene_object: SceneObject,
    *,
    tolerance_m: float = 1e-10,
) -> bool:
    """Return whether a closed segment touches a vertical object prism."""
    start = np.asarray(_vector3("segment start", start_m), dtype=np.float64)
    end = np.asarray(_vector3("segment end", end_m), dtype=np.float64)
    return _segment_intersects_prism(
        start, end, scene_object, np.asarray(scene_object.footprint, dtype=np.float64),
        float(tolerance_m),
    )


def _segment_intersects_prism(
    start: np.ndarray,
    end: np.ndarray,
    scene_object: SceneObject,
    polygon: np.ndarray,
    tolerance: float,
) -> bool:
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("visibility tolerance must be finite and non-negative")
    if float(np.linalg.norm(end - start)) <= tolerance:
        raise ValueError("visibility segment must have nonzero length")
    delta_z = float(end[2] - start[2])
    if abs(delta_z) <= tolerance:
        if (
            start[2] < scene_object.z_min - tolerance
            or start[2] > scene_object.z_max + tolerance
        ):
            return False
        parameter_min = 0.0
        parameter_max = 1.0
    else:
        first = (scene_object.z_min - float(start[2])) / delta_z
        second = (scene_object.z_max - float(start[2])) / delta_z
        parameter_min = max(0.0, min(first, second))
        parameter_max = min(1.0, max(first, second))
        if parameter_min > parameter_max + tolerance:
            return False

    delta_xy = end[:2] - start[:2]
    clipped_start = start[:2] + parameter_min * delta_xy
    clipped_end = start[:2] + parameter_max * delta_xy
    if (
        scene_object.contains_xy(clipped_start)
        or scene_object.contains_xy(clipped_end)
    ):
        return True
    return any(
        _segments_intersect_2d(
            clipped_start,
            clipped_end,
            polygon[index],
            polygon[(index + 1) % len(polygon)],
            tolerance=tolerance,
        )
        for index in range(len(polygon))
    )


def segment_scene_object_intersection_interval(
    start_m: Iterable[float],
    end_m: Iterable[float],
    scene_object: SceneObject,
    *,
    tolerance_m: float = 1e-10,
) -> tuple[float, float] | None:
    """Return the first/last segment parameters lying inside a prism."""
    start = np.asarray(_vector3("segment start", start_m), dtype=np.float64)
    end = np.asarray(_vector3("segment end", end_m), dtype=np.float64)
    delta = end - start
    tolerance = float(tolerance_m)
    if float(np.linalg.norm(delta)) <= tolerance:
        raise ValueError("intersection segment must have nonzero length")
    candidates = [0.0, 1.0]
    if abs(float(delta[2])) > tolerance:
        for height in (scene_object.z_min, scene_object.z_max):
            parameter = (height - float(start[2])) / float(delta[2])
            if -tolerance <= parameter <= 1.0 + tolerance:
                candidates.append(float(np.clip(parameter, 0.0, 1.0)))

    def cross2(first: np.ndarray, second: np.ndarray) -> float:
        return float(first[0] * second[1] - first[1] * second[0])

    polygon = np.asarray(scene_object.footprint, dtype=np.float64)
    ray_xy = delta[:2]
    ray_length_squared = float(np.dot(ray_xy, ray_xy))
    for index in range(len(polygon)):
        edge_start = polygon[index]
        edge_vector = polygon[(index + 1) % len(polygon)] - edge_start
        offset = edge_start - start[:2]
        denominator = cross2(ray_xy, edge_vector)
        if abs(denominator) > tolerance:
            parameter = cross2(offset, edge_vector) / denominator
            edge_parameter = cross2(offset, ray_xy) / denominator
            if (
                -tolerance <= parameter <= 1.0 + tolerance
                and -tolerance <= edge_parameter <= 1.0 + tolerance
            ):
                candidates.append(
                    float(np.clip(parameter, 0.0, 1.0))
                )
        elif (
            ray_length_squared > tolerance**2
            and abs(cross2(offset, ray_xy)) <= tolerance
        ):
            for vertex in (
                edge_start,
                polygon[(index + 1) % len(polygon)],
            ):
                parameter = float(
                    np.dot(vertex - start[:2], ray_xy)
                    / ray_length_squared
                )
                if -tolerance <= parameter <= 1.0 + tolerance:
                    candidates.append(
                        float(np.clip(parameter, 0.0, 1.0))
                    )
    candidates = sorted(candidates)
    unique = []
    for value in candidates:
        if not unique or abs(value - unique[-1]) > tolerance:
            unique.append(value)
    inside_intervals = []
    for lower, upper in zip(unique, unique[1:]):
        if upper - lower <= tolerance:
            continue
        midpoint = start + 0.5 * (lower + upper) * delta
        if scene_object.contains_point(midpoint):
            inside_intervals.append((lower, upper))
    if not inside_intervals:
        return None
    return (
        float(inside_intervals[0][0]),
        float(inside_intervals[-1][1]),
    )


def _path_event_vertices(event: PathEvent) -> list[np.ndarray]:
    vertices = [
        np.asarray(event.source_position_m, dtype=np.float64),
    ]
    previous_group: int | None = None
    for group, point in zip(
        event.interaction_group_ids,
        event.interaction_points_m,
    ):
        if group != previous_group:
            vertices.append(np.asarray(point, dtype=np.float64))
            previous_group = group
    vertices.append(
        np.asarray(event.receiver_position_m, dtype=np.float64)
    )
    return vertices


def _object_bounds(
    scene_object: SceneObject,
    tolerance: float,
) -> tuple[float, float, float, float, float, float]:
    """Axis-aligned bounds of one prism, grown by the visibility tolerance."""
    footprint = np.asarray(scene_object.footprint, dtype=np.float64)
    return (
        float(scene_object.z_min) - tolerance,
        float(scene_object.z_max) + tolerance,
        float(footprint[:, 0].min()) - tolerance,
        float(footprint[:, 0].max()) + tolerance,
        float(footprint[:, 1].min()) - tolerance,
        float(footprint[:, 1].max()) + tolerance,
    )


def _segment_misses_bounds(
    start: np.ndarray,
    end: np.ndarray,
    bounds: tuple[float, float, float, float, float, float],
) -> bool:
    """Conservatively reject a segment that cannot reach a prism's bounds.

    A true answer means the exact test would have returned ``False``, so this
    only ever skips work.  Safe on both axes: the slab test is the same one the
    exact test opens with, and the XY test uses the *unclipped* segment, whose
    bounding box contains the z-clipped segment the exact test goes on to use.

    Worth having because almost no segment intersects an object, so most
    tests end here before any polygon arithmetic.
    """
    z_min, z_max, x_min, x_max, y_min, y_max = bounds
    if max(start[2], end[2]) < z_min or min(start[2], end[2]) > z_max:
        return True
    if max(start[0], end[0]) < x_min or min(start[0], end[0]) > x_max:
        return True
    return bool(max(start[1], end[1]) < y_min or min(start[1], end[1]) > y_max)


def _prism_intersections(
    starts: np.ndarray,
    ends: np.ndarray,
    scene_object: SceneObject,
    polygon: np.ndarray,
    tolerance: float,
) -> np.ndarray:
    """Batch the regular intersections, using the scalar test at contacts."""
    delta = ends - starts
    if np.any(np.max(np.abs(delta), axis=1) <= tolerance):
        return np.array([
            _segment_intersects_prism(a, b, scene_object, polygon, tolerance)
            for a, b in zip(starts, ends)
        ])
    slope = delta[:, 2]
    horizontal = np.abs(slope) <= tolerance
    first = np.divide(scene_object.z_min - starts[:, 2], slope, out=np.zeros_like(slope), where=~horizontal)
    second = np.divide(scene_object.z_max - starts[:, 2], slope, out=np.ones_like(slope), where=~horizontal)
    lower = np.maximum(0.0, np.minimum(first, second))
    upper = np.minimum(1.0, np.maximum(first, second))
    z = starts[:, 2]
    in_slab = (lower <= upper + tolerance) & (
        ~horizontal | ((z >= scene_object.z_min - tolerance) & (z <= scene_object.z_max + tolerance))
    )
    a = (starts[:, :2] + lower[:, None] * delta[:, :2])[in_slab, None, :]
    b = (starts[:, :2] + upper[:, None] * delta[:, :2])[in_slab, None, :]
    # Match the polygon's existing ray crossing predicate, including its
    # denominator offset. The separate closed-edge test handles contacts.
    c = polygon
    d = np.roll(polygon, -1, axis=0)

    def inside(point):
        x, y = point[..., 0], point[..., 1]
        previous = np.roll(polygon, 1, axis=0)
        cy, py = c[:, 1], previous[:, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            crosses = (cy > y) != (py > y)
            crosses &= x < (previous[:, 0] - c[:, 0]) * (y - cy) / (py - cy + 1e-15) + c[:, 0]
        return np.logical_xor.reduce(crosses, axis=1)

    def cross(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    def straddles(u, v):
        return ((u > tolerance) & (v < -tolerance)) | ((v > tolerance) & (u < -tolerance))

    o1, o2 = cross(b - a, c - a), cross(b - a, d - a)
    o3, o4 = cross(d - c, a - c), cross(d - c, b - c)
    hits = inside(a) | inside(b) | np.any(straddles(o1, o2) & straddles(o3, o4), axis=1)
    contacts = (~hits) & np.any(
        (np.abs(o1) <= tolerance) | (np.abs(o2) <= tolerance)
        | (np.abs(o3) <= tolerance) | (np.abs(o4) <= tolerance),
        axis=1,
    )
    candidates = np.flatnonzero(in_slab)
    for index in np.flatnonzero(contacts):
        i = candidates[index]
        hits[index] = _segment_intersects_prism(starts[i], ends[i], scene_object, polygon, tolerance)
    result = np.zeros(len(starts), dtype=bool)
    result[candidates] = hits
    return result


def _batch_blockers(
    events: list[PathEvent], objects: list[SceneObject], tolerance: float,
) -> dict[str, list[str]]:
    vertices = [np.asarray(_path_event_vertices(event)) for event in events]
    starts = np.concatenate([points[:-1] for points in vertices])
    ends = np.concatenate([points[1:] for points in vertices])
    owners = np.repeat(np.arange(len(events)), [len(points) - 1 for points in vertices])
    minima, maxima = np.minimum(starts, ends), np.maximum(starts, ends)
    blocked: dict[str, list[str]] = {}
    for obj in objects:
        z_min, z_max, x_min, x_max, y_min, y_max = _object_bounds(obj, tolerance)
        possible = np.all(
            (maxima >= [x_min, y_min, z_min]) & (minima <= [x_max, y_max, z_max]), axis=1,
        )
        hits = _prism_intersections(
            starts[possible], ends[possible], obj, np.asarray(obj.footprint), tolerance,
        )
        for owner in np.unique(owners[possible][hits]):
            blocked.setdefault(events[owner].event_id, []).append(obj.object_id)
    return blocked


def apply_scene_object_visibility(
    event_set: PathEventSet,
    scene_objects: Iterable[SceneObject],
    *,
    tolerance_m: float = 1e-10,
    _for_render: bool = False,
) -> PathEventSet:
    """Mark paths blocked by any serialized vertical-prism scene object."""
    objects = list(scene_objects)
    tolerance = float(tolerance_m)
    batched = _for_render and objects and len(event_set.events) >= 32 and 0 <= tolerance < math.inf
    bounds_by_object = [] if batched else [_object_bounds(obj, tolerance) for obj in objects]
    polygons = [] if batched else [np.asarray(obj.footprint, dtype=np.float64) for obj in objects]
    blocked_by_event = _batch_blockers(event_set.events, objects, tolerance) if batched else {}
    resolved_events = []
    for event in event_set.events:
        if batched:
            blocked = blocked_by_event.get(event.event_id, [])
            if not blocked or event.path_type == "direct":
                resolved_events.append(replace(event, visible=False) if blocked and event.visible else event)
            continue
        if not objects:
            resolved_events.append(event)
            continue
        vertices = _path_event_vertices(event)
        segments = list(zip(vertices, vertices[1:]))
        blocked = []
        for scene_object, bounds, polygon in zip(objects, bounds_by_object, polygons):
            for start, end in segments:
                if _segment_misses_bounds(start, end, bounds):
                    continue
                if _segment_intersects_prism(start, end, scene_object, polygon, tolerance):
                    blocked.append(scene_object.object_id)
                    break
        if blocked:
            blocked_by_event[event.event_id] = blocked
        resolved_events.append(replace(event, visible=False) if blocked and event.visible else event)
    metadata = dict(event_set.metadata)
    metadata.update(
        {
            "object_visibility_policy": OBJECT_VISIBILITY_POLICY,
            "object_visibility_tolerance_m": float(tolerance_m),
            "object_count": len(objects),
            "blocked_event_count": len(blocked_by_event),
            "visible_event_count": sum(
                event.visible for event in resolved_events
            ),
            "blocked_event_occluder_ids": blocked_by_event,
        }
    )
    return replace(
        event_set,
        events=resolved_events,
        generator=(
            f"{event_set.generator}+vertical_prism_visibility.v1"
        ),
        metadata=metadata,
    )


def _validate_shoebox_position(
    name: str,
    position_m: Iterable[float],
    dimensions_m: np.ndarray,
) -> np.ndarray:
    position = np.asarray(_vector3(name, position_m), dtype=np.float64)
    if np.any(position <= 0.0) or np.any(position >= dimensions_m):
        raise ValueError(f"{name} must lie strictly inside the shoebox")
    return position


def _fold_shoebox_position(
    unfolded_position_m: np.ndarray,
    dimensions_m: np.ndarray,
) -> np.ndarray:
    period = 2.0 * dimensions_m
    wrapped = np.mod(unfolded_position_m, period)
    return np.where(wrapped <= dimensions_m, wrapped, period - wrapped)


def shoebox_image_position(
    source_position_m: np.ndarray,
    dimensions_m: np.ndarray,
    image_order_xyz: tuple[int, int, int] | np.ndarray,
) -> np.ndarray:
    """Reflect positions in a rectangular room. Inputs broadcast over xyz triples."""
    order = np.asarray(image_order_xyz, dtype=np.int64)
    translation = np.floor_divide(order + 1, 2)
    parity = np.where(order % 2 == 0, 1.0, -1.0)
    return 2.0 * translation * dimensions_m + parity * source_position_m


@lru_cache(maxsize=21)
def _shoebox_reflection_orders(max_order: int) -> tuple[tuple[int, int, int], ...]:
    """Image orders sorted by Manhattan distance, then lexicographically."""
    orders = (
        (x, y, z)
        for x in range(-max_order, max_order + 1)
        for y in range(abs(x) - max_order, max_order - abs(x) + 1)
        for remaining in (max_order - abs(x) - abs(y),)
        for z in range(-remaining, remaining + 1)
        if (x, y, z) != (0, 0, 0)
    )
    return tuple(sorted(orders, key=lambda order: (sum(map(abs, order)), order)))


def nearest_shoebox_image_distance(
    dimensions_m: np.ndarray,
    source_m: np.ndarray,
    receiver_m: np.ndarray,
    orders: np.ndarray,
) -> float | None:
    """Distance of the closest image in a supplied subset of the lattice."""
    if orders.size == 0:
        return None
    images = shoebox_image_position(source_m, dimensions_m, orders)
    return float(np.min(np.linalg.norm(images - receiver_m, axis=1)))


def shoebox_first_image_above_order_distance(
    dimensions_m: np.ndarray,
    source_m: np.ndarray,
    receiver_m: np.ndarray,
    max_order: int,
) -> float:
    """Distance of the closest image above ``max_order``; every shorter path is enumerated.

    Along one axis an image moves away from the receiver as its order grows at
    either sign, so the closest image above order N has order exactly N + 1.
    """
    order = int(max_order) + 1
    shell = np.array([
        (nx, ny, sign * (order - abs(nx) - abs(ny)))
        for nx in range(-order, order + 1)
        for ny in range(abs(nx) - order, order - abs(nx) + 1)
        for sign in ((1, -1) if abs(nx) + abs(ny) < order else (1,))
    ])
    return float(nearest_shoebox_image_distance(dimensions_m, source_m, receiver_m, shell))


def shoebox_order_within_radius(
    dimensions_m: np.ndarray,
    source_m: np.ndarray,
    receiver_m: np.ndarray,
    radius_m: float,
) -> int:
    """Maximum reflection order of any shoebox image within a path-length bound."""
    orders = []
    distances_squared = []
    for extent, source, receiver in zip(dimensions_m, source_m, receiver_m):
        # For order n along an axis, separation is at least (abs(n)-1)*L.
        limit = int(np.ceil(radius_m / extent)) + 1
        order = np.arange(-limit, limit + 1)
        image = 2.0 * ((order + 1) // 2) * extent + np.where(order % 2, -source, source)
        squared = (image - receiver) ** 2
        within_axis = squared <= radius_m**2
        orders.append(np.abs(order[within_axis]))
        distances_squared.append(squared[within_axis])

    x, y, z = distances_squared
    contained = x[:, None, None] + y[None, :, None] + z[None, None, :] <= radius_m**2
    x, y, z = orders
    reflection_order = x[:, None, None] + y[None, :, None] + z[None, None, :]
    return int(np.max(reflection_order, where=contained, initial=0))


def _batch_shoebox_image_paths(
    source: np.ndarray,
    receiver: np.ndarray,
    dimensions: np.ndarray,
    orders: tuple[tuple[int, int, int], ...],
):
    """Fold the ordinary, noncoincident image rays in a single array."""
    indices = np.asarray(orders, dtype=np.int64)
    counts = np.sum(np.abs(indices), axis=1)
    width = int(counts.max())
    images = shoebox_image_position(source, dimensions, indices)
    rays = receiver - images
    first = np.floor(np.minimum(images, receiver) / dimensions).astype(np.int64) + 1
    last = np.ceil(np.maximum(images, receiver) / dimensions).astype(np.int64) - 1
    planes = first[..., None] + np.arange(width)
    with np.errstate(divide="ignore", invalid="ignore"):
        parameters = (planes * dimensions[None, :, None] - images[..., None]) / rays[..., None]
    valid = (planes <= last[..., None]) & (parameters > 0.0) & (parameters < 1.0)
    if np.any(np.sum(valid, axis=(1, 2)) != counts):
        raise RuntimeError("unfolded shoebox crossing count does not match image order")
    parameters = np.where(valid, parameters, np.inf).reshape(-1, 3 * width)
    order = np.argsort(parameters, axis=1, kind="stable")[:, :width]
    parameters = np.take_along_axis(parameters, order, axis=1)
    axes = order // width
    upper = np.take_along_axis(planes.reshape(-1, 3 * width), order, axis=1) % 2 != 0
    active = np.arange(width) < counts[:, None]
    parameters[~active] = 0.0
    tied = np.any((np.diff(parameters, axis=1) <= 1e-10) & active[:, 1:], axis=1)
    points = _fold_shoebox_position(
        images[:, None, :] + parameters[..., None] * rays[:, None, :], dimensions,
    )
    np.put_along_axis(points, axes[..., None], np.where(upper, dimensions[axes], 0.0)[..., None], axis=2)
    for row, image_order in enumerate(orders):
        if tied[row]:
            yield image_order, None
            continue
        count = counts[row]
        hits = points[row, :count]
        axes_row = axes[row, :count]
        upper_row = upper[row, :count]
        ray = rays[row]
        distance = float(np.linalg.norm(ray))
        departure = hits[0] - source
        arrival = receiver - hits[-1]
        departure_length = float(np.linalg.norm(departure))
        arrival_length = float(np.linalg.norm(arrival))
        intermediate_lengths = np.linalg.norm(np.diff(hits, axis=0), axis=1)
        if min(departure_length, arrival_length, intermediate_lengths.min(initial=math.inf)) <= 0.0:
            raise RuntimeError("shoebox path contains a zero-length segment")
        if not math.isclose(
            sum([departure_length, *map(float, intermediate_lengths), arrival_length]),
            distance, rel_tol=1e-11, abs_tol=1e-11,
        ):
            raise RuntimeError("folded and unfolded shoebox distances disagree")
        yield image_order, {
            "distance_m": distance,
            "boundaries": [_BOUNDARY_BY_AXIS_AND_UPPER[axis, side] for axis, side in zip(axes_row, upper_row)],
            "interaction_points_m": hits,
            "interaction_group_ids": list(range(count)),
            "incidence_cosines": [abs(float(ray[axis])) / distance for axis in axes_row],
            "departure_direction_unit": departure / departure_length,
            "arrival_direction_unit": arrival / arrival_length,
            "has_edge_or_corner_hit": False,
        }


def _ordered_shoebox_image_path(
    *,
    source_position_m: np.ndarray,
    receiver_position_m: np.ndarray,
    dimensions_m: np.ndarray,
    image_order_xyz: tuple[int, int, int],
    edge_corner_policy: str,
    tie_tolerance: float = 1e-10,
) -> dict[str, Any] | None:
    """Fold one unfolded image ray into ordered physical reflection points.

    A simultaneous crossing of two or three unfolded room planes is an
    edge/corner hit. The physical ``exclude`` policy returns ``None`` because a
    sequence of locally reacting face reflections is not defined there. The
    ``sequential_face_product_diagnostic`` policy keeps the classic analytic
    image-source approximation by grouping coincident face interactions at one
    point; it is traceable but is not a production corner model.
    """
    if edge_corner_policy not in {
        "exclude",
        "sequential_face_product_diagnostic",
    }:
        raise ValueError("unsupported shoebox edge/corner policy")
    image = shoebox_image_position(
        source_position_m,
        dimensions_m,
        image_order_xyz,
    )
    unfolded_vector = receiver_position_m - image
    distance = float(np.linalg.norm(unfolded_vector))
    crossings: list[tuple[float, int, int]] = []
    for axis, (image_value, receiver_value, dimension) in enumerate(
        zip(image, receiver_position_m, dimensions_m)
    ):
        lower = min(float(image_value), float(receiver_value))
        upper = max(float(image_value), float(receiver_value))
        first_plane = math.floor(lower / float(dimension)) + 1
        last_plane = math.ceil(upper / float(dimension)) - 1
        for plane_index in range(first_plane, last_plane + 1):
            plane = float(plane_index) * float(dimension)
            parameter = (
                (plane - float(image_value))
                / (float(receiver_value) - float(image_value))
            )
            if 0.0 < parameter < 1.0:
                crossings.append((float(parameter), axis, plane_index))
    expected_order = sum(abs(value) for value in image_order_xyz)
    if len(crossings) != expected_order:
        raise RuntimeError(
            "unfolded shoebox crossing count does not match image order"
        )
    crossings.sort(key=lambda item: item[0])
    crossing_groups: list[list[tuple[float, int, int]]] = []
    for crossing in crossings:
        if (
            crossing_groups
            and abs(crossing[0] - crossing_groups[-1][0][0])
            <= tie_tolerance
        ):
            crossing_groups[-1].append(crossing)
        else:
            crossing_groups.append([crossing])
    has_edge_or_corner_hit = any(
        len(group) > 1 for group in crossing_groups
    )
    if has_edge_or_corner_hit and edge_corner_policy == "exclude":
        return None

    boundaries = []
    points = []
    interaction_group_ids = []
    unique_points = []
    crossing_axes = []
    parameters = np.asarray([group[0][0] for group in crossing_groups])
    folded_points = _fold_shoebox_position(
        image + parameters[:, None] * unfolded_vector,
        dimensions_m,
    )
    for group_index, (group, common_point) in enumerate(zip(crossing_groups, folded_points)):
        group.sort(key=lambda item: item[1])
        for _parameter, axis, plane_index in group:
            point = common_point.copy()
            upper = bool(plane_index % 2)
            boundary = _BOUNDARY_BY_AXIS_AND_UPPER[(axis, upper)]
            point[axis] = float(dimensions_m[axis]) if upper else 0.0
            common_point[axis] = point[axis]
            boundaries.append(boundary)
            points.append(point)
            crossing_axes.append(axis)
            interaction_group_ids.append(group_index)
        unique_points.append(common_point)
    physical_vertices = [
        source_position_m,
        *unique_points,
        receiver_position_m,
    ]
    segments = [
        physical_vertices[index + 1] - physical_vertices[index]
        for index in range(len(physical_vertices) - 1)
    ]
    segment_lengths = [float(np.linalg.norm(segment)) for segment in segments]
    if any(length <= 0.0 for length in segment_lengths):
        raise RuntimeError("shoebox path contains a zero-length segment")
    folded_distance = float(sum(segment_lengths))
    if not math.isclose(
        folded_distance,
        distance,
        rel_tol=1e-11,
        abs_tol=1e-11,
    ):
        raise RuntimeError("folded and unfolded shoebox distances disagree")
    incidence_cosines = [
        abs(float(unfolded_vector[axis])) / distance
        for axis in crossing_axes
    ]
    return {
        "image_position_m": image,
        "distance_m": distance,
        "boundaries": boundaries,
        "interaction_points_m": points,
        "interaction_group_ids": interaction_group_ids,
        "incidence_cosines": incidence_cosines,
        "departure_direction_unit": segments[0] / segment_lengths[0],
        "arrival_direction_unit": segments[-1] / segment_lengths[-1],
        "has_edge_or_corner_hit": has_edge_or_corner_hit,
    }


__all__ = [
    "OBJECT_VISIBILITY_POLICY",
    "apply_scene_object_visibility",
    "segment_intersects_scene_object",
    "segment_scene_object_intersection_interval",
    "shoebox_image_position",
]
