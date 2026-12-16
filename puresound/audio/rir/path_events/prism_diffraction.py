"""Bounded multi-edge geometrical diffraction around finite vertical prisms.

The edge sequences come from a 3-D visibility graph. Path delays use actual
polyline lengths. Each route is one equivalent knife edge: its magnitude is
the Fresnel half-plane field ``|(1 + j) / 2 - F(v)| / sqrt(2)`` at the route's
total excess length, ``v = sqrt(4 * excess / wavelength)``. For a symmetric thin screen
the two equal-delay routes approximate the strip field magnitude. The
diffracted share is ``1 - t`` for an
amplitude transmission ``t``. This approximation does not model wedge phase
or material-dependent edge impedance.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.special import fresnel

from puresound.audio.rir.path_events.directivity import (
    FREQUENCY_DEPENDENT_DIRECTIVITIES,
    directivity_band_gain,
    directivity_pressure_gain,
)
from puresound.audio.rir.path_events.geometry import _point_on_segment_2d
from puresound.audio.rir.path_events.occlusion import OCCLUSION_BANDS_HZ
from puresound.audio.rir.path_events.schema import ComplexPathGainSpectrum, PathBandGain, PathEvent
from puresound.audio.rir.scene.schema import RoomSceneV2, SceneObject

PRISM_DIFFRACTION_MODEL = "puresound.prism_diffraction.v1"
_TOLERANCE = 1e-9


@dataclass(frozen=True)
class _Prism:
    obj: SceneObject
    polygon: np.ndarray
    bounds_min: np.ndarray
    bounds_max: np.ndarray

    @classmethod
    def from_object(cls, obj: SceneObject) -> _Prism:
        polygon = np.asarray(obj.footprint, dtype=np.float64)
        return cls(
            obj, polygon,
            np.r_[polygon.min(axis=0), obj.z_min],
            np.r_[polygon.max(axis=0), obj.z_max],
        )

    def crosses_interior(self, start: np.ndarray, end: np.ndarray) -> bool:
        """Test the open solid. A ray touching or following a face can graze."""
        if np.any(np.maximum(start, end) <= self.bounds_min + _TOLERANCE) or np.any(
            np.minimum(start, end) >= self.bounds_max - _TOLERANCE
        ):
            return False

        delta = end - start
        cuts = [0.0, 1.0]
        if abs(delta[2]) > _TOLERANCE:
            cuts.extend(
                q for z in (self.obj.z_min, self.obj.z_max)
                if 0 < (q := (z - start[2]) / delta[2]) < 1
            )
        ray = delta[:2]
        sides = np.roll(self.polygon, -1, axis=0) - self.polygon
        offsets = self.polygon - start[:2]
        denominators = ray[0] * sides[:, 1] - ray[1] * sides[:, 0]
        active = abs(denominators) > _TOLERANCE
        with np.errstate(divide="ignore", invalid="ignore"):
            times = (offsets[:, 0] * sides[:, 1] - offsets[:, 1] * sides[:, 0]) / denominators
            edge_fractions = (offsets[:, 0] * ray[1] - offsets[:, 1] * ray[0]) / denominators
        cuts.extend(times[active & (times > 0) & (times < 1)
                          & (edge_fractions >= -_TOLERANCE) & (edge_fractions <= 1 + _TOLERANCE)])
        cuts.sort()
        for first, last in zip(cuts, cuts[1:]):
            if last - first <= _TOLERANCE:
                continue
            point = start + (first + last) * 0.5 * delta
            if (
                self.obj.z_min + _TOLERANCE < point[2] < self.obj.z_max - _TOLERANCE
                and self.obj.contains_xy(point[:2])
                and not any(
                    _point_on_segment_2d(point[:2], vertex, vertex + edge, tolerance=_TOLERANCE)
                    for vertex, edge in zip(self.polygon, sides)
                )
            ):
                return True
        return False


@dataclass(frozen=True)
class _Edge:
    prism: _Prism
    name: str
    start: np.ndarray
    end: np.ndarray

    def nearest_detour(self, source: np.ndarray, receiver: np.ndarray) -> np.ndarray:
        """Minimize the sum of the two leg lengths along this edge."""
        vector = self.end - self.start
        length = float(np.linalg.norm(vector))
        tangent = vector / length
        first, last = source - self.start, receiver - self.start
        a, b = float(first @ tangent), float(last @ tangent)
        h = float(np.linalg.norm(first - a * tangent))
        j = float(np.linalg.norm(last - b * tangent))
        fraction = (j * a + h * b) / (h + j) if h + j > _TOLERANCE else (a + b) / 2
        return self.start + float(np.clip(fraction, 0, length)) * tangent


def _edges(prism: _Prism, room_size: np.ndarray):
    obj = prism.obj
    for index, (x, y) in enumerate(prism.polygon):
        # A wall-flush vertical edge offers no free-space wedge on that side.
        if _TOLERANCE < x < room_size[0] - _TOLERANCE and _TOLERANCE < y < room_size[1] - _TOLERANCE:
            yield _Edge(prism, f"side:{index}", np.array([x, y, obj.z_min]), np.array([x, y, obj.z_max]))
        nx, ny = prism.polygon[(index + 1) % len(prism.polygon)]
        if math.hypot(nx - x, ny - y) <= _TOLERANCE:
            continue
        for face, z in (("bottom", obj.z_min), ("top", obj.z_max)):
            if _TOLERANCE < z < room_size[2] - _TOLERANCE:
                yield _Edge(prism, f"{face}:{index}", np.array([x, y, z]), np.array([nx, ny, z]))


def _shortest_path(
    graph: list[list[tuple[int, float]]],
    start: int,
    forbidden_vertices: set[int],
    forbidden_steps: set[tuple[int, int]],
) -> tuple[float, tuple[int, ...]] | None:
    heap = [(0.0, (start,))]
    visited = set(forbidden_vertices)
    while heap:
        length, path = heapq.heappop(heap)
        vertex = path[-1]
        if vertex in visited:
            continue
        if vertex == 1:
            return length, path
        visited.add(vertex)
        for neighbor, distance in graph[vertex]:
            if neighbor not in visited and (vertex, neighbor) not in forbidden_steps:
                heapq.heappush(heap, (length + distance, (*path, neighbor)))
    return None


def _shortest_routes(graph, points, limit):
    """Yen's algorithm for a bounded set of distinct shortest edge sequences."""
    first = _shortest_path(graph, 0, set(), set())
    if first is None:
        return
    pending = [first]
    seen = {first[1]}
    accepted = []
    while pending and len(accepted) < limit:
        _, path = heapq.heappop(pending)
        accepted.append(path)
        yield path
        prefix_length = 0.0
        for i, (start, stop) in enumerate(zip(path, path[1:])):
            prefix = path[:i+1]
            forbidden = {
                (start, item[i+1])
                for item in accepted if len(item) > i + 1 and item[:i+1] == prefix
            }
            spur = _shortest_path(graph, start, set(prefix[:-1]), forbidden)
            if spur is not None:
                length, suffix = spur
                candidate = (*prefix[:-1], *suffix)
                if candidate not in seen:
                    seen.add(candidate)
                    heapq.heappush(pending, (prefix_length + length, candidate))
            prefix_length += float(np.linalg.norm(points[stop] - points[start]))


def _directivity(scene, direct, departure, arrival):
    gains = [direct.source_directivity_gain, direct.receiver_directivity_gain]
    band = None
    for i, (channel, name, pattern, direction) in enumerate((
        (scene.sources, direct.source_id, direct.source_directivity_id, departure),
        (scene.receivers, direct.receiver_id, direct.receiver_directivity_id, -arrival),
    )):
        transducer = next((item for item in channel if item.transducer_id == name), None)
        if transducer is None:
            continue
        orientation = transducer.pose.orientation_ypr_deg
        if pattern in FREQUENCY_DEPENDENT_DIRECTIVITIES:
            computed = directivity_band_gain(pattern, orientation, direction)
            band = computed.times(band)
            gains[i] = 1.0
        else:
            gains[i] = directivity_pressure_gain(pattern, orientation, direction)
    return gains, band


def _knife_edge_pressure(excess: float, frequencies: np.ndarray, sound_speed: float) -> np.ndarray:
    """Shadow-side pressure magnitude for nonnegative path excess in metres."""
    sine, cosine = fresnel(np.sqrt(4.0 * excess * frequencies / sound_speed))
    return np.hypot(0.5 - cosine, 0.5 - sine) / math.sqrt(2.0)


def _route_event(scene, direct, route, points, edges):
    vertices = np.asarray([points[i] for i in route])
    steps = np.diff(vertices, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    distance = float(lengths.sum())
    departure, arrival = steps[0] / lengths[0], steps[-1] / lengths[-1]
    route_edges = [edges[i - 2] for i in route[1:-1]]
    objects = {edge.prism.obj.object_id: edge.prism.obj for edge in route_edges}
    grid = set(OCCLUSION_BANDS_HZ)
    for obj in objects.values():
        if obj.use_material_spectrum:
            material = scene.materials[obj.material_id]
            grid.update(material.transmission.center_frequencies_hz)
    frequencies = np.asarray(sorted(grid))
    opaque = np.ones_like(frequencies)
    for obj in objects.values():
        if obj.use_material_spectrum:
            material = scene.materials[obj.material_id]
            opaque *= [1.0 - math.sqrt(material.energy_at(hz).transmitted) for hz in frequencies]
        else:
            opaque *= 1.0 - math.sqrt(obj.transmission)
    # Half pressure at grazing incidence. Closely spaced bends of a thick
    # object count once, through the excess length of the whole detour.
    excess = max(0.0, distance - float(np.linalg.norm(vertices[-1] - vertices[0])))
    pressure = opaque * _knife_edge_pressure(excess, frequencies, direct.sound_speed_m_s)
    if not np.any(pressure):
        return None
    gains, directivity_band = _directivity(scene, direct, departure, arrival)
    band = PathBandGain(frequencies.tolist(), pressure.tolist(), PRISM_DIFFRACTION_MODEL)
    identifiers = [f"{edge.prism.obj.object_id}:edge:{edge.name}" for edge in route_edges]
    return PathEvent(
        event_id=f"{direct.event_id}:prism_diffraction:{identifiers!r}",
        source_id=direct.source_id, receiver_id=direct.receiver_id,
        path_type="diffraction", source_position_m=direct.source_position_m,
        receiver_position_m=direct.receiver_position_m,
        distance_m=distance, delay_s=distance / direct.sound_speed_m_s,
        sound_speed_m_s=direct.sound_speed_m_s,
        departure_direction_unit=departure.tolist(), arrival_direction_unit=arrival.tolist(),
        surface_ids=identifiers, interaction_types=["diffraction"] * len(route_edges),
        interaction_group_ids=list(range(len(route_edges))),
        interaction_points_m=vertices[1:-1].tolist(),
        incidence_cosines=[1.0] * len(route_edges),
        gain_spectrum=ComplexPathGainSpectrum.constant(1.0 / distance, provenance="prism_polyline_spreading"),
        source_directivity_id=direct.source_directivity_id,
        receiver_directivity_id=direct.receiver_directivity_id,
        source_directivity_gain=gains[0], receiver_directivity_gain=gains[1],
        energy_partition_fraction=float(np.max(pressure**2)),
        visible=True, diffraction_model=PRISM_DIFFRACTION_MODEL, scattering_model="none",
        band_gain=band.times(directivity_band),
    )


def prism_diffraction_events(
    scene: RoomSceneV2, direct: PathEvent, *, maximum_edges: int = 2,
) -> list[PathEvent]:
    """Generate up to maximum_edges routes around the masked direct segment.

    Each route can touch multiple edges, including edges of distinct objects.
    Only preselected points on each edge enter the graph. The model therefore
    approximates the shortest paths, particularly for skew incidence. Free
    edges can occlude each other and legs can skim the same prism's faces.
    """
    if type(maximum_edges) is not int or maximum_edges < 1:
        raise ValueError("maximum_edges must be a positive integer")
    if direct.path_type != "direct":
        raise ValueError("prism diffraction requires a direct path event")
    source = np.asarray(direct.source_position_m)
    receiver = np.asarray(direct.receiver_position_m)
    prisms = [_Prism.from_object(obj) for obj in sorted(scene.objects, key=lambda obj: obj.object_id)]
    if not any(prism.crosses_interior(source, receiver) for prism in prisms):
        return []
    points = [source, receiver]
    edges = []
    room_size = np.asarray(scene.dimensions_m)
    for prism in prisms:
        for edge in _edges(prism, room_size):
            candidate = edge.nearest_detour(source, receiver)
            if np.any(candidate <= _TOLERANCE) or np.any(candidate >= room_size - _TOLERANCE):
                continue
            if any(np.linalg.norm(candidate - prior) <= _TOLERANCE for prior in points):
                continue
            points.append(candidate)
            edges.append(edge)
    graph: list[list[tuple[int, float]]] = [[] for _ in points]
    for i, j in combinations(range(len(points)), 2):
        if (i, j) == (0, 1) or any(prism.crosses_interior(points[i], points[j]) for prism in prisms):
            continue
        distance = float(np.linalg.norm(points[j] - points[i]))
        graph[i].append((j, distance))
        graph[j].append((i, distance))
    # Adjacent boxes can share a grazing ray. Do not count a collinear
    # subdivision as a second route or charge a knife-edge loss for it.
    routes = []
    for path in _shortest_routes(graph, points, maximum_edges * 8):
        reduced = [path[0]]
        for first, mid, last in zip(path, path[1:], path[2:]):
            a = points[mid] - points[first]
            b = points[last] - points[mid]
            if np.linalg.norm(a) + np.linalg.norm(b) - np.linalg.norm(a + b) > _TOLERANCE:
                reduced.append(mid)
        reduced.append(path[-1])
        if len(reduced) > 2 and reduced not in routes:
            routes.append(reduced)
        if len(routes) >= maximum_edges:
            break
    return [
        event for route in routes
        if (event := _route_event(scene, direct, route, points, edges)) is not None
    ]
