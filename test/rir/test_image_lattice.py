"""Independent reflection and rational ray oracles for shoebox images."""

from fractions import Fraction

import numpy as np
import pytest

from puresound.audio.rir.path_events import geometry


WALLS = (("west", "east"), ("south", "north"), ("floor", "ceiling"))


def test_all_supported_orders_against_six_mirror_bfs():
    dims, source = (13, 17, 23), (3, 7, 11)
    seen = {source}
    shell = {source}
    for depth in range(21):
        orders = geometry._shoebox_reflection_orders(depth)
        assert len(orders) == len(set(orders))
        assert list(orders) == sorted(orders, key=lambda k: (sum(map(abs, k)), k))
        if depth:
            # Reflect in the original room walls, without tile or parity formulas.
            new = set()
            for point in shell:
                for axis, length in enumerate(dims):
                    for plane in (0, length):
                        image = list(point)
                        image[axis] = 2 * plane - point[axis]
                        new.add(tuple(image))
            shell = new - seen
            seen.update(shell)
        images = geometry.shoebox_image_position(
            np.array(source), np.array(dims), np.asarray(orders).reshape(-1, 3)
        )
        assert len(images) == len(seen) - 1
        assert set(map(tuple, images)) == seen - {source}


def _reverse_ray(dims, source, receiver, image):
    """Bounce toward the target, reflecting it back into the room one hit at a time."""
    point = list(map(Fraction, receiver))
    target = list(map(int, image))
    groups = []
    while tuple(target) != source:
        candidates = []
        for axis, (end, length) in enumerate(zip(target, dims)):
            if 0 < end < length:
                continue
            wall = length if end > length else 0
            t = (wall - point[axis]) / (end - point[axis])
            assert 0 < t < 1
            candidates.append((t, axis, wall))
        first = min(candidates)[0]
        point = [a + first * (b - a) for a, b in zip(point, target)]
        faces = []
        for t, axis, wall in candidates:
            if t == first:
                faces.append(WALLS[axis][int(wall != 0)])
                target[axis] = 2 * wall - target[axis]
        groups.append((faces, tuple(map(float, point))))
    return groups[::-1]


@pytest.mark.parametrize(
    "dims,source,receiver",
    [
        ((13, 17, 23), (3, 7, 11), (9, 4, 17)),
        ((10, 10, 10), (2, 2, 2), (7, 7, 7)),
    ],
)
def test_exact_bounces_and_simultaneous_hits(dims, source, receiver):
    orders = geometry._shoebox_reflection_orders(6)
    src, rec, box = (np.asarray(p, dtype=float) for p in (source, receiver, dims))
    paths = list(geometry._batch_shoebox_image_paths(src, rec, box, orders))
    assert [order for order, _ in paths] == list(orders)
    words = set()
    sizes = set()
    for order, path in paths:
        image = geometry.shoebox_image_position(src, box, order)
        groups = _reverse_ray(dims, source, receiver, image)
        sizes.update(len(faces) for faces, _ in groups)
        tied = any(len(faces) > 1 for faces, _ in groups)
        assert (path is None) == tied
        if tied:
            path = geometry._ordered_shoebox_image_path(
                source_position_m=src,
                receiver_position_m=rec,
                dimensions_m=box,
                image_order_xyz=order,
                edge_corner_policy="sequential_face_product_diagnostic",
            )
        walls = tuple(face for faces, _ in groups for face in faces)
        assert len(walls) == sum(map(abs, order))
        assert walls not in words
        words.add(walls)
        assert tuple(path["boundaries"]) == walls
        assert path["interaction_group_ids"] == [
            i for i, (faces, _) in enumerate(groups) for _ in faces
        ]
        np.testing.assert_allclose(
            path["interaction_points_m"],
            [point for faces, point in groups for _ in faces],
            atol=1e-12,
            rtol=0,
        )
    if len(set(dims)) == 1:
        assert sizes == {1, 2, 3}


@pytest.mark.parametrize("delta,excluded", [(0.0, True), (1e-10, True), (1e-7, False)])
def test_near_edge_tolerance(delta, excluded):
    box = np.full(3, 10.0)
    src = np.array([2.0, 2.0, 3.0])
    rec = np.array([7.0, 7.0 + delta, 4.0])
    order = (-1, -1, 0)
    scalar = geometry._ordered_shoebox_image_path(
        source_position_m=src,
        receiver_position_m=rec,
        dimensions_m=box,
        image_order_xyz=order,
        edge_corner_policy="exclude",
    )
    ((_, batch),) = geometry._batch_shoebox_image_paths(src, rec, box, (order,))
    assert (scalar is None) == excluded
    assert (batch is None) == excluded
