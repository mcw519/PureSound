"""Independent straight-ray and coherent screen checks."""

from dataclasses import replace

import numpy as np
import pytest

from puresound.audio.rir.path_events import (
    generate_scene_shoebox_path_events,
    screen_insertion_gain,
)
from puresound.audio.rir.path_events.geometry import (
    segment_scene_object_intersection_interval,
)
from puresound.audio.rir.scene.world_presets import world_preset


def slab(name, left, right, transmission):
    template = world_preset("occlusion").room.objects[0]
    return replace(
        template,
        object_id=name,
        footprint=[[left, 1], [right, 1], [right, 3], [left, 3]],
        transmission=transmission,
        absorption=0.1,
    )


@pytest.mark.parametrize(
    "left,right,labels,groups",
    [
        (2.5, 3, "A:entry B:entry B:exit A:exit", [0, 1, 2, 3]),
        (1.5, 3, "A:entry B:entry A:exit B:exit", [0, 1, 2, 3]),
        (1.5, 2, "A:entry A:exit B:entry B:exit", [0, 1, 1, 2]),
    ],
)
def test_layered_ray(left, right, labels, groups):
    room = world_preset("occlusion").room
    a, b = slab("A", 2, 3.5, 0.5), slab("B", left, right, 0.25)
    for objects in ([a, b], [b, a]):
        events = generate_scene_shoebox_path_events(
            replace(room, objects=objects), max_order=0, include_scene_interactions=True
        ).events
        (path,) = [e for e in events if e.path_type == "transmission"]
        assert list(path.surface_ids) == labels.split()
        assert list(path.interaction_group_ids) == groups
        points = np.array(
            [
                path.source_position_m,
                *path.interaction_points_m,
                path.receiver_position_m,
            ]
        )
        np.testing.assert_allclose(
            points[1:-1, 0], sorted([2, 3.5, left, right], reverse=True)
        )
        assert np.linalg.norm(np.diff(points, axis=0), axis=1).sum() == pytest.approx(
            path.distance_m
        )
        assert (path.gain_spectrum.real[0] * path.distance_m) ** 2 == pytest.approx(
            0.125
        )


def test_reverse_clipped_interval():
    obj = slab("A", 2, 3.5, 0.25)
    for start, end, expected in [
        ([0, 2, 1], [5, 2, 1], (2 / 5, 7 / 10)),
        ([3, 2, 1], [5, 2, 1], (0, 1 / 4)),
        ([0, 0, 1], [5, 5, 1], (2 / 5, 3 / 5)),
    ]:
        assert segment_scene_object_intersection_interval(
            start, end, obj
        ) == pytest.approx(expected)
        lo, hi = expected
        assert segment_scene_object_intersection_interval(
            end, start, obj
        ) == pytest.approx((1 - hi, 1 - lo))


def test_coherent_screen_pressure():
    a, b = np.array([4.0, 1.3, 1.5]), np.array([1.0, 2.5, 1.4])

    def field(start, end, t):
        return screen_insertion_gain(
            start,
            end,
            replace(slab("A", 2, 2.2, t), absorption=0.0),
            room_height_m=3.0,
            sound_speed_m_s=343.0,
        )

    np.testing.assert_allclose(field(a, b, 1), 1)
    np.testing.assert_allclose(
        field(a, b, 0.25), 0.5 + 0.5 * field(a, b, 0), atol=1e-12
    )
    np.testing.assert_allclose(field(a, b, 0.25), field(b, a, 0.25), atol=1e-12)
