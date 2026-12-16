"""Finite prism paths must take a physical detour through free space."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import erfcx, fresnel

from puresound.audio.rir.path_events import generate_scene_shoebox_path_events, render_path_events
from puresound.audio.rir.path_events.prism_diffraction import _Prism, _knife_edge_pressure
from puresound.audio.rir.render.dynamic import render_dynamic_scene
from puresound.audio.rir.scene.dynamic import DynamicRenderSettings, DynamicSceneSpec
from puresound.audio.rir.scene.schema import Pose
from puresound.audio.rir.scene.world_presets import world_preset


def room_with_screen():
    room = world_preset("occlusion").room
    source = replace(room.sources[0], pose=Pose([4, 2.5, 1.4], [180, 0, 0]), directivity_id="omnidirectional")
    return replace(room, sources=[source], objects=[replace(room.objects[0], z_max=3)])


def routes(room):
    events = generate_scene_shoebox_path_events(
        room, max_order=0, include_scene_interactions=True, prism_diffraction=True, rir_algorithm="v2"
    )
    return [e for e in events.events if e.path_type == "diffraction"]


def test_symmetric_screen_has_two_distinct_causal_routes_and_finite_energy():
    room = room_with_screen()
    events = routes(room)
    assert len(events) == len({e.event_id for e in events}) == 2
    expected = np.hypot(1, 0.4) + 0.4 + np.hypot(1.6, 0.4)
    for event in events:
        assert len(event.interaction_points_m) == 2
        assert event.distance_m == pytest.approx(expected)
        assert event.delay_s > 3 / event.sound_speed_m_s
        assert event.band_gain.magnitude[0] > event.band_gain.magnitude[-1] > 0
    pressure = sum(np.array(e.band_gain.magnitude) for e in events)
    assert np.all(pressure <= 1)
    rir = render_path_events(events, sample_rate_hz=16000, num_samples=1024)
    assert np.any(rir) and not rir[:int(events[0].delay_s * 16000)].any()


def test_thin_screen_routes_add_to_the_fresnel_strip_field():
    """Reference: the Fresnel integrals of an opaque strip (Born & Wolf, 8.7)."""
    room = room_with_screen()
    strip = replace(
        room.objects[0], footprint=[[2.6, 2], [2.62, 2], [2.62, 3], [2.6, 3]], transmission=0
    )
    events = routes(replace(room, objects=[strip]))
    hz = np.array(events[0].band_gain.frequencies_hz)
    # Both routes have the same length, so their pressures add in phase.
    level = sum(np.array(e.band_gain.magnitude) for e in events)
    before, after = 4 - 2.61, 2.61 - room.mic_pos[0]
    wavelength = room.environment.sound_speed_m_s / hz
    sine, cosine = fresnel(0.5 * np.sqrt(2 * (before + after) / (wavelength * before * after)))
    expected = abs(1 - 2 * (cosine + 1j * sine) / (1 + 1j))
    np.testing.assert_allclose(20 * np.log10(level / expected), 0, atol=0.2)
    # A partly transparent screen diffracts the share that it does not pass.
    partial = routes(replace(room, objects=[replace(strip, transmission=0.25)]))
    np.testing.assert_allclose(partial[0].band_gain.magnitude, 0.5 * np.array(events[0].band_gain.magnitude))


def test_collinear_edges_do_not_duplicate_paths_or_intersect_interiors():
    room = room_with_screen()
    obj = room.objects[0]
    boxes = [
        replace(obj, object_id=name, footprint=[[x, 2], [x + 0.2, 2], [x + 0.2, 3], [x, 3]])
        for name, x in [("first", 2.2), ("second", 3.2)]
    ]
    events = routes(replace(room, objects=boxes))
    assert len(events) == 2
    assert events == routes(replace(room, objects=boxes[::-1]))
    assert {event.interaction_points_m[0][1] for event in events} == {2, 3}
    for event in events:
        assert len(event.interaction_points_m) == 2
        vertices = np.array([event.source_position_m, *event.interaction_points_m, event.receiver_position_m])
        for a, b in zip(vertices, vertices[1:]):
            assert all(not _Prism.from_object(box).crosses_interior(a, b) for box in boxes)


def test_top_detour_requires_free_space_and_an_obstructed_ray():
    room = room_with_screen()
    wall = replace(room.objects[0], footprint=[[2, 0], [3, 0], [3, 5], [2, 5]])
    assert not routes(replace(room, objects=[wall]))
    assert not routes(replace(room, objects=[replace(wall, z_max=1)]))
    above = routes(replace(room, objects=[replace(wall, z_max=1.8)]))
    assert len(above) == 1
    assert [point[2] for point in above[0].interaction_points_m] == [1.8, 1.8]
    assert not routes(replace(room, objects=[replace(wall, z_max=1.8, absorption=0, transmission=1)]))


def test_prisms_and_torso_shadow_replay_a_moving_scene():
    base = world_preset("occlusion")
    tr = replace(base.room.sources[0], directivity_id="speech_body_3d", pose=Pose([4, 2.5, 1.6], [180, 0, 0]))
    room = replace(base.room, sources=[tr])
    start = replace(base.sources[0].keyframes[0], position_m=(4, 2.5, 1.6), yaw_deg=180)
    end = replace(start, time_s=0.2, position_m=(4, 2.7, 1.6), yaw_deg=140)
    settings = DynamicRenderSettings(occlusion="prism", spatial_late_correlation=True)
    spec = replace(base, room=room, sources=(replace(base.sources[0], keyframes=(start, end)),),
                   duration_s=0.2, max_order=1, rir_algorithm="v2", render_settings=settings)
    assets = {spec.sources[0].asset_id: np.random.default_rng(1).normal(size=3200)}
    result = render_dynamic_scene(spec, assets)
    audio = result.audio()["input"]
    assert np.isfinite(audio).all() and np.any(audio)
    replay = render_dynamic_scene(DynamicSceneSpec.from_dict(spec.to_dict()), assets, block_size=127)
    np.testing.assert_allclose(audio, replay.audio()["input"], atol=1e-6)
    other = render_dynamic_scene(replace(spec, render_settings=replace(settings, occlusion="visibility")), assets)
    assert not np.allclose(audio, other.audio()["input"])


def test_grazing_to_deep_shadow():
    # Choose units so v² = frequency. The complex erfc scaling has unit modulus.
    v = np.r_[0.0, np.geomspace(1e-10, 100.0, 2048)]
    pressure = _knife_edge_pressure(1.0, v**2, 4.0)
    reference = abs(erfcx((1 - 1j) * np.sqrt(np.pi) * v / 2)) / 2
    np.testing.assert_allclose(pressure, reference, atol=2e-14, rtol=1e-12)
    assert pressure[0] == pytest.approx(0.5)
    assert np.all((pressure >= 0) & (pressure <= 0.5 + 1e-15))
    assert np.all(2 * np.diff(pressure) ** 2 <= np.diff(v) ** 2 + 1e-15)


@pytest.mark.parametrize("transmission", [0.0, 0.25, 0.81, 1.0])
def test_two_bends_share_one_pressure_factor(transmission):
    room = room_with_screen()
    screen = replace(room.objects[0], transmission=transmission, absorption=0.0)
    events = routes(replace(room, objects=[screen]))
    assert len(events) == (0 if transmission == 1 else 2)
    for event in events:
        assert len(event.interaction_points_m) == 2
        f = np.asarray(event.band_gain.frequencies_hz)
        k = f / event.sound_speed_m_s
        excess = event.distance_m - 3.0
        assert excess > 0
        reference = abs(erfcx((1 - 1j) * np.sqrt(np.pi * excess * k))) / 2
        gain = np.asarray(event.band_gain.magnitude)
        np.testing.assert_allclose(
            gain, (1 - np.sqrt(transmission)) * reference, atol=1e-13
        )
        assert np.all(3 * event.gain_spectrum.real[0] * gain <= 0.5)
