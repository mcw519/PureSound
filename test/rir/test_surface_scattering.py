"""Frequency-resolved reflection budgets and moving path integration."""

from dataclasses import replace

import numpy as np
import pytest

from puresound.audio.rir.path_events import generate_scene_shoebox_path_events, render_path_events
from puresound.audio.rir.path_events.surface_scattering import surface_profiles
from puresound.audio.rir.render.dynamic import render_dynamic_scene
from puresound.audio.rir.scene.dynamic import DynamicRenderSettings, DynamicSceneSpec
from puresound.audio.rir.scene.schema import MaterialSpectrum, Pose
from puresound.audio.rir.scene.world_presets import world_preset


def uniform_room(values):
    room = world_preset("turn").room
    source = replace(room.sources[0], directivity_id="omnidirectional")
    materials = {
        k: replace(m, scattering=MaterialSpectrum([125, 1000, 8000], values))
        for k, m in room.materials.items()
    }
    return replace(room, sources=[source], materials=materials)


@pytest.mark.parametrize("branches", [1, 4, 8])
@pytest.mark.parametrize("values", [[0, 0, 0], [1, 1, 1], [0, 1, 0.25]])
def test_scattering_conserves_each_band_and_higher_order_retains_specular_only(branches, values):
    room = uniform_room(values)
    events = generate_scene_shoebox_path_events(
        room, max_order=2, rir_algorithm="v2", scattering_profiles=surface_profiles(room),
        scattering_branch_count=branches,
    ).events
    assert len([e for e in events if e.path_type == "scattering"]) == (6 * branches if any(values) else 0)
    for event in events:
        if event.path_type != "specular_reflection":
            continue
        def power(path):
            band = path.band_gain.at([125, 1000, 8000]) if path.band_gain else np.ones(3)
            return (path.distance_m * path.gain_spectrum.constant_real_value() * band) ** 2
        expected = (1 - np.array(values)) ** len(event.surface_ids)
        np.testing.assert_allclose(power(event), expected, atol=1e-12)
        if len(event.surface_ids) == 1:
            diffuse = [e for e in events if e.path_type == "scattering" and e.surface_ids == event.surface_ids]
            assert all(e.delay_s >= event.delay_s for e in diffuse)
            np.testing.assert_allclose(power(event) + sum(map(power, diffuse)), 1, atol=1e-12)


def test_diffuse_phases_are_distinct_causal_and_energy_preserving():
    room = uniform_room([1, 1, 1])
    events = generate_scene_shoebox_path_events(room, rir_algorithm="v2", scattering_profiles=surface_profiles(room))
    filters = []
    for event in events.events:
        if event.path_type != "scattering":
            continue
        taps = render_path_events([event], sample_rate_hz=16000, num_samples=1024, include_propagation_delay=False)
        assert np.sum(taps**2) * event.distance_m**2 == pytest.approx(0.25, abs=1e-12)
        filters.append(taps * event.distance_m)
    assert len(filters) == 24
    assert not np.allclose(filters[0], filters[1])


def test_spectral_scattering_with_prisms_and_torso_shadow_replays_moving_scene():
    base = world_preset("occlusion")
    tr = replace(base.room.sources[0], directivity_id="speech_body_3d", pose=Pose([4, 2.5, 1.6], [180, 0, 0]))
    room = replace(base.room, sources=[tr])
    start = replace(base.sources[0].keyframes[0], position_m=(4, 2.5, 1.6), yaw_deg=180)
    end = replace(start, time_s=0.2, position_m=(4, 2.7, 1.6), yaw_deg=140)
    settings = DynamicRenderSettings(
        surface_scattering=True, scattering_branches=2, occlusion="prism", spatial_late_correlation=True,
    )
    spec = replace(base, room=room, sources=(replace(base.sources[0], keyframes=(start, end)),),
                   duration_s=0.2, max_order=1, rir_algorithm="v2", render_settings=settings)
    assets = {spec.sources[0].asset_id: np.random.default_rng(1).normal(size=3200)}
    result = render_dynamic_scene(spec, assets)
    audio = result.audio()["input"]
    assert np.isfinite(audio).all() and np.any(audio)
    replay = render_dynamic_scene(DynamicSceneSpec.from_dict(spec.to_dict()), assets, block_size=127)
    np.testing.assert_allclose(audio, replay.audio()["input"], atol=1e-6)
    for alternative in (replace(settings, surface_scattering=False), replace(settings, occlusion="visibility")):
        other = render_dynamic_scene(replace(spec, render_settings=alternative), assets)
        assert not np.allclose(audio, other.audio()["input"])


def test_scattering_settings_are_bounded():
    for kwargs in ({"surface_scattering": 1}, {"scattering_branches": 0}, {"scattering_branches": 9}):
        with pytest.raises(ValueError):
            DynamicRenderSettings(**kwargs)
