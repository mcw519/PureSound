"""Energy fractions, pressure gains and the optional spectral obstacle mode."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from puresound.audio.rir.path_events import generate_scene_shoebox_path_events, screen_insertion_gain
from puresound.audio.rir.path_events.interactions import _object_energy_gain
from puresound.audio.rir.scene.schema import MaterialSpectrum, Pose, RoomSceneV2
from puresound.audio.rir.scene.world_presets import world_preset


def spectral_room():
    room = world_preset("occlusion").room
    screen = replace(room.objects[0], use_material_spectrum=True)
    material = replace(
        room.materials[screen.material_id],
        absorption=MaterialSpectrum([125, 1000, 8000], [0.1, 0.3, 0.4]),
        transmission=MaterialSpectrum([125, 500, 8000], [0.64, 0.25, 0.0]),
        scattering=MaterialSpectrum([125, 8000], [0, 1]),
    )
    source = replace(
        room.sources[0], pose=Pose([4, 2.5, 1.5], [0, 0, 0]), directivity_id="omnidirectional"
    )
    return replace(room, sources=[source], objects=[screen], materials={**room.materials, screen.material_id: material})


def test_duplicate_log_knots_cannot_hide_an_overfull_low_frequency_band():
    # With transmission 0.5, np.interp at both knots would see absorption
    # 0.1, while the constant left extension uses 0.8 (total loss 1.3).
    with pytest.raises(ValueError, match="distinct in log frequency"):
        MaterialSpectrum([1000.0, np.nextafter(1000.0, np.inf)], [0.8, 0.1])


def test_passivity_at_knots_and_between_misaligned_bands():
    room = spectral_room()
    material = room.materials[room.objects[0].material_id]
    for hz in np.geomspace(30, 20000, 201):
        budget = material.energy_at(hz)
        assert min(asdict(budget).values()) >= 0
        assert sum(asdict(budget).values()) == pytest.approx(1, abs=1e-14)
        assert budget.diffuse == pytest.approx(budget.reflected * material.scattering.at(hz))
        assert budget.reflected == pytest.approx(1 - material.reflection_loss_at(hz))
    with pytest.raises(ValueError):
        material.energy_at(float("nan"))
    bad = replace(material, transmission=MaterialSpectrum([125, 500, 8000], [0, 0.8, 0]))
    with pytest.raises(ValueError, match="500 Hz"):
        replace(room, materials={**room.materials, material.material_id: bad})
    # Old surface records allow losses above unity, without negative reflection.
    assert bad.energy_at(500).reflected == 0


def test_screen_pressure_is_square_root_of_energy_and_legacy_round_trips():
    room = spectral_room()
    obj = room.objects[0]
    material = room.materials[obj.material_id]
    assert RoomSceneV2.from_dict(room.to_dict()).objects == room.objects
    old = world_preset("occlusion").room.to_dict()
    assert "use_material_spectrum" not in old["objects"][0]
    assert not RoomSceneV2.from_dict(old).objects[0].use_material_spectrum
    with pytest.raises(ValueError, match="boolean"):
        replace(obj, use_material_spectrum="false")
    wide = replace(obj, footprint=[[2.9, -100], [3, -100], [3, 100], [2.9, 100]], z_min=0, z_max=3)
    ratios = screen_insertion_gain(
        np.array([1, 0, 1.5]), np.array([5, 0, 1.5]), wide,
        room_height_m=3, sound_speed_m_s=343, material=material, frequencies_hz=(125, 500, 8000),
    )
    np.testing.assert_allclose(abs(ratios), [0.8, 0.5, 0], atol=0.01)


def test_transmission_path_multiplies_power_once_per_obstacle():
    room = spectral_room()
    events = generate_scene_shoebox_path_events(room, max_order=0, include_scene_interactions=True)
    path = next(p for p in events.events if p.path_type == "transmission")
    hz = [125, 500, 8000]
    pressure = path.gain_spectrum.real[0] * path.distance_m * path.band_gain.at(hz)
    np.testing.assert_allclose(pressure, [0.8, 0.5, 0], atol=1e-12)
    obj = room.objects[0]
    peak, band = _object_energy_gain(room, [obj, replace(obj, use_material_spectrum=False, transmission=0.25)])
    np.testing.assert_allclose(peak * band.at(hz) ** 2, [0.16, 0.0625, 0], atol=1e-12)


@pytest.mark.parametrize("occlusion", ["fresnel_kirchhoff", "interactions"])
def test_dynamic_render_uses_spectral_transmission_after_scene_reload(occlusion):
    from puresound.audio.rir.render.dynamic import render_dynamic_scene
    from puresound.audio.rir.scene.dynamic import DynamicRenderSettings, DynamicSceneSpec

    room = spectral_room()
    preset = world_preset("occlusion")
    source = preset.sources[0]
    key = replace(source.keyframes[0], position_m=(4, 2.5, 1.5))
    spec = replace(
        preset, duration_s=0.25, room=room, sources=(replace(source, keyframes=(key,)),), max_order=0,
        late_reverb=False, rir_algorithm="v2", render_settings=DynamicRenderSettings(occlusion=occlusion),
    )
    replay = DynamicSceneSpec.from_dict(spec.to_dict())
    raw = {source.asset_id: np.random.default_rng(32).normal(size=4000)}
    spectral = render_dynamic_scene(replay, raw).audio()["input"]
    broad = replace(room.objects[0], use_material_spectrum=False, transmission=0.25)
    baseline = render_dynamic_scene(replace(spec, room=replace(room, objects=[broad])), raw).audio()["input"]
    assert np.isfinite(spectral).all()
    assert not np.allclose(spectral, baseline)
