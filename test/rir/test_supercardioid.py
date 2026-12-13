"""Supercardioid patterns preserve signed pressure throughout render backends."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from puresound.audio.rir.path_events import directivity_pressure_gain, generate_scene_shoebox_path_events
from puresound.audio.rir.render.dynamic import render_dynamic_scene
from puresound.audio.rir.render.high_frequency.pyroomacoustics import PyroomacousticsHighFrequencyBackend
from puresound.audio.rir.scene.dynamic import DynamicSceneSpec, scene_limits
from puresound.audio.rir.scene.world_presets import world_preset


@pytest.mark.parametrize("direction,expected", [([1, 0, 0], 1), ([0, 1, 0], 0.37), ([-1, 0, 0], -0.26)])
def test_supercardioid_has_signed_pressure(direction, expected):
    assert directivity_pressure_gain("supercardioid", [0, 0, 0], direction) == pytest.approx(expected)


def test_supercardioid_null_and_rotation():
    cosine = -0.37 / 0.63
    direction = [cosine, np.sqrt(1 - cosine**2), 0]
    assert abs(directivity_pressure_gain("supercardioid", [0, 0, 0], direction)) < 1e-12
    assert directivity_pressure_gain("supercardioid", [90, 0, 0], [0, 1, 0]) == pytest.approx(1)


@pytest.mark.parametrize("algorithm", ["legacy", "v2"])
def test_supercardioid_source_receiver_events_and_dynamic_render(algorithm):
    spec = world_preset("turn", duration_s=0.2)
    src = replace(spec.room.sources[0], directivity_id="supercardioid")
    mic = replace(spec.room.receivers[0], directivity_id="supercardioid")
    room = replace(spec.room, sources=[src], receivers=[mic])
    spec = replace(spec, room=room, sources=spec.sources[:1], rir_algorithm=algorithm, max_order=0, late_reverb=False)
    spec = DynamicSceneSpec.from_dict(spec.to_dict())
    events = generate_scene_shoebox_path_events(room, max_order=0, rir_algorithm=algorithm).events
    [direct] = [e for e in events if e.path_type == "direct"]
    assert direct.source_directivity_gain == pytest.approx(directivity_pressure_gain("supercardioid", src.pose.orientation_ypr_deg, direct.departure_direction_unit))
    assert direct.receiver_directivity_gain == pytest.approx(directivity_pressure_gain("supercardioid", mic.pose.orientation_ypr_deg, -np.asarray(direct.arrival_direction_unit)))
    pulse = np.zeros(3200)
    pulse[100] = 0.1
    output = render_dynamic_scene(spec, {spec.sources[0].asset_id: pulse})
    assert np.isfinite(output.mixture).all() and np.max(np.abs(output.mixture)) > 0
    assert "supercardioid" in scene_limits()["renderer"]["mic_directivities"]
    assert "supercardioid" in scene_limits()["renderer"]["source_directivities"]


def test_pyroom_backend_uses_matching_first_order_coefficient():
    spec = world_preset("turn")
    room = replace(spec.room, sources=[replace(spec.room.sources[0], directivity_id="supercardioid")])
    pra = SimpleNamespace(directivities=SimpleNamespace(CardioidFamily=lambda **kwargs: kwargs))
    actual = PyroomacousticsHighFrequencyBackend()._v2_source_directivity(room, 0, pra)
    assert actual["p"] == 0.37
    np.testing.assert_allclose(actual["orientation"], [-1, 0, 0], atol=1e-12)
