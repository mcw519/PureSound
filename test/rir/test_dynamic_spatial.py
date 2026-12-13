"""Independent pressure, timing and orientation tests for monitor buses."""

from dataclasses import replace

import numpy as np
import pytest

from puresound.audio.rir.render.binaural import AmbisonicBinauralDecoder
from puresound.audio.rir.render.dynamic import render_dynamic_scene
from puresound.audio.rir.render.dynamic_late import diffuse_carrier
from puresound.audio.rir.render.dynamic_modal import modal_bank
from puresound.audio.rir.render.dynamic_spatial import render_spatial_monitor
from puresound.audio.rir.scene.dynamic import MotionKeyframe
from tools.evaluate_world_rir import classroom


def setup():
    spec = replace(
        classroom(30, 0, False), max_order=0, late_reverb=False, duration_s=0.25
    )
    signal = np.zeros(4000)
    signal[[0, 3200]] = 4
    return spec, {spec.sources[0].asset_id: signal}


def test_array_delay_shared_limiter_and_model_invariance():
    spec, assets = setup()
    a = spec.room.receivers[0]
    b = replace(
        a, transducer_id="second", pose=replace(a.pose, position_m=[4.5, 2.2, 1.5])
    )
    c = replace(a, transducer_id="third")
    out = render_spatial_monitor(spec, assets, sensors=(a, b, c))
    baseline = render_dynamic_scene(spec, assets)
    np.testing.assert_array_equal(out.model_input.mixture, baseline.mixture)
    assert out.labels == ("mic", "second", "third")
    np.testing.assert_array_equal(out.array[0], out.array[2])
    np.testing.assert_array_equal(out.array[0], out.ambisonic[0])
    assert np.diff(np.argmax(abs(out.array[:2, :1000]), axis=1))[0] == pytest.approx(
        0.35 * 16000 / spec.room.environment.sound_speed_m_s, abs=1
    )
    assert np.linalg.norm(out.array[0]) / np.linalg.norm(out.array[1]) == pytest.approx(
        1.7 / 1.35, rel=0.04
    )
    assert out.metadata["monitor_gain"] < 1
    with pytest.raises(ValueError, match="unique"):
        render_spatial_monitor(spec, assets, sensors=(a, a))


def test_turn_and_translate_with_custom_causal_hrtf():
    spec, assets = setup()
    spec = replace(
        spec, receiver_keyframes=(MotionKeyframe(0.18, (4.5, 2.0, 1.5), 180),)
    )
    h = np.zeros((2, 4, 4))
    h[0, 0, 0] = h[0, 1, 0] = 0.5
    h[1, 0, 3] = 0.5
    h[1, 1, 3] = -0.5
    decoder = AmbisonicBinauralDecoder(16000, h, "synthetic", {}, decoder_kind="test")
    out = render_spatial_monitor(spec, assets, decoder=decoder)
    l, r = out.binaural
    assert len(l) == len(out.model_input.mixture) + 3
    assert np.max(abs(l[:1000])) < 0.03 and np.max(abs(r[:1000])) > 0.5
    assert np.max(abs(l[3200:])) > 0.5 and np.max(abs(r[3200:])) < 1e-6
    assert np.argmax(abs(r[:1000])) == 3 + np.argmax(abs(out.ambisonic[0, :1000]))
    assert np.argmax(abs(l[3200:])) == pytest.approx(
        1.5 * 16000 / spec.room.environment.sound_speed_m_s, abs=1
    )
    assert out.metadata["binaural"]["decoder"]["reference_id"] == "synthetic"


def test_diffuse_field_at_equal_range_decorrelates_with_spacing():
    def field(angle):
        return diffuse_carrier(
            8192,
            16000,
            [0.0, 0.0, 0.0],
            receiver=[np.cos(angle), np.sin(angle), 0.0, 0.0, 0.0],
        )

    a = field(0)
    assert np.corrcoef(a, field(0.001))[0, 1] > 0.98
    assert abs(np.corrcoef(a, field(1))[0, 1]) < 0.12


def test_modal_dipole_matches_pressure_gradient():
    spec, _ = setup()
    bank = modal_bank(spec.room, 150, 96)
    p = np.array([[2.0, 1.0, 1.5]])
    axis = np.array([[0.0, 1.0, 0.0]])
    derivative = (bank.shapes(p + axis * 1e-5) - bank.shapes(p - axis * 1e-5)) / 2e-5
    np.testing.assert_allclose(
        bank.dipoles(p, axis),
        -derivative
        * spec.room.environment.sound_speed_m_s
        / (2 * np.pi * bank.frequencies),
        atol=1e-8,
    )


@pytest.mark.parametrize("compensate", [False, True])
def test_dipole_linearity_in_late_field(compensate):
    spec, assets = setup()
    spec = replace(
        spec,
        late_reverb=True,
        receiver_keyframes=(MotionKeyframe(0.22, (4.5, 2.0, 1.5)),),
        render_settings=replace(
            spec.render_settings, band_energy_compensation=compensate
        ),
    )
    mic = spec.room.receivers[0]
    sensors = tuple(
        replace(
            mic,
            transducer_id=f"mic{angle}",
            directivity_id="figure_eight",
            pose=replace(mic.pose, orientation_ypr_deg=[angle, 0, 0]),
        )
        for angle in (0, 45, 90)
    )
    x, diag, y = render_spatial_monitor(
        spec, assets, sensors=sensors, headphones=False
    ).array
    tail = slice(6000, None)
    ref = (x + y) / np.sqrt(2)
    assert np.linalg.norm(ref[tail]) > 1e-5
    assert np.linalg.norm((diag - ref)[tail]) / np.linalg.norm(ref[tail]) < 1e-5


def test_roll_rotates_lateral_component_to_vertical():
    spec, assets = setup()
    mic = spec.room.receivers[0]
    mic = replace(mic, pose=replace(mic.pose, orientation_ypr_deg=[0, 0, 90]))
    out = render_spatial_monitor(
        replace(spec, room=replace(spec.room, receivers=[mic])), assets
    )
    np.testing.assert_allclose(out.binaural[0], out.binaural[1], atol=1e-6)
    np.testing.assert_allclose(out.ambisonic[0], out.ambisonic[2], atol=1e-6)


def test_measured_direction_fit_and_dynamic_brir():
    from puresound.audio.rir.render.dynamic_spatial import decoder_from_hrirs

    directions = np.vstack((np.eye(3), -np.eye(3)))
    responses = np.zeros((6, 2, 5))
    responses[:, 0, 1] = (1 + directions[:, 1]) * 0.5
    responses[:, 1, 4] = (1 - directions[:, 1]) * 0.5
    options = dict(
        sample_rate=16000, reference_id="synthetic-axes", provenance={"synthetic": True}
    )
    decoder = decoder_from_hrirs(directions, responses, **options)
    assert decoder.provenance["fit_rmse"] < 1e-12
    with pytest.raises(ValueError, match="span"):
        decoder_from_hrirs(directions[[0, 1, 3, 4]], responses[[0, 1, 3, 4]], **options)
    spec, assets = setup()
    spec = replace(
        spec, receiver_keyframes=(MotionKeyframe(0.16, (4.5, 1.85, 1.5), 180),)
    )
    ears = render_spatial_monitor(spec, assets, decoder=decoder).binaural
    assert np.max(abs(ears[0, :1000])) < 0.03 and np.max(abs(ears[1, :1000])) > 0.5
    assert np.max(abs(ears[1, 3200:])) < 1e-6 and np.max(abs(ears[0, 3200:])) > 0.5
