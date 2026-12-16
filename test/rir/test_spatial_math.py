"""Known plane waves, listener axes and causal ear responses."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from puresound.audio.rir.path_events.directivity import directivity_pressure_gain
from puresound.audio.rir.render import spatial_late_field
from puresound.audio.rir.render.binaural import (
    AmbisonicBinauralDecoder,
    analytic_first_order_binaural_decoder,
    render_ambisonic_brir,
)
from puresound.audio.rir.render.dynamic_spatial import _rotate
from puresound.audio.rir.render.multiband_fdn import design_multiband_fdn


@pytest.mark.parametrize("sign", [-1, 1])
def test_plane_delays_and_ears(monkeypatch, sign):
    design = design_multiband_fdn(
        8000, {500.0: 0.35, 1000.0: 0.30, 2000.0: 0.25}, delay_line_count=8, seed=50
    )
    impulse = np.zeros(40)
    impulse[5] = 1.0

    def plane(*args, **kwargs):
        return impulse[None, :], np.array([[0.0, sign, 0.0]]), 1.0

    monkeypatch.setattr(spatial_late_field, "_render_plane_waves", plane)

    def render(offset):
        return spatial_late_field.render_spatial_fdn_late_field(
            design,
            impulse,
            np.array([[0.0, -0.105, 0.0], [0.0, 0.105, 0.0], [0.0, 0.0, 0.0]]) + offset,
            sound_speed_m_s=320.0,
            plane_wave_count=1,
            receiver_directivity_ids=["omnidirectional", "omnidirectional", "cardioid"],
            receiver_orientations_ypr_deg=[[0, 0, 0], [0, 0, 0], [90, 0, 0]],
        )

    field = render(0.0)
    translated = render([1.0, 2.0, 3.0])
    np.testing.assert_allclose(
        field.receiver_rirs, translated.receiver_rirs, atol=1e-13
    )
    # First moment of a full Lagrange impulse gives its fractional arrival.
    times = field.receiver_rirs[:2] @ np.arange(40)
    np.testing.assert_allclose(times, 5 + 2.625 + sign * np.array([-2.625, 2.625]))
    w, y, z, x = field.ambisonic_acn_sn3d
    assert w @ np.arange(40) == pytest.approx(7.625)
    np.testing.assert_allclose(y, -sign * w)
    assert not x.any() and not z.any()
    np.testing.assert_allclose(field.receiver_rirs[2], (1 - sign) * w / 2, atol=1e-14)
    ears = render_ambisonic_brir(
        field.ambisonic_acn_sn3d, 8000, analytic_first_order_binaural_decoder(8000)
    ).brir
    np.testing.assert_allclose(ears[int(sign > 0)], w)
    assert not ears[int(sign < 0)].any()


def test_listener_frame_and_patterns():
    rng = np.random.default_rng(84)
    yaw, pitch = rng.uniform([-180, -89], [180, 89], (64, 2)).T
    roll = 37.0
    xyz = rng.normal(size=(64, 3))
    xyz /= np.linalg.norm(xyz, axis=1)[:, None]
    w = rng.normal(size=64)
    track = SimpleNamespace(
        pose_at=lambda times: np.column_stack((np.zeros((len(times), 3)), yaw, pitch))
    )
    foa = np.vstack((w, xyz[:, [1, 2, 0]].T))
    result = _rotate(foa, track, 8000, roll)
    matrices = Rotation.from_euler(
        "ZYX", np.column_stack((yaw, -pitch, np.full(64, roll))), degrees=True
    )
    expected = matrices.inv().apply(xyz)
    np.testing.assert_allclose(result[[3, 1, 2]].T, expected, atol=1e-14)
    np.testing.assert_array_equal(result[0], w)
    for name, alpha in [
        ("figure_eight", 0.0),
        ("hypercardioid", 0.25),
        ("supercardioid", 0.37),
        ("cardioid", 0.5),
        ("omnidirectional", 1.0),
    ]:
        gains = [
            directivity_pressure_gain(name, [a, b, roll], v)
            for a, b, v in zip(yaw, pitch, xyz)
        ]
        np.testing.assert_allclose(
            gains, alpha + (1 - alpha) * expected[:, 0], atol=1e-14
        )


def test_custom_ear_delays_and_full_tail():
    taps = np.zeros((2, 4, 7))
    taps[0, 3, 2] = 0.5
    taps[1, 3, 6] = -0.25
    decoder = AmbisonicBinauralDecoder(8000, taps, "synthetic", {})
    foa = np.zeros((4, 10))
    foa[3, -1] = 2
    expected = np.zeros((2, 16))
    expected[0, 11] = 1
    expected[1, 15] = -0.5
    np.testing.assert_array_equal(
        render_ambisonic_brir(foa, 8000, decoder).brir, expected
    )
