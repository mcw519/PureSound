"""Independent checks of the dynamic Hybrid RIR low band."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import butter, sosfilt

from puresound.audio.rir.contracts import HybridRIRConfig
from puresound.audio.rir.render.dynamic import DynamicRenderCache, render_dynamic_scene
from puresound.audio.rir.render.dynamic_modal import modal_bank, moving_modal_tail
from puresound.audio.rir.render.low_frequency.analytic_modal import AnalyticModalLowFrequencyBackend
from puresound.audio.rir.scene.dynamic import DynamicRenderSettings, DynamicSceneSpec, MotionKeyframe
from tools.benchmark_world import fixture


def test_mode_frequencies_and_degenerate_shell_limit():
    spec, _ = fixture("static", "v2")
    room = spec.room
    c = room.environment.sound_speed_m_s
    modes = modal_bank(room, 150, 96)
    assert modes.frequencies[0] == pytest.approx(c / (2 * max(room.dimensions_m)))
    assert np.all(modes.decay > 0)
    assert np.all(np.diff(modes.frequencies) >= 0)
    assert np.all(modes.frequencies <= 195)
    axes = np.array(room.dimensions_m)
    centre = modes.shapes(axes[None, :] / 2)
    assert abs(centre[0, 0]) < 1e-14
    np.testing.assert_allclose(modes.shapes(np.array([[0, 0, 0], axes]))[:, 0], [1, -1])
    cube = replace(room, dimensions_m=[6, 6, 6])
    capped = modal_bank(cube, 150, 8)
    assert capped.truncated and len(capped.indices) == 7
    assert len(modal_bank(cube, 150, 10).indices) == 10


def test_fixed_pose_matches_analytic_backend_after_removing_shared_direct():
    spec, _ = fixture("static", "v2")
    room = spec.room
    rate = spec.sample_rate
    c = room.environment.sound_speed_m_s
    cfg = HybridRIRConfig(
        sample_rate=rate, duration=0.25, sound_speed=c, low_fmin_hz=0, low_fmax_hz=104,
        num_near_sources=1, num_far_sources=0, rir_algorithm="v2",
    )
    context = SimpleNamespace(
        modal=modal_bank(room, 80, 256), sr=rate, length=cfg.num_samples,
        receiver=None, mic=np.array(room.mic_pos), times=np.array([0, cfg.duration]),
        rt60={125: 1}, taps=0, early_weight=lambda x: np.zeros_like(x, dtype=float),
        settings=DynamicRenderSettings(modal_crossover_hz=80),
    )
    reference = AnalyticModalLowFrequencyBackend(
        num_modes_per_axis=8, material_modal_damping=True
    ).simulate(room, cfg)[0]
    arrival = round(room.source_distances()[0] / c * rate)
    reference[arrival] = 0
    drive = np.zeros((2, cfg.num_samples))
    drive[:, arrival] = 1
    full, early, near = moving_modal_tail(
        context, spec.sources[0], drive, np.arange(cfg.num_samples) - arrival, 0.05, lambda _: None
    )
    # The analytic backend leaves its level to a crossover match; the moving
    # tail has the absolute level of a rigid box, 4 pi c^2 / (V w_n) per mode.
    first = c / (2 * max(room.dimensions_m))
    scale = 2 * c**2 / (np.prod(room.dimensions_m) * rate) / (0.015 * first)
    np.testing.assert_allclose(full, scale * reference, atol=1e-7 * scale)
    np.testing.assert_allclose(early, near, atol=1e-12)
    lowpass = butter(2, 80, btype="lowpass", fs=rate, output="sos")
    expected = sosfilt(lowpass, sosfilt(lowpass, full))
    np.testing.assert_allclose(early[:arrival + 800], expected[:arrival + 800], atol=1e-12)
    assert abs(near[arrival + 800:]).max() < 1e-12


@pytest.mark.parametrize(
    ("pattern", "alpha", "turn"),
    [("cardioid", 0.5, False), ("cardioid", 0.5, True), ("supercardioid", 0.37, False)],
)
def test_hybrid_modal_preserves_first_order_pressure_and_gradient(pattern, alpha, turn):
    base, _ = fixture("static", "v2")
    source = replace(base.sources[0], repeat=False)
    settings = replace(
        base.render_settings, hybrid_modal=True, spatial_late_correlation=True, modal_limit=32,
    )
    base = replace(base, duration_s=0.18, reference_rir="full", sources=(source,), render_settings=settings)
    assets = {source.asset_id: np.ones(1)}
    sensor = base.room.receivers[0]

    def render(directivity, yaw):
        pose = replace(sensor.pose, orientation_ypr_deg=[yaw, 0.0, 0.0])
        receiver = replace(sensor, pose=pose, directivity_id=directivity)
        keys = (MotionKeyframe(0.08, tuple(pose.position_m), (yaw + 225) % 360 - 180),) if turn else ()
        spec = replace(base, room=replace(base.room, receivers=[receiver]), receiver_keyframes=keys)
        rendered = render_dynamic_scene(spec, assets)
        return rendered.mixture / rendered.metadata["input_gain"]

    omni = render("omnidirectional", 0.0)
    dipole = render("figure_eight", 0.0)
    forward = render(pattern, 0.0)
    reverse = render(pattern, 180.0)
    assert np.linalg.norm(omni[1200:]) > 1e-4
    assert np.linalg.norm(dipole[1200:]) > 1e-4
    np.testing.assert_allclose(forward + reverse, 2.0 * alpha * omni, atol=1e-7)
    np.testing.assert_allclose(forward - reverse, 2.0 * (1.0 - alpha) * dipole, atol=1e-7)


def test_moving_hybrid_preserves_reference_and_cache_and_changes_tail():
    base, _ = fixture("static", "v2")
    src = base.sources[0]
    key = src.keyframes[0]
    end = replace(key, time_s=0.3, position_m=(key.position_m[0] - 0.4, *key.position_m[1:]))
    spec = replace(
        base, duration_s=0.3, reference_rir="full", sources=(replace(src, keyframes=(key, end)),),
        receiver_keyframes=(MotionKeyframe(0.3, (1, 2.7, 1.4)),),
        render_settings=DynamicRenderSettings(hybrid_modal=True, modal_limit=32),
    )
    assets = {src.asset_id: np.random.default_rng(1).normal(size=4800)}
    cache = DynamicRenderCache()
    result = render_dynamic_scene(spec, assets, cache=cache)
    replay = render_dynamic_scene(DynamicSceneSpec.from_dict(spec.to_dict()), assets, block_size=127)
    assert np.isfinite(result.mixture).all()
    assert result.metadata["hybrid_modal"]["truncated"]
    np.testing.assert_allclose(result.mixture, replay.mixture, atol=1e-6)
    np.testing.assert_array_equal(result.mixture, result.references["target"])
    off = replace(spec, render_settings=DynamicRenderSettings())
    assert not np.allclose(result.mixture, render_dynamic_scene(off, assets, cache=cache).mixture)
    for case in (spec, off):
        no_tail = render_dynamic_scene(replace(case, late_reverb=False), assets)
        assert "hybrid_modal" not in no_tail.metadata
        if case is spec:
            expected = no_tail.mixture
        else:
            np.testing.assert_array_equal(expected, no_tail.mixture)


def test_invalid_modal_settings():
    for kwargs in ({"hybrid_modal": 1}, {"modal_limit": 257}, {"modal_crossover_hz": 0}):
        with pytest.raises(ValueError):
            DynamicRenderSettings(**kwargs)
