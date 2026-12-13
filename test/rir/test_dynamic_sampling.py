"""Motion-dependent sampling, direct-path screen edges and convergence."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from puresound.audio.rir.render import dynamic
from puresound.audio.rir.render.dynamic_sampling import adaptive_grid, filter_frames
from puresound.audio.rir.scene.dynamic import DynamicRenderSettings
from tools.benchmark_world import ATOL, RTOL, fixture


def scene(name):
    spec, assets = fixture(name, "v2")
    return replace(
        spec,
        max_order=0,
        late_reverb=False,
        render_settings=DynamicRenderSettings(adaptive_sampling=True),
    ), assets


def test_fast_turn_and_screen_edge_refine_the_grid():
    for name in ("turn", "occlusion"):
        spec, _ = scene(name)
        if name == "turn":
            spec = replace(
                spec,
                duration_s=0.4,
                sources=tuple(
                    replace(
                        s,
                        keyframes=tuple(
                            replace(k, time_s=k.time_s / 10) for k in s.keyframes
                        ),
                    )
                    for s in spec.sources
                ),
            )
        times, crossings = adaptive_grid(spec)
        context = SimpleNamespace(
            times=times,
            crossings=crossings,
            settings=spec.render_settings,
            mic=np.array(spec.room.mic_pos),
        )
        source = spec.sources[0]
        updates = times[filter_frames(context, source)]
        assert set(k.time_s for k in source.keyframes) <= set(updates)
        assert np.all(np.diff(times) > 0)
        if name == "turn":
            assert np.max(np.diff(updates)) <= 0.005 + 1e-9
        else:
            edges = crossings[source.source_id]
            assert edges and edges <= set(updates)
            assert np.min(np.diff(sorted(edges))) <= 0.002


@pytest.mark.parametrize("name", ["approach", "turn", "occlusion"])
@pytest.mark.parametrize("full", [False, True])
def test_path_error_against_dense_filters(name, full):
    spec, assets = scene(name)
    if full:
        spec = replace(spec, max_order=2, late_reverb=True)
    candidate = dynamic.render_dynamic_scene(spec, assets)
    dense = replace(spec, render_settings=DynamicRenderSettings(geometry_step_ms=5))
    with patch.object(
        dynamic, "_update_frames", lambda ctx, src: np.arange(len(ctx.times))
    ):
        reference = dynamic.render_dynamic_scene(dense, assets)
    for key, samples in reference.audio().items():
        np.testing.assert_allclose(candidate.audio()[key], samples, atol=ATOL, rtol=RTOL)
    y = reference.stems["speaker-a"]
    assert np.linalg.norm(candidate.stems["speaker-a"] - y) < 0.01 * np.linalg.norm(y)


@pytest.mark.parametrize("mode", ["linear", "cubic_hermite", "minimum_jerk"])
def test_radial_doppler_tracks_instantaneous_velocity(mode):
    spec, assets = scene("static")
    src = spec.sources[0]
    a = replace(src.keyframes[0], position_m=(2.0, 2.5, 1.4))
    b = replace(a, time_s=4.0, position_m=(5.0, 2.5, 1.4))
    src = replace(src, keyframes=(a, b), trajectory=mode)
    spec = replace(
        spec,
        sources=(src,),
        render_settings=replace(spec.render_settings, air_absorption=False),
    )
    sr = spec.sample_rate
    assets[src.asset_id] = 0.1 * np.sin(2 * np.pi * 1000 * np.arange(4 * sr) / sr)
    signal = dynamic.render_dynamic_scene(spec, assets).mixture
    c = spec.room.environment.sound_speed_m_s
    center = round((2 + 2.5 / c) * sr)
    x = signal[center - 800 : center + 800]
    crossings = np.flatnonzero((x[:-1] < 0) & (x[1:] >= 0))
    roots = crossings - x[crossings] / (x[crossings + 1] - x[crossings])
    observed = sr / np.mean(np.diff(roots))
    assert observed == pytest.approx(
        1000 * c / (c + 0.75 * src.peak_speed_factor), abs=0.05
    )


def test_edge_kernel_interpolation_preserves_sharp_changes_and_keys():
    from puresound.audio.rir.render.dynamic_sampling import resolve_screen_filters

    times = np.array([0, 0.0025, 0.005])
    for midpoint, keys, expected in [
        (1.00001, set(), 1.0),
        (1.00001, {0.0025}, 1.00001),
        (0.1, set(), 0.1),
        (0.0, set(), 0.0),
    ]:
        kernels = np.array([[1.1], [midpoint], [0.9]])
        resolve_screen_filters(times, kernels, set(times), keys)
        assert kernels[1, 0] == expected
