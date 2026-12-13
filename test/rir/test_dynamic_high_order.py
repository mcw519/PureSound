"""The delay bound can prune coherent images without changing the late bank."""

from dataclasses import replace

import numpy as np
import pytest

from puresound.audio.rir.render.dynamic import DynamicRenderCache, render_dynamic_scene
from puresound.audio.rir.scene.dynamic import DynamicRenderSettings, MotionKeyframe
from tools.benchmark_world import fixture


def moving_spec(order=4):
    base, _ = fixture("static", "v2")
    source = base.sources[0]
    key = source.keyframes[0]
    end = replace(key, time_s=0.16, position_m=(key.position_m[0] - 0.24, *key.position_m[1:]))
    return replace(
        base, max_order=order, duration_s=0.16,
        sources=(replace(source, keyframes=(key, end)),),
        receiver_keyframes=(MotionKeyframe(0.16, (1, 2.7, 1.4)),),
        render_settings=DynamicRenderSettings(late_field_order=3),
    )


def test_pruning_removes_images_and_preserves_all_outputs_with_receiver_motion():
    spec = moving_spec()
    src = spec.sources[0]
    assets = {src.asset_id: np.random.default_rng(23).normal(size=2560)}
    cache = DynamicRenderCache()
    pruned = render_dynamic_scene(spec, assets, cache=cache)
    assert pruned.metadata["early_path_pruning"]["active"]
    context = cache._context
    state = src.pose_at([0])[0]
    retained = context.events_at(src, state)
    complete = context.events_at(src, state, spec.max_order)
    assert len(retained) < len(complete)
    assert any(len(event.surface_ids) >= 3 for event in retained)
    assert max(len(event.surface_ids) for event in complete) == spec.max_order
    settings = replace(spec.render_settings, prune_early_paths=False)
    unpruned = render_dynamic_scene(replace(spec, render_settings=settings), assets)
    for name, samples in pruned.audio().items():
        np.testing.assert_allclose(samples, unpruned.audio()[name], atol=1e-6, rtol=1e-5)


def test_order_six_and_convergence_after_early_cutoff():
    spec = moving_spec(6)
    spec = replace(spec, render_settings=replace(spec.render_settings, mixing_time_ms=8, transition_ms=4))
    assets = {spec.sources[0].asset_id: np.random.default_rng(22).normal(size=2560)}
    sixth = render_dynamic_scene(spec, assets)
    fourth = render_dynamic_scene(replace(spec, max_order=4), assets)
    # The renderer reserves a different silent tail for each maximum order.
    np.testing.assert_allclose(sixth.mixture[:len(fourth.mixture)], fourth.mixture, atol=1e-6)
    assert np.max(abs(sixth.mixture[len(fourth.mixture):])) < 1e-6
    with pytest.raises(ValueError, match="order"):
        replace(spec, max_order=7)
    with pytest.raises(ValueError, match="order"):
        replace(spec, rir_algorithm="legacy", receiver_keyframes=())


def test_without_late_field_all_high_images_are_kept():
    spec = replace(moving_spec(3), late_reverb=False)
    assets = {spec.sources[0].asset_id: np.random.default_rng(7).normal(size=2560)}
    third = render_dynamic_scene(spec, assets)
    second = render_dynamic_scene(replace(spec, max_order=2), assets)
    assert not third.metadata["early_path_pruning"]["active"]
    assert not np.allclose(third.mixture[:len(second.mixture)], second.mixture)
