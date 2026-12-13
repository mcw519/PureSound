"""Cache invalidation must follow acoustic dependencies, including the common time grid."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from puresound.audio.rir.render import dynamic
from puresound.audio.rir.scene.world_presets import world_preset


def setup_scene(algorithm="legacy"):
    spec = replace(
        world_preset("turn", duration_s=0.25), rir_algorithm=algorithm, max_order=1
    )
    rng = np.random.default_rng(11)
    return spec, {s.asset_id: rng.normal(0, 0.1, 4000) for s in spec.sources}


def assert_equivalent(result, reference):
    assert result.timeline == reference.timeline
    for key, track in reference.audio().items():
        np.testing.assert_allclose(result.audio()[key], track, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("algorithm", ["legacy", "v2"])
def test_only_affected_sources_rerender(algorithm):
    spec, assets = setup_scene(algorithm)
    cache = dynamic.DynamicRenderCache()
    first, *others = spec.sources
    start, middle, end = first.keyframes
    with patch.object(
        dynamic, "_render_source", wraps=dynamic._render_source
    ) as render:
        result = dynamic.render_dynamic_scene(spec, assets, cache=cache)
        assert render.call_count == 3
        result.timeline["sources"][first.source_id]["poses"].clear()
        result.mixture[:] = 0
        result.metadata["rt60_s"].clear()
        assert cache._context.rt60
        repeated = dynamic.render_dynamic_scene(spec, assets, cache=cache)
        assert render.call_count == 3
        assert repeated.timeline["sources"][first.source_id]["poses"]
        assert repeated.mixture.any()
        moved = replace(first, keyframes=(start, replace(middle, yaw_deg=90), end))
        edited = replace(spec, sources=(moved, *others))
        changed = dynamic.render_dynamic_scene(edited, assets, cache=cache)
        assert render.call_count == 4
        retimed = replace(first, keyframes=(start, replace(middle, time_s=0.131), end))
        edited_time = replace(spec, sources=(retimed, *others))
        updated = dynamic.render_dynamic_scene(edited_time, assets, cache=cache)
        assert render.call_count == 7
    assert_equivalent(changed, dynamic.render_dynamic_scene(edited, assets))
    assert_equivalent(updated, dynamic.render_dynamic_scene(edited_time, assets))


def test_new_audio_reuses_geometry_and_kernels_but_not_stems():
    spec, assets = setup_scene()
    spec = replace(spec, late_reverb=False)
    cache = dynamic.DynamicRenderCache()
    dynamic.render_dynamic_scene(spec, assets, cache=cache)
    assets["fan"] *= 2
    with (
        patch.object(dynamic, "generate_scene_shoebox_path_events") as geometry,
        patch.object(dynamic, "render_path_events") as filters,
        patch.object(dynamic, "material_absorption_relaxation_models") as room,
    ):
        result = dynamic.render_dynamic_scene(spec, assets, cache=cache)
        geometry.assert_not_called()
        filters.assert_not_called()
        room.assert_not_called()
    assert_equivalent(result, dynamic.render_dynamic_scene(spec, assets))
    altered = replace(spec, max_order=0)
    assert_equivalent(
        dynamic.render_dynamic_scene(altered, assets, cache=cache),
        dynamic.render_dynamic_scene(altered, assets),
    )


def test_eviction_clear_and_interrupted_render():
    spec, assets = setup_scene()
    cache = dynamic.DynamicRenderCache(max_stems=1)

    def cancel(value, phase):
        if value > 0:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        dynamic.render_dynamic_scene(spec, assets, cache=cache, progress=cancel)
    assert not cache._stems
    result = dynamic.render_dynamic_scene(spec, assets, cache=cache)
    assert len(cache._stems) == 1
    assert_equivalent(result, dynamic.render_dynamic_scene(spec, assets))
    cache.clear()
    assert not cache._stems and cache._context is None


def test_static_keyframes_require_only_one_late_response():
    spec, assets = setup_scene()
    source = spec.sources[0]
    start = source.keyframes[0]
    static = replace(source, keyframes=(start, replace(start, time_s=spec.duration_s)))
    scene = replace(
        spec, sources=(static,), room=replace(spec.room, sources=spec.room.sources[:1])
    )
    with patch.object(
        dynamic,
        "couple_path_event_rir_with_fdn",
        wraps=dynamic.couple_path_event_rir_with_fdn,
    ) as couple:
        rendered = dynamic.render_dynamic_scene(scene, assets)
        assert couple.call_count == 1
    fixed = replace(scene, sources=(replace(static, keyframes=(start,)),))
    assert_equivalent(rendered, dynamic.render_dynamic_scene(fixed, assets))
