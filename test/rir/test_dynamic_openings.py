"""Dynamic panels must track emission time even for stationary endpoints."""

from dataclasses import replace

import numpy as np
import pytest

from puresound.audio.rir.render.dynamic import DynamicRenderCache, render_dynamic_scene
from puresound.audio.rir.scene.dynamic import DynamicSceneSpec, MotionKeyframe
from puresound.audio.rir.scene.openings import (
    OpeningKeyframe,
    opening_state,
    opening_tracks,
    panel_geometry,
)
from puresound.audio.rir.scene.world_presets import world_preset


def scene():
    base = world_preset("occlusion")
    source = replace(
        base.sources[0],
        keyframes=(MotionKeyframe(0, (4, 2.5, 1.5), 180),),
        repeat=False,
    )
    return replace(
        base,
        room=replace(base.room, sources=base.room.sources[:1]),
        duration_s=0.4,
        sources=(source,),
        rir_algorithm="v2",
        max_order=0,
        late_reverb=False,
    )


def key(time, value):
    return OpeningKeyframe("screen", time, value)


def test_aperture_and_round_trip():
    spec = replace(scene(), opening_keyframes=(key(0.2, 1), key(0.3, 0)))
    assert DynamicSceneSpec.from_dict(spec.to_dict()) == spec
    tracks = opening_tracks(spec)
    assert panel_geometry(spec.room.objects, opening_state(tracks, 0.1))[0].z_min == 1
    assert panel_geometry(spec.room.objects, opening_state(tracks, 0.2)) == []
    assert (
        panel_geometry(spec.room.objects, opening_state(tracks, 0.4))
        == spec.room.objects
    )


@pytest.mark.parametrize("adaptive", [True, False])
def test_open_close_matches_static_impulses_and_invalidates_cache(adaptive):
    spec = scene()
    spec = replace(
        spec, render_settings=replace(spec.render_settings, adaptive_sampling=adaptive)
    )
    cache = DynamicRenderCache()
    x = np.zeros(6400)
    x[[320, 3200, 5600]] = 1
    assets = {spec.sources[0].asset_id: x}
    closed = render_dynamic_scene(spec, assets, cache=cache).mixture
    opened = render_dynamic_scene(
        replace(spec, room=replace(spec.room, objects=[])), assets
    ).mixture
    assert np.linalg.norm(opened - closed) > 0.01
    track = replace(
        spec, opening_keyframes=(key(0.08, 0), key(0.16, 1), key(0.24, 1), key(0.32, 0))
    )
    y = render_dynamic_scene(track, assets, cache=cache).mixture
    expected = closed.copy()
    expected[3000:5000] = opened[3000:5000]
    np.testing.assert_allclose(y, expected, atol=1e-6)
    np.testing.assert_allclose(
        render_dynamic_scene(spec, assets, cache=cache).mixture, closed, atol=1e-6
    )


def test_late_panel_endpoints():
    spec = replace(scene(), late_reverb=True)
    assets = {spec.sources[0].asset_id: np.array([1.0])}
    clear = replace(spec, room=replace(spec.room, objects=[]))
    panel = replace(spec, opening_keyframes=(key(0, 1),))
    np.testing.assert_allclose(
        render_dynamic_scene(panel, assets).mixture,
        render_dynamic_scene(clear, assets).mixture,
        atol=1e-6,
    )


def test_invalid_openings():
    spec = scene()
    for keys in (
        (key(-0.1, 0),),
        (key(0.5, 0),),
        (key(0, 0), key(0, 1)),
        (OpeningKeyframe("missing", 0, 1),),
    ):
        with pytest.raises(ValueError, match="opening"):
            replace(spec, opening_keyframes=keys)
    for v in (1.01, -0.1, True, np.nan):
        with pytest.raises(ValueError):
            key(0, v)
    with pytest.raises(ValueError, match="opening"):
        replace(spec, rir_algorithm="legacy", opening_keyframes=(key(0, 0),))


def test_adaptive_stationary_endpoints_resolve_rising_visibility_edge():
    base = scene()
    spec = replace(
        base,
        opening_keyframes=(key(0.4, 1),),
        render_settings=replace(
            base.render_settings, adaptive_sampling=True, occlusion="visibility"
        ),
    )
    signal = np.zeros(6400)
    signal[[4480, 4900]] = 1
    assets = {spec.sources[0].asset_id: signal}
    y = render_dynamic_scene(spec, assets)
    assert np.max(abs(y.mixture[:4900])) < 1e-6
    assert np.max(abs(y.mixture[4900:])) > 0.1
    times = np.array(y.timeline["times_s"])
    assert np.min(np.diff(times)) < 0.002


def test_retracting_upper_support_reveals_lower_model():
    spec = scene()
    obj = spec.room.objects[0]
    footprint = [[0.2, 2], [2.0, 2], [2.0, 3], [0.2, 3]]
    upper = replace(obj, footprint=footprint, z_min=1.26, z_max=1.30)
    lower = replace(obj, footprint=footprint, z_min=1.22, z_max=1.25, object_id="lower")
    spec = replace(
        spec,
        room=replace(spec.room, objects=[upper, lower]),
        max_order=2,
        opening_keyframes=(key(0.35, 1),),
    )
    result = render_dynamic_scene(spec, {spec.sources[0].asset_id: np.ones(6400)})
    assert np.isfinite(result.mixture).all()


def test_ceiling_panel_converges_to_clear_field():
    spec = scene()
    panel = replace(spec.room.objects[0], z_max=spec.room.dimensions_m[2])
    spec = replace(spec, room=replace(spec.room, objects=[panel]))

    def impulse(value):
        return render_dynamic_scene(
            replace(spec, opening_keyframes=(key(0, value),)),
            {spec.sources[0].asset_id: np.array([1.0])},
        ).mixture

    np.testing.assert_allclose(impulse(0.9999), impulse(1), atol=1e-6)


def test_height_clip_at_source_outside_panel_is_not_blocked():
    from puresound.audio.rir.path_events.geometry import segment_intersects_scene_object

    obj = replace(scene().room.objects[0], z_min=1.5)
    assert not segment_intersects_scene_object([1,2.5,1.4],[4,2.5,1.5],obj)
