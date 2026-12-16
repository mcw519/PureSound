"""Receiver-side transport and device integration tests."""

from dataclasses import replace
import json
from unittest.mock import patch

import numpy as np
import pytest

from puresound.audio.rir.render import dynamic
from puresound.audio.rir.render.device import device_reference, process_device
from puresound.audio.rir.scene.device import DEVICE_PRESETS
from puresound.audio.rir.scene.dynamic import DynamicSceneSpec, MotionKeyframe
from tools.benchmark_world import fixture


def setup_receiver():
    spec, assets = fixture("static", "v2")
    src = spec.sources[0]
    src = replace(src, keyframes=(MotionKeyframe(0, (3, 2.5, 1.4)),))
    transmitter = replace(spec.room.sources[0], directivity_id="omnidirectional")
    spec = replace(
        spec,
        room=replace(spec.room, sources=[transmitter]),
        sources=(src,),
        max_order=0,
        late_reverb=False,
        render_settings=replace(spec.render_settings, air_absorption=False),
    )
    return spec, assets


def test_receiver_speed_tolerance_is_independent_of_segment_duration():
    spec, _ = setup_receiver()
    mic = np.array(spec.room.mic_pos)
    with pytest.raises(ValueError, match="receiver speed"):
        replace(spec, receiver_keyframes=(MotionKeyframe(1e-12, tuple(mic + [5e-10, 0, 0])),))


def test_receiver_delay_at_speed_limit_matches_closed_form():
    spec, _ = setup_receiver()
    mic = np.array(spec.room.mic_pos)
    environment = replace(spec.room.environment, sound_speed_m_s=250.0)
    spec = replace(
        spec,
        room=replace(spec.room, environment=environment),
        receiver_keyframes=(MotionKeyframe(0.5, tuple(mic + [1, 0, 0])),),
    )
    context = dynamic._RenderContext(spec, spec.render_settings, {}, spec.sample_rate, 512)
    times = np.linspace(0, 0.48, 100)
    images = np.tile(mic + [2, 0, 0], (len(times), 1))
    delay, _ = context.reception(images, times)
    # 250 d = 2 - 2(t + d). Initial delay uses the microphone at t=0.
    expected = (2 - 2 * times) / 252
    bound = (2 / 250) ** 6 * np.abs(2 / 250 - expected)
    assert np.all(np.abs(delay - expected) <= bound + 1e-16)
    assert np.all(delay >= 0)
    assert np.all(np.diff(times + delay) > 0)


def test_moving_receiver_doppler_and_roundtrip():
    spec, assets = setup_receiver()
    spec = replace(spec, receiver_keyframes=(MotionKeyframe(4, (2.6, 2.5, 1.4)),))
    rebuilt = DynamicSceneSpec.from_dict(json.loads(json.dumps(spec.to_dict())))
    assert rebuilt.to_dict() == spec.to_dict()
    sr = spec.sample_rate
    assets["speaker-a"] = 0.1 * np.sin(2 * np.pi * 1000 * np.arange(sr * 4) / sr)
    rendered = dynamic.render_dynamic_scene(rebuilt, assets)
    assert rendered.timeline["receiver"][-1][:3] == [2.6, 2.5, 1.4]
    x = rendered.mixture[sr : sr * 3]
    roots = np.flatnonzero((x[:-1] < 0) & (x[1:] >= 0))
    zero = roots - x[roots] / (x[roots + 1] - x[roots])
    expected = 1000 * (1 + 0.4 / spec.room.environment.sound_speed_m_s)
    assert sr / np.mean(np.diff(zero)) == pytest.approx(expected, abs=0.005)


def test_microphone_turn_changes_directivity():
    spec, assets = setup_receiver()
    mic = replace(spec.room.receivers[0], directivity_id="cardioid")
    spec = replace(
        spec,
        room=replace(spec.room, receivers=[mic]),
        receiver_keyframes=(MotionKeyframe(2, tuple(spec.room.mic_pos), 180),),
    )
    y = dynamic.render_dynamic_scene(spec, assets).mixture
    assert np.max(np.abs(y[:8000])) > 0.001
    assert np.max(np.abs(y[40000:])) < 1e-7


def test_receiver_motion_reaches_late_field_and_invalidates_cache():
    spec, assets = setup_receiver()
    spec = replace(spec, max_order=1, late_reverb=True)
    cache = dynamic.DynamicRenderCache()
    original = dynamic.render_dynamic_scene(spec, assets, cache=cache)
    moved = replace(spec, receiver_keyframes=(MotionKeyframe(4, (2.2, 2.5, 1.4)),))
    result = dynamic.render_dynamic_scene(moved, assets, cache=cache)
    np.testing.assert_array_equal(
        result.mixture, dynamic.render_dynamic_scene(moved, assets).mixture
    )
    assert not np.allclose(result.mixture[-8000:], original.mixture[-8000:], atol=1e-10)


@pytest.mark.parametrize("trajectory", ["linear", "cubic_hermite", "minimum_jerk"])
def test_reject_crossing_between_receiver_and_source_keys(trajectory):
    spec, _ = setup_receiver()
    src = replace(
        spec.sources[0],
        trajectory=trajectory,
        keyframes=(MotionKeyframe(0, (3, 2.5, 1.4)), MotionKeyframe(4, (1, 2.5, 1.4))),
    )
    with pytest.raises(ValueError, match="too close"):
        replace(
            spec, sources=(src,), receiver_keyframes=(MotionKeyframe(4, (3, 2.5, 1.4)),)
        )


def test_device_edits_skip_propagation_and_pass_references_through_linear_stages():
    spec, assets = setup_receiver()
    cache = dynamic.DynamicRenderCache()
    original = dynamic.render_dynamic_scene(spec, assets, cache=cache)
    assert "ideal" not in original.audio()
    assert original.acoustic_references is original.references
    assert original.acoustic_reference_stems is original.reference_stems
    assert original.device_references is original.device_reference_stems is None
    assert original.metadata["reference_domain"] == "acoustic"
    assert not any(k.startswith("acoustic-") for k in original.audio())
    devices = [
        DEVICE_PRESETS[n] for n in ("smartphone", "laptop", "headset", "conference")
    ]
    devices.append(replace(DEVICE_PRESETS["smartphone"], gain_db=6, agc=True))
    for device in devices:
        changed = replace(spec, device=device)
        rebuilt = DynamicSceneSpec.from_dict(json.loads(json.dumps(changed.to_dict())))
        with patch.object(dynamic, "_render_source", side_effect=AssertionError):
            result = dynamic.render_dynamic_scene(rebuilt, assets, cache=cache)
        np.testing.assert_array_equal(result.audio()["ideal"], original.mixture)
        assert not np.array_equal(result.mixture, original.mixture)
        assert result.device_references is result.references
        assert result.device_reference_stems is result.reference_stems
        assert result.metadata["reference_domain"] == "device"
        # References take the linear stages with the gain the mixture produced.
        sr = spec.sample_rate
        _, gain = process_device(
            original.mixture, sr, device, spec.seed, return_gain=True
        )
        for before, acoustic, after, prefix in (
            (
                original.references,
                result.acoustic_references,
                result.references,
                "reference-",
            ),
            (
                original.reference_stems,
                result.acoustic_reference_stems,
                result.reference_stems,
                "reference-source-",
            ),
        ):
            for key, reference in before.items():
                np.testing.assert_array_equal(acoustic[key], reference)
                assert result.audio()["acoustic-" + prefix + key] is acoustic[key]
                assert result.audio()[prefix + key] is after[key]
                assert not np.shares_memory(acoustic[key], after[key])
                np.testing.assert_array_equal(
                    after[key], device_reference(reference, sr, device, gain)
                )
        for key, stem in original.stems.items():
            np.testing.assert_array_equal(result.stems[key], stem)


@pytest.mark.parametrize("trajectory", ["cubic_hermite", "minimum_jerk"])
def test_late_pose_spacing_respects_peak_speed(trajectory):
    spec, _ = setup_receiver()
    src = replace(
        spec.sources[0],
        trajectory=trajectory,
        keyframes=(MotionKeyframe(0, (1, 2, 1)), MotionKeyframe(4, (4, 2, 1), 170)),
    )
    _, poses = dynamic._late_poses(src, spec.render_settings)
    assert (
        np.max(np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=1))
        <= spec.render_settings.late_pose_spacing_m
    )
    assert (
        np.max(np.abs(np.diff(poses[:, 3]))) <= spec.render_settings.late_pose_turn_deg
    )


@pytest.mark.parametrize("moving", [False, True])
def test_tabletop_paths_do_not_overwrite_each_other(moving):
    from puresound.audio.rir.scene.schema import SceneObject

    spec, assets = fixture("static", "v2")
    table = SceneObject(
        "desk",
        "table",
        [[0.4, 2], [1.6, 2], [1.6, 3], [0.4, 3]],
        0,
        1.2,
        next(iter(spec.room.materials)),
        0.3,
        0.1,
    )
    spec = replace(
        spec,
        room=replace(spec.room, objects=[table]),
        max_order=1,
        late_reverb=False,
        receiver_keyframes=((MotionKeyframe(4, (1.1, 2.5, 1.4)),) if moving else ()),
    )
    with patch.object(
        dynamic, "render_path_events", wraps=dynamic.render_path_events
    ) as render:
        dynamic.render_dynamic_scene(spec, assets)
    ids = {call.args[0][0].event_id for call in render.call_args_list}
    assert any(key.endswith(":direct:support") for key in ids)
    assert any(":image:" in key and key.endswith(":support") for key in ids)
