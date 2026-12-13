"""Trajectory shape, peak speed and editor agreement."""

from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from puresound.audio.rir.scene.dynamic import DynamicSceneSpec, DynamicSource, MotionKeyframe
from puresound.audio.rir.scene.world_presets import world_preset


def source(mode):
    return DynamicSource("speaker-a", "a", (
        MotionKeyframe(0, (2, 2.5, 1.4), 170, -170),
        MotionKeyframe(2, (3, 2.5, 1.4), -170, 170),
        MotionKeyframe(4, (2, 2.5, 1.4), -150, 150),
    ), trajectory=mode)


@pytest.mark.parametrize("mode,quarter", [("linear", 0.25), ("cubic_hermite", 0.15625), ("minimum_jerk", 0.103515625)])
def test_trajectories_hold_endpoints_follow_segments_and_unwrap_angles(mode, quarter):
    src = source(mode)
    times = [-1, 0, 0.5, 2, 4, 5]
    poses = src.pose_at(times)
    np.testing.assert_allclose(poses[:, 0], [2, 2, 2 + quarter, 3, 2, 2])
    np.testing.assert_allclose(poses[:, 3], [170, 170, 170 + 20 * quarter, 190, 210, 210])
    np.testing.assert_allclose(poses[:, 4], [-170, -170, -170 - 20 * quarter, -190, -210, -210])
    np.testing.assert_allclose(poses[:, 1:3], np.tile([2.5, 1.4], (len(times), 1)))
    np.testing.assert_array_equal(src.pose_at(0.5), poses[2])


@pytest.mark.parametrize("mode", ["cubic_hermite", "minimum_jerk"])
def test_eased_segments_stop_at_each_keyframe(mode):
    src = source(mode)
    dt = 1e-5
    for t in (0, 2, 4):
        p = src.pose_at(t)[0]
        assert abs((src.pose_at(t + dt)[0] - p) / dt) < 1e-4
        assert abs((p - src.pose_at(t - dt)[0]) / dt) < 1e-4
        if mode == "minimum_jerk":
            assert abs((src.pose_at(t + dt)[0] - 2 * p + src.pose_at(t - dt)[0]) / dt**2) < 1e-3


@pytest.mark.parametrize("mode,factor", [("linear", 1), ("cubic_hermite", 1.5), ("minimum_jerk", 1.875)])
def test_scene_validates_peak_speed_and_roundtrips(mode, factor):
    base = world_preset("turn", duration_s=2)
    end = 2 / factor
    src = replace(source(mode), keyframes=(MotionKeyframe(0, (2, 2.5, 1.4)), MotionKeyframe(1, (2 + end, 2.5, 1.4))))
    spec = replace(base, sources=(src,), room=replace(base.room, sources=base.room.sources[:1]))
    decoded = DynamicSceneSpec.from_dict(json.loads(json.dumps(spec.to_dict())))
    assert decoded.sources[0].trajectory == mode
    np.testing.assert_array_equal(decoded.sources[0].pose_at([0.1, 0.4]), src.pose_at([0.1, 0.4]))
    with pytest.raises(ValueError, match="source speed"):
        replace(spec, sources=(replace(src, keyframes=(src.keyframes[0], replace(src.keyframes[1], time_s=0.999))),))
    old = spec.to_dict()
    old["sources"][0].pop("trajectory")
    assert DynamicSceneSpec.from_dict(old).sources[0].trajectory == "linear"


def test_unknown_trajectory_is_rejected():
    with pytest.raises(ValueError, match="trajectory"):
        replace(source("linear"), trajectory="unknown")


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is required for editor parity")
@pytest.mark.parametrize("mode", ["linear", "cubic_hermite", "minimum_jerk"])
def test_editor_pose_and_peak_speed_match_renderer(mode):
    repo = Path(__file__).resolve().parents[2]
    src = source(mode)
    times = [-1, 0, 0.5, 1.9, 2, 2.1, 3.5, 4, 5]
    scene = world_preset("turn", duration_s=4).to_dict()
    scene["sources"] = [dict(source_id="speaker-a", keyframes=[dict(time_s=k.time_s, position_m=k.position_m, yaw_deg=k.yaw_deg, pitch_deg=k.pitch_deg) for k in src.keyframes], trajectory=mode)]
    data = dict(source=scene["sources"][0], times=times, scene=scene)
    script = """
const fs = require('node:fs');
const M = require('./puresound/web/static/world-model.js');
const d = JSON.parse(fs.readFileSync(0, 'utf8'));
const poses = d.times.map(t => { const p = M.pose(d.source, t); return [...p.position_m, p.yaw_deg, p.pitch_deg]; });
const limits = {speed_m_s: 0.8, min_mic_distance_m: 0.2};
console.log(JSON.stringify({poses, speed: M.segmentSpeed(d.source, 1), issues: M.keyframeIssues(d.scene, limits)}));
"""
    result = subprocess.run(["node", "-e", script], input=json.dumps(data), text=True, capture_output=True, check=True, cwd=repo)
    actual = json.loads(result.stdout)
    np.testing.assert_allclose(actual["poses"], src.pose_at(times), atol=1e-12)
    assert actual["speed"] == src.peak_speed_factor / 2
    assert bool([i for i in actual["issues"] if i["kind"] == "speed"]) == (src.peak_speed_factor / 2 > 0.8)
