"""Hybrid scoring windows are relative to each emission, including late emissions."""

from dataclasses import replace

import numpy as np
import pytest

from puresound.audio.rir.render.dynamic import render_dynamic_scene
from puresound.audio.rir.scene.dynamic import MotionKeyframe
from tools.evaluate_world_rir import classroom


@pytest.mark.parametrize("kind,seconds", [("direct", 0.006), ("early", 0.05)])
@pytest.mark.parametrize(
    "compensate,spatial,turn",
    [(False, False, False), (True, True, False), (True, True, True)],
)
def test_hybrid_limits_each_reference_impulse(kind, seconds, compensate, spatial, turn):
    base = classroom(30, 0, True)
    settings = replace(
        base.render_settings, band_energy_compensation=compensate,
        spatial_late_correlation=spatial, air_absorption=False, boundary_tail_ms=8,
        modal_crossover_hz=80,
    )
    scene = replace(
        base, duration_s=0.16, render_settings=settings, reference_rir=kind,
        near_radius_m=2.0, max_order=0,
        receiver_keyframes=(MotionKeyframe(0.16, tuple(base.room.mic_pos), 60.0),) if turn else (),
    )
    sr = scene.sample_rate
    source = scene.sources[0]
    audio = np.zeros(round(scene.duration_s * sr))
    audio[[0, -1]] = 0.2
    rendered = render_dynamic_scene(scene, {source.asset_id: audio})
    stem = rendered.stems[source.source_id]
    ref = rendered.references["target"]
    np.testing.assert_allclose(rendered.references["near"], ref, atol=1e-7)
    arrival = 1.35 * sr / scene.room.environment.sound_speed_m_s
    cutoff = int(arrival + seconds * sr)
    for onset, end in [(0, len(audio) - 1), (len(audio) - 1, len(ref))]:
        # Allow only the existing fractional-delay interpolator's ringing.
        assert np.max(np.abs(ref[onset + cutoff + 20:end])) < 1e-8
        assert np.max(np.abs(ref[onset:onset + cutoff])) > 1e-4
    np.testing.assert_allclose(ref[:cutoff - 20], stem[:cutoff - 20], atol=1e-7)


@pytest.mark.parametrize("kind,count", [("direct", 96), ("early", 800)])
def test_hybrid_exact_window_with_integer_arrival(kind, count):
    base = classroom(30, 0, True)
    sensor = base.room.receivers[0]
    delay = 64
    distance = base.room.environment.sound_speed_m_s * delay / base.sample_rate
    sensor = replace(sensor, pose=replace(sensor.pose, position_m=[4.5, 0.5 + distance, 1.5]))
    scene = replace(
        base, room=replace(base.room, receivers=[sensor]), reference_rir=kind,
        max_order=0, render_settings=replace(base.render_settings, air_absorption=False),
    )
    source = scene.sources[0]
    result = render_dynamic_scene(scene, {source.asset_id: np.array([0.2])})
    stop = delay + count
    reference = result.references["target"]
    np.testing.assert_allclose(reference[:stop], result.mixture[:stop], atol=1e-7)
    np.testing.assert_allclose(reference[stop:], 0, atol=1e-8)
    assert np.max(np.abs(result.mixture[stop:])) > 1e-6
