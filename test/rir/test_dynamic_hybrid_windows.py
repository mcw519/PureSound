"""Hybrid scoring windows are relative to each emission, including late emissions."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.signal import butter, lfilter

from puresound.audio.rir.render.dynamic import render_dynamic_scene
from puresound.audio.rir.scene.device import DEVICE_PRESETS, DeviceSettings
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


def integer_arrival_scene(kind):
    base = classroom(30, 0, True)
    sensor = base.room.receivers[0]
    delay = 64
    distance = base.room.environment.sound_speed_m_s * delay / base.sample_rate
    sensor = replace(sensor, pose=replace(sensor.pose, position_m=[4.5, 0.5 + distance, 1.5]))
    return replace(
        base, room=replace(base.room, receivers=[sensor]), reference_rir=kind,
        max_order=0, near_radius_m=2.0,
        render_settings=replace(base.render_settings, air_absorption=False),
    )


@pytest.mark.parametrize("kind,count", [("direct", 96), ("early", 800)])
def test_hybrid_exact_window_with_integer_arrival(kind, count):
    scene = integer_arrival_scene(kind)
    source = scene.sources[0]
    result = render_dynamic_scene(scene, {source.asset_id: np.array([0.2])})
    stop = 64 + count
    reference = result.references["target"]
    np.testing.assert_allclose(reference[:stop], result.mixture[:stop], atol=1e-7)
    np.testing.assert_allclose(reference[stop:], 0, atol=1e-8)
    assert np.max(np.abs(result.mixture[stop:])) > 1e-6


def test_direct_keeps_the_first_wall_reflection_inside_six_ms():
    scene = integer_arrival_scene("direct")
    scene = replace(
        scene,
        late_reverb=False,
        render_settings=replace(scene.render_settings, hybrid_modal=False),
    )
    clips = {scene.sources[0].asset_id: np.array([0.2])}
    direct = render_dynamic_scene(scene, clips)
    reflected = render_dynamic_scene(replace(scene, max_order=1), clips)
    # The source is 0.5 m from the rear wall. Its image adds 1 m of travel.
    echo = 64 + round(scene.sample_rate / scene.room.environment.sound_speed_m_s)
    assert echo < 64 + 96
    ref = reflected.acoustic_references["target"]
    assert abs(ref[echo] - direct.references["target"][echo]) > 0.01
    assert ref[echo] == pytest.approx(reflected.mixture[echo], abs=1e-7)
    # Allow the fractional-delay kernel to ring after the acoustic cutoff.
    end = 64 + 96 + 16
    np.testing.assert_allclose(ref[end:], 0, atol=1e-8)
    assert np.max(abs(reflected.mixture[end:])) > 0.01


@pytest.mark.parametrize("kind,count", [("direct", 96), ("early", 800)])
@pytest.mark.parametrize(
    "device",
    [
        DEVICE_PRESETS["smartphone"],
        DEVICE_PRESETS["headset"],
        DeviceSettings(high_cut_hz=80, sensitivity_db=-3, gain_db=6),
    ],
    ids=["smartphone", "headset", "lowpass"],
)
def test_device_filter_runs_after_each_acoustic_window(kind, count, device):
    scene = replace(integer_arrival_scene(kind), device=device)
    source = scene.sources[0]
    x = np.zeros(round(scene.duration_s * scene.sample_rate))
    x[[0, -1]] = 0.2
    result = render_dynamic_scene(scene, {source.asset_id: x})
    assert result.metadata["reference_window_domain"] == "acoustic"
    assert result.metadata["reference_window_s"] == count / scene.sample_rate
    acoustic = result.acoustic_references["target"]
    scored = result.device_references["target"]
    # Independent transfer-function implementation, starting from rest once
    # for the entire recording. Do not reset the filter at either cutoff.
    expected = acoustic.astype(float)
    for cutoff, band in (
        (device.low_cut_hz, "highpass"),
        (device.high_cut_hz, "lowpass"),
    ):
        if cutoff:
            b, a = butter(2, cutoff, btype=band, fs=scene.sample_rate)
            expected = lfilter(b, a, expected)
    expected *= 10 ** ((device.sensitivity_db + device.gain_db) / 20)
    np.testing.assert_allclose(scored, expected, rtol=1e-6, atol=1e-9)
    for onset, end in [(0, len(x) - 1), (len(x) - 1, len(acoustic))]:
        stop = onset + 64 + count
        assert np.max(np.abs(acoustic[onset:stop])) > 1e-4
        np.testing.assert_allclose(acoustic[stop:end], 0, atol=1e-8)
        assert np.max(np.abs(scored[stop:end])) > 1e-8
    for policy in ("near", "speech"):
        np.testing.assert_array_equal(result.acoustic_references[policy], acoustic)
        np.testing.assert_array_equal(result.references[policy], scored)


@pytest.mark.parametrize("kind", ["full", "anechoic"])
def test_full_and_anechoic_definitions_precede_the_device(kind):
    device = DeviceSettings(gain_db=6, clip_level=0.01, quantization_bits=8)
    scene = replace(integer_arrival_scene(kind), device=device)
    src = scene.sources[0]
    result = render_dynamic_scene(scene, {src.asset_id: np.array([0.2])})
    acoustic = result.acoustic_reference_stems[src.source_id]
    if kind == "full":
        np.testing.assert_array_equal(acoustic, result.stems[src.source_id])
        np.testing.assert_array_equal(acoustic, result.ideal_mixture)
    else:
        dry = np.zeros_like(acoustic)
        dry[64] = 0.2 * result.metadata["input_gain"]
        np.testing.assert_allclose(acoustic, dry, atol=1e-7)
    np.testing.assert_allclose(
        result.references["target"], acoustic * 10 ** (6 / 20), rtol=2e-7
    )
    assert np.max(np.abs(result.references["target"])) > np.max(np.abs(result.mixture))


def test_agc_without_filters_adds_no_tail_or_self_noise_to_the_reference():
    scene = replace(
        integer_arrival_scene("direct"),
        device=DeviceSettings(agc=True, self_noise_dbfs=-35, saturation_drive_db=12),
    )
    result = render_dynamic_scene(scene, {scene.sources[0].asset_id: np.array([0.2])})
    stop = 64 + 96
    scored = result.device_references["target"]
    assert abs(scored[64]) > 1e-3
    np.testing.assert_allclose(scored[stop:], 0, atol=1e-8)
    assert np.std(result.mixture[stop:]) > 1e-3
