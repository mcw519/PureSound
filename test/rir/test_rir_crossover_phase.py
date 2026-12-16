from dataclasses import replace

import numpy as np
import pytest

from puresound.audio.rir.contracts import HybridRIRConfig
from puresound.audio.rir.render.crossover import (
    effective_crossover_match_band,
    hybrid_crossover,
    hybrid_crossover_with_metadata,
)
from puresound.audio.rir.render.high_frequency import (
    PyroomacousticsHighFrequencyBackend,
)
from puresound.audio.rir.render.hybrid import generate_hybrid_rir
from puresound.audio.rir.scene.sampling import HybridRIRScene


class _FixedBackend:
    def __init__(self, response):
        self.response = response

    def simulate(self, scene, config):
        return self.response


def _scene(config, direct_sample, height=1.5):
    distance = direct_sample * config.sound_speed / config.sample_rate
    return HybridRIRScene(
        room_dim=[6.0, 6.0, 3.5],
        rt60=0.4,
        mic_pos=[2.0, 3.0, height],
        source_pos=[[2.0 + distance, 3.0, height]],
        source_labels=["near_0"],
    )


def _config():
    return HybridRIRConfig(
        sample_rate=16000,
        duration=0.1,
        num_near_sources=1,
        num_far_sources=0,
        tail_fade_ms=0.0,
        output_mode="calibrated",
        match_crossover_energy=False,
        rir_algorithm="v2",
    )


@pytest.mark.parametrize("fc", [10, 20, 1000, 7970])
def test_match_band_keeps_crossover_inside_frequency_limits(fc):
    config = replace(_config(), crossover_hz=fc, match_crossover_energy=True)
    lo, hi = effective_crossover_match_band(config)
    assert 0 < lo < fc < hi < config.sample_rate / 2
    impulse = np.zeros((1, config.num_samples))
    impulse[0, 0] = 1
    _, metadata = hybrid_crossover_with_metadata(impulse, impulse, config)
    assert metadata["low_band_gain_by_channel"] == pytest.approx([1.0])


@pytest.mark.parametrize("fc", [250, 1000, 3200])
def test_lr4_complex_response_matches_warped_butterworth_pair(fc):
    config = replace(_config(), crossover_hz=fc)
    impulse = np.zeros((1, config.num_samples))
    impulse[0, 0] = 1
    zero = np.zeros_like(impulse)
    low = np.fft.rfft(hybrid_crossover(impulse, zero, config)[0].astype(float))
    high = np.fft.rfft(hybrid_crossover(zero, impulse, config)[0].astype(float))
    freq = np.fft.rfftfreq(config.num_samples, 1 / config.sample_rate)
    # Nyquist is the limit x -> infinity; check it via the all-pass sum.
    x = np.tan(np.pi * freq[:-1] / config.sample_rate) / np.tan(np.pi * fc / config.sample_rate)
    denominator = 1 - x**2 + 1j * np.sqrt(2) * x
    np.testing.assert_allclose(low[:-1], 1 / denominator**2, atol=2e-7, rtol=0)
    np.testing.assert_allclose(high[:-1], x**4 / denominator**2, atol=2e-7, rtol=0)
    np.testing.assert_allclose(abs(low + high), 1, atol=2e-7, rtol=0)


@pytest.mark.parametrize("delay", [0, 4, 8, 12, 16])
def test_lr4_relative_delay_at_crossover(delay):
    config = replace(_config(), crossover_hz=1000)
    impulse = np.zeros((1, config.num_samples))
    impulse[0, 0] = 1
    output = hybrid_crossover(impulse, np.roll(impulse, delay, axis=-1), config)
    omega = 2 * np.pi * config.crossover_hz / config.sample_rate
    response = output[0] @ np.exp(-1j * omega * np.arange(config.num_samples))
    assert abs(response) == pytest.approx(abs(np.cos(omega * delay / 2)), abs=2e-7)


def test_close_first_wall_reflection_preserves_physical_notch():
    config = _config()
    direct_sample, echo_sample = 32, 40
    sample_to_m = config.sound_speed / config.sample_rate
    height = 0.5 * sample_to_m * np.sqrt(echo_sample**2 - direct_sample**2)
    scene = _scene(config, direct_sample, height=height)
    signal = np.zeros((1, config.num_samples))
    signal[0, direct_sample] = 1.0
    signal[0, echo_sample] = 0.8
    backend = _FixedBackend(signal)

    output, metadata = generate_hybrid_rir(config, scene, backend, backend)
    assert metadata["crossover"]["phase_alignment_policy"] == "physical_backend_timing"
    np.testing.assert_array_equal(
        output.numpy(), hybrid_crossover(signal, signal, config)
    )
    at_crossover = output.numpy()[0] @ np.exp(
        -2j
        * np.pi
        * config.crossover_hz
        * np.arange(config.num_samples)
        / config.sample_rate
    )
    assert 20 * np.log10(abs(at_crossover)) == pytest.approx(-13.9794, abs=1e-4)


def test_pyroom_v2_removes_known_delay_before_trimming():
    pytest.importorskip("pyroomacoustics")
    config = replace(_config(), sound_speed=331.0, duration=100 / 16000)
    scene = _scene(config, 95.4)
    backend = PyroomacousticsHighFrequencyBackend(
        max_order=0, ray_tracing=False, air_absorption=False
    )
    signal = backend.simulate(scene, config)[0]

    assert signal.shape == (100,)
    assert not signal[:95].any()
    assert np.argmax(np.abs(signal)) == 95
    assert abs(signal[95]) > 0.01
