"""Finite zero-state LR4 checks independent of SciPy filter design."""

from types import SimpleNamespace

import numpy as np
import pytest

from puresound.audio.rir.contracts import HybridRIRConfig
from puresound.audio.rir.render.crossover import (
    clip_rir_before_physical_arrival,
    hybrid_crossover_with_metadata,
)


def config(**kwargs):
    return HybridRIRConfig(
        sample_rate=8000,
        duration=0.016,
        num_near_sources=2,
        num_far_sources=0,
        sound_speed=320,
        crossover_hz=1000,
        **kwargs,
    )


def kernel(cfg, lowpass):
    k = np.tan(np.pi * cfg.crossover_hz / cfg.sample_rate)
    a0 = 1 + np.sqrt(2) * k + k * k
    a1, a2 = 2 * (k * k - 1), 1 - np.sqrt(2) * k + k * k
    numerator = k * k * np.array([1, 2, 1]) if lowpass else np.array([1, -2, 1])
    impulse = np.zeros(cfg.num_samples)
    for i in range(len(impulse)):
        rhs = numerator[i] if i < 3 else 0.0
        if i >= 1:
            rhs -= a1 * impulse[i - 1]
        if i >= 2:
            rhs -= a2 * impulse[i - 2]
        impulse[i] = rhs / a0
    return np.convolve(impulse, impulse)[: cfg.num_samples]


@pytest.mark.parametrize("algorithm", ["legacy", "v2"])
@pytest.mark.parametrize("fade", [0, 1, 16, 200])
def test_finite_crossover(algorithm, fade):
    cfg = config(
        rir_algorithm=algorithm,
        match_crossover_energy=True,
        crossover_match_gain_range=(0.5, 2.0),
        tail_fade_ms=fade / 8,
        output_mode="calibrated",
    )
    scene = SimpleNamespace(source_distances=lambda: [0.51, 1.25])
    source = np.random.default_rng(16).normal(size=(2, cfg.num_samples))
    low = clip_rir_before_physical_arrival(source, scene, cfg)
    high = low * np.array([[1e-4], [1e4]])
    out, meta = hybrid_crossover_with_metadata(low, high, cfg)
    assert meta["low_band_gain_by_channel"] == [0.5, 2.0]
    assert meta["low_band_gain_clipped_channels"] == [0, 1]
    lp, hp = kernel(cfg, True), kernel(cfg, False)
    for ch, start in enumerate([12, 31]):
        assert not out[ch, :start].any()
        assert low[ch, start] == source[ch, start]
        gain = [0.5, 2.0][ch]
        expected = (gain * np.convolve(low[ch], lp) + np.convolve(high[ch], hp))[
            : cfg.num_samples
        ]
        count = min(fade, cfg.num_samples)
        if count:
            expected[-count:] *= np.sin(np.linspace(np.pi / 2, 0, count)) ** 2
            expected[-1] = 0
            assert out[ch, -1] == 0
        np.testing.assert_allclose(out[ch], expected, atol=1e-10, rtol=2e-6)
        bound = gain * max(abs(low[ch])) * sum(abs(lp)) + max(abs(high[ch])) * sum(
            abs(hp)
        )
        assert max(abs(out[ch])) <= bound


@pytest.mark.parametrize(
    "amplitude,target,active",
    [
        (0.0, 0.8, False),
        (1e-10, 0.8, False),
        (1e-7, 0.8, True),
        (1.0, 0.0, False),
        (1.0, 0.8, True),
    ],
)
def test_global_peak_gate(amplitude, target, active):
    cfg = config(
        match_crossover_energy=False,
        tail_fade_ms=0,
        normalize_peak=target,
        output_mode="peak_normalized",
    )
    x = np.zeros((2, cfg.num_samples))
    x[:, 7] = [amplitude, -amplitude / 4]
    out, _ = hybrid_crossover_with_metadata(x, x, cfg)
    reference = (kernel(cfg, True) + kernel(cfg, False))[:-7] * amplitude
    if active:
        reference *= target / max(abs(reference))
    np.testing.assert_allclose(out[0, 7:], reference, rtol=2e-6, atol=1e-18)
    np.testing.assert_array_equal(out[1], -out[0] / 4)
    assert not out[:, :7].any()
