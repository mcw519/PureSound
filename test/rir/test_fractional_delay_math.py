"""Independent finite-grid checks of delay error, support and time transport."""

import numpy as np
import pytest

from puresound.audio.rir.path_events.fractional_delay import (
    causal_wideband_kernel,
    fractional_read,
    windowed_sinc_taps,
)
from puresound.audio.rir.path_events.renderer import causal_fractional_delay_kernel
from puresound.audio.rir.render.dynamic import _emission_positions, transport


@pytest.mark.parametrize("order", range(1, 9))
def test_lagrange_reproduces_scaled_polynomials(order):
    for f in (0, 0.125, 0.37, 0.5, 0.93, 1 - 5e-13):
        start, taps = causal_fractional_delay_kernel(9 + f, order=order)
        assert start == 9 + int(f > 1 - 1e-12)
        powers = np.arange(order + 1)
        actual = ((np.arange(order + 1) / order) ** powers[:, None]) @ taps
        np.testing.assert_allclose(
            actual, ((9 + f - start) / order) ** powers, atol=1e-12, rtol=0
        )


def test_wideband_phase_table_and_interpolated_moments():
    h = 1 / 1024
    powers = np.arange(4)
    matrix = np.arange(40.0) ** powers[:, None]
    for u in (0, 0.5):
        t = np.arange(1024) * h
        f = t + u * h
        kernels = [causal_wideband_kernel(3 + x) for x in f]
        assert all(start == 3 for start, _ in kernels)
        expected = f[:, None] ** powers
        expected[:, 2] += u * (1 - u) * h * h
        expected[:, 3] += u * (1 - u) * h * h * (3 * t + (1 + u) * h)
        actual = np.stack([taps for _, taps in kernels]) @ matrix.T
        np.testing.assert_allclose(actual, expected, atol=2e-10, rtol=0)
        np.testing.assert_allclose(actual[:, :2], expected[:, :2], atol=2e-13, rtol=0)


def test_sinc_frequency_grid_and_phase_midpoints():
    offsets, taps = windowed_sinc_taps(np.linspace(0, 1, 2049))
    np.testing.assert_array_equal(offsets, np.arange(-15, 17))
    # 897 bins from DC through 7/8 Nyquist, including the ripple near bin 886.
    for block in np.array_split(taps, 16):
        mag = abs(np.fft.rfft(block, n=2048, axis=1)[:, :897])
        assert np.max(abs(20 * np.log10(mag))) < 0.0123
    delta = (taps[:-1:2] + taps[2::2]) / 2 - taps[1::2]
    assert abs(delta).sum(axis=1).max() < 1.65e-6


@pytest.mark.parametrize("channels", [1, 2])
def test_transport_clips_support_without_wrapping(channels):
    x = np.arange(1.0, 11.0)
    if channels == 2:
        x = np.stack([x, -x])
    for delay in (0.0, 0.25, 15.5, 26.5, 27.0, 32.0, 100.0):
        moved = transport(x, delay, 12)
        assert moved.shape == x.shape[:-1] + (12,)
        expected = fractional_read(x, np.arange(12) - delay, block_size=3)
        np.testing.assert_allclose(moved, expected, atol=1e-13, rtol=0)
        if delay >= 27:
            assert not moved.any()


def test_fractional_read_zero_padding_and_clipping_budget():
    x = np.random.default_rng(43).uniform(-1, 1, 39)
    where = np.linspace(-19, 58, 581)
    whole = np.floor(where).astype(int)
    offsets, taps = windowed_sinc_taps(where - whole)
    indices = whole[:, None] + offsets
    clipped = (indices < 0) | (indices >= len(x))
    samples = x[indices % len(x)]
    periodic = (samples * taps).sum(axis=1)
    exact = (np.where(clipped, 0, samples) * taps).sum(axis=1)
    bound = (abs(taps) * clipped).sum(axis=1)
    assert np.all(abs(periodic - exact) <= bound + 1e-14)
    actual = fractional_read(x, where, block_size=11)
    np.testing.assert_allclose(actual, exact, atol=1.65e-6, rtol=0)
    assert not actual[clipped.all(axis=1)].any()


@pytest.mark.parametrize("slope", [-0.005, 0.005])
def test_affine_doppler_ratio(slope):
    t = np.arange(4096)
    delay = 30 + slope * t
    received = t + delay
    position = _emission_positions(received, len(t))
    interior = (position >= 16) & (position < len(t) - 17)
    ideal = (t[interior] - 30) / (1 + slope)
    np.testing.assert_allclose(position[interior], ideal, atol=1e-12, rtol=0)
    omega = 2 * np.pi * 0.125
    moved = transport(np.sin(omega * t), delay, len(t), block_size=37)
    np.testing.assert_allclose(
        moved[interior], np.sin(omega * ideal), atol=5e-4, rtol=0
    )


def test_piecewise_arrival_inverse_and_rejection():
    emitted = np.arange(6)
    delay = np.array([1.5, 1.75, 1.2, 1.1, 2.0, 2.1])
    position = _emission_positions(emitted + delay, 12)
    np.testing.assert_allclose(
        position + np.interp(position, emitted, delay),
        np.arange(12),
        atol=1e-14,
        rtol=0,
    )
    with pytest.raises(ValueError, match="non-monotone"):
        transport(np.ones(3), np.array([2.0, 1.0, 1.0]), 4)
