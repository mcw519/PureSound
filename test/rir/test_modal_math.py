"""Independent checks of the real rigid-box modal model."""

from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from puresound.audio.rir.physics.wave.low_frequency import rigid_rectangular_room_modes
from puresound.audio.rir.render.low_frequency.analytic_modal import (
    AnalyticModalLowFrequencyBackend,
)
from puresound.audio.rir.render.low_frequency.pytard import (
    solve_modal_ard,
    _project_shared_modal_response,
)


def test_rigid_cube_degeneracy_and_cutoff():
    # In this cube f² = 100² times a sum of integer squares.
    for cutoff in (np.nextafter(300.0, 0.0), 300.0, np.nextafter(300.0, np.inf)):
        modes = rigid_rectangular_room_modes(
            (1.7,) * 3, max_frequency_hz=cutoff, sound_speed_m_s=340.0
        )
        expected = {
            k
            for k in product(range(4), repeat=3)
            if 0 < sum(i * i for i in k) <= (cutoff / 100) ** 2
        }
        assert {m.indices for m in modes} == expected
        assert len(modes) == len(expected)
        for m in modes:
            assert m.frequency_hz**2 == pytest.approx(
                10000 * sum(i * i for i in m.indices)
            )


@pytest.mark.parametrize("n", [1, 2, 7, 16])
def test_midpoint_cosine_gram(n):
    x = (np.arange(n) + 0.5) / n
    basis = np.cos(np.pi * np.outer(x, np.arange(n)))
    np.testing.assert_allclose(
        basis.T @ basis, np.diag([n] + [n / 2] * (n - 1)), atol=4e-14, rtol=0
    )


def test_v2_box_green_function_and_reciprocity():
    # The requested grid extends past temporal Nyquist on every axis.
    # Sum only the open sphere, independently of solver grid construction.
    dims = np.array([1.25, 1.5, 2.0])
    src = np.array([0.23, 0.47, 0.51])
    mic = np.array([0.82, 1.1, 1.31])
    count, rate, c = 97, 1700.0, 340.0
    params = SimpleNamespace(
        c=c,
        delta_t=1 / rate,
        number_of_samples=count,
        max_simulation_frequency=750.0,
        spatial_samples_per_wave_length=3.0,
    )

    def run(a, b):
        return solve_modal_ard(
            params, dims, b, a[None, :], np.ones(1), np, None, rir_algorithm="v2"
        )[0]

    expected = np.zeros(count)
    t = np.arange(count) / rate
    for indices in product(range(12), repeat=3):
        k = np.pi * np.array(indices) / dims
        omega = c * np.linalg.norm(k)
        if 0 < omega < np.pi * rate - 1e-10:
            mass = np.prod(np.where(k == 0, dims, dims / 2))
            expected += (
                np.prod(np.cos(k * src) * np.cos(k * mic))
                * np.sin(omega * t)
                / (omega * mass)
            )
    actual = run(src, mic)
    np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=0)
    np.testing.assert_allclose(run(mic, src), actual, atol=2e-13, rtol=0)


@pytest.mark.parametrize("r,angle", [(1.0, 0.23), (0.995, 0.81), (0.91, 3.0)])
def test_single_mode_decay(r, angle):
    c = np.cos(angle)
    # Slot zero is the excluded DC component.
    y = _project_shared_modal_response(
        np.r_[1.0, np.zeros(255)],
        np.array([2.0, 2 * r * c]),
        np.array([-1.0, -r * r]),
        np.array([[0.0, 1.0]]),
    )[0]
    n = np.arange(y.size)
    np.testing.assert_allclose(
        y, r ** (n - 1) * np.sin(n * angle) / np.sin(angle), atol=3e-12, rtol=0
    )
    energy = (y[1:] - r * c * y[:-1]) ** 2 + (r * np.sin(angle) * y[:-1]) ** 2
    np.testing.assert_allclose(energy, r ** (2 * n[:-1]), atol=2e-13, rtol=0)


def test_analytic_prefix_tail_bound():
    src = np.array([0.41, 0.63, 0.79])
    mic = np.array([2.01, 1.92, 1.39])
    dims = np.array([3.0, 3.0, 2.0])
    scene = SimpleNamespace(room_dim=dims, rt60=0.4, mic_pos=mic, source_pos=[src])
    cfg = SimpleNamespace(
        num_samples=1024,
        sample_rate=8000,
        sound_speed=340.0,
        low_fmin_hz=1.0,
        low_fmax_hz=500.0,
    )
    backend = AnalyticModalLowFrequencyBackend(num_modes_per_axis=3, max_modes=None)
    modes = [
        m
        for m in rigid_rectangular_room_modes(
            tuple(dims), max_frequency_hz=500.0, sound_speed_m_s=340.0
        )
        if max(m.indices) <= 3
    ]
    full = backend.simulate(scene, cfg)[0].astype(float)
    arrival = round(np.linalg.norm(src - mic) / cfg.sound_speed * cfg.sample_rate)
    t = np.maximum(np.arange(len(full)) - arrival, 0) / cfg.sample_rate
    for keep in (1, 7, len(modes) - 1, len(modes)):
        partial = replace(backend, max_modes=keep).simulate(scene, cfg)[0].astype(float)
        tail = np.zeros_like(full)
        bound = np.zeros_like(full)
        for m in modes[keep:]:
            k = np.pi * np.array(m.indices) / dims
            amp = (
                0.015
                * 2 ** np.count_nonzero(k)
                * np.prod(np.cos(k * src) * np.cos(k * mic))
            )
            envelope = (
                amp
                * modes[0].frequency_hz
                / m.frequency_hz
                * np.exp(-6.91 * t / scene.rt60)
            )
            bound += abs(envelope)
            tail += envelope * np.sin(2 * np.pi * m.frequency_hz * t)
        # Both backend outputs have already been rounded to float32.
        np.testing.assert_allclose(full - partial, tail, atol=5e-8, rtol=0)
        assert np.all(abs(full - partial) <= bound + 5e-8)


def test_spatial_tail_parseval_with_degenerate_modes():
    # Two modes share a frequency in a cube, yet their spatial error
    # contributions are orthogonal. One coordinate is constant in each.
    n = 7
    xyz = np.indices((n, n, n)) + 0.5
    modes = [(1, 2, 0), (2, 1, 0), (0, 3, 3), (0, 0, 6)]
    samples = []
    expected = 0.0
    for indices, amplitude in zip(modes, [1.2, -0.7, 0.31, 0.04]):
        k = np.array(indices)[:, None, None, None] * np.pi / n
        samples.append(amplitude * np.prod(np.cos(k * xyz), axis=0))
        expected += amplitude**2 * n**3 / 2 ** np.count_nonzero(indices)
    tail = np.sum(samples, axis=0)
    assert np.sum(tail**2) == pytest.approx(expected, rel=2e-14, abs=0)
