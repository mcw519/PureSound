"""Independent dense oracle for the centered, mirrored fourth-order solver."""

from dataclasses import replace

import numpy as np
import pytest

from puresound.audio.rir.physics.impedance.admittance import (
    FirstOrderRelaxationAdmittance,
    PassiveResonantAdmittance,
)
from puresound.audio.rir.physics.wave.fdtd import (
    FDTDReferenceConfig,
    _accumulate_fourth_order_mimetic_divergence,
    simulate_fdtd_reference,
)


def _operators(shape, courant):
    cells = np.arange(np.prod(shape)).reshape(shape)
    gradients, traces, weights = [], [], []
    for axis, scale in enumerate(courant):
        lines = np.moveaxis(cells, axis, -1).reshape(-1, shape[axis])
        for line in lines:
            basis = np.zeros((line.size, cells.size))
            basis[np.arange(line.size), line] = 1
            diff = np.diff(basis, axis=0)
            # Missing outer differences vanish under even reflection.
            grad = 26 * diff
            grad[1:] -= diff[:-1]
            grad[:-1] -= diff[1:]
            gradients.append(-scale * grad / 24)
            for side in (basis, basis[::-1]):
                traces.append(np.array([15, -10, 3]) @ side[:3] / 8)
                weights.append(scale)
    return np.vstack(gradients), np.stack(traces), np.array(weights)


@pytest.mark.parametrize(
    "lo,hi,asymmetric",
    [
        (0.6, 0.0, False),
        (0.0, 0.6, False),
        (0.0, 0.0, False),
        (0.0, 0.0, True),
    ],
)
@pytest.mark.parametrize("driven", [False, True], ids=["impulse", "burst"])
def test_centered_corner_energy_and_rir(lo, hi, asymmetric, driven):
    shape = (6, 7, 8)
    dims = np.array([0.58, 0.72, 0.81])
    speed, steps, frequency = 343.0, 64, 120.0
    dt = 0.25 / (speed * (7 / 6) * np.linalg.norm(np.array(shape) / dims))
    config = FDTDReferenceConfig(
        room_dim_m=tuple(dims[::-1]),
        grid_spacing_m=0.1,
        duration_s=(steps - 0.5) * dt,
        cfl=0.25,
        source_position_m=(0.1, 0.1, 0.1),
        receiver_position_m=(0.2, 0.2, 0.2),
        sound_speed_m_s=speed,
        spatial_derivative_order=4,
        near_wall_closure="fourth_order_mirrored",
        boundary_pressure_scheme="face_quadratic_time_centered",
    )
    corner = np.zeros(shape)
    corner[0, 0, 0] = 1
    static = 0.08
    # The resonant case uses two independent oscillator states per branch.
    resonant = lo == hi == 0
    frequencies = (320.0, 1600.0) if resonant else ()
    quality = (2.0, 32.0) if resonant else ()
    peaks = (0.6, 7.5) if resonant else ()
    if resonant:
        model = PassiveResonantAdmittance(
            normalized_admittance_static=static,
            resonance_frequencies_hz=frequencies,
            quality_factors=quality,
            peak_normalized_admittances=peaks,
        )
    else:
        model = FirstOrderRelaxationAdmittance(
            normalized_admittance_infinite=static + hi,
            normalized_admittance_relaxation=lo - hi,
            relaxation_frequency_hz=frequency,
        )
    if asymmetric:
        # _operators visits Z, Y, X and alternates low/high ends per line.
        sides = (("floor", "ceiling"), ("south", "north"), ("west", "east"))
        gains = {
            "west": 0.01,
            "east": 0.13,
            "south": 0.27,
            "north": 0.42,
            "floor": 0.68,
            "ceiling": 0.91,
        }
        model = {
            name: replace(model, normalized_admittance_static=g)
            for name, g in gains.items()
        }
        static = np.concatenate(
            [
                np.tile([gains[left], gains[right]], corner.size // shape[axis])
                for axis, (left, right) in enumerate(sides)
            ]
        )
    signal = np.zeros(steps)
    signal[0] = 1
    if driven:
        signal[1:24] = np.random.default_rng(23).normal(scale=0.2, size=23)
    result = simulate_fdtd_reference(
        config,
        boundary_admittance=model,
        source_signal=signal,
        source_spatial_weights_zyx=corner,
        receiver_spatial_weights_zyx=corner,
        remove_output_dc=False,
    )
    assert result.time_step_s == pytest.approx(dt, rel=1e-14)
    K, B, weights = _operators(shape, speed * dt * np.array(shape) / dims)
    assert np.linalg.norm(K, 2) <= 2 * result.effective_interior_cfl + 1e-12
    a = np.pi * frequency * dt
    gain = static + (lo * a + hi) / (1 + a)
    alpha = np.tan(np.pi * dt * np.asarray(frequencies))[:, None]
    damping = alpha / np.asarray(quality)[:, None]
    peak = np.asarray(peaks)[:, None]
    denominator = 1 + damping + alpha**2
    gain += np.sum(peak * damping / denominator)
    velocity = np.zeros((len(peaks), B.shape[0]))
    displacement = np.zeros_like(velocity)
    lift = B.T * weights
    load = (lift * gain) @ B / 2
    inverse = np.linalg.inv(np.eye(corner.size) + load)
    p = np.zeros(corner.size)
    v = np.zeros(K.shape[0])
    x = np.zeros(B.shape[0])
    expected = []
    energy = 0.0
    for i in range(steps):
        v += K @ p
        rhs = p - K.T @ v - load @ p - lift @ ((lo - hi) * x / (1 + a))
        history = velocity - alpha * displacement
        rhs -= lift @ np.sum(peak * history / denominator, axis=0)
        rhs += signal[i] * corner.ravel()
        q = inverse @ rhs
        injected = signal[i] * (p[0] + q[0])
        u = B @ ((p + q) / 2)
        y = (x + a * u) / (1 + a)
        x = 2 * y - x
        midpoint = (history + damping * u) / denominator
        velocity = 2 * midpoint - velocity
        displacement += 2 * alpha * midpoint
        p = q
        stored = (lo + hi) / (2 * a) * (weights @ (x * x))
        stored += np.sum(
            peak / (2 * damping) * (velocity**2 + displacement**2) * weights
        )
        total = p @ p + v @ v + v @ (K @ p) + stored
        loss = 2 * (weights @ (static * u * u + lo * y * y + hi * (u - y) ** 2))
        loss += 2 * np.sum(weights * peak * midpoint**2)
        assert total + loss == pytest.approx(energy + injected, abs=2e-13, rel=0)
        energy = total
        expected.append(p[0])
    np.testing.assert_allclose(result.rir, expected, atol=2e-12, rtol=0)


@pytest.mark.parametrize("ratio,quality", [(0.01, 0.5), (0.125, 80.0), (0.49, 15.0)])
def test_resonant_biquad_ringdown(ratio, quality):
    rate, peak = 48000.0, 3.0
    model = PassiveResonantAdmittance(
        normalized_admittance_static=0.0,
        resonance_frequencies_hz=(ratio * rate,),
        quality_factors=(quality,),
        peak_normalized_admittances=(peak,),
    )
    ((b0, b1, b2, a1, a2),) = model.digital_biquad_coefficients(rate)
    a = np.tan(np.pi * ratio)
    d = a / quality
    x = z = u1 = u2 = out1 = out2 = energy = 0.0
    signal = np.zeros(4096)
    signal[:256] = np.sin(2 * np.pi * ratio * np.arange(256))
    for i, u in enumerate(signal):
        history = b1 * u1 + b2 * u2 - a1 * out1 - a2 * out2
        tail = b2 * u1 - a2 * out1
        factor = peak / (1 + d + a * a)
        assert history == pytest.approx(factor * (x - a * z), abs=2e-11, rel=0)
        assert tail == pytest.approx(factor * (-x - a * z), abs=2e-11, rel=0)
        out = b0 * u + history
        u2, u1, out2, out1 = u1, u, out1, out
        y = (x - a * z + d * u) / (1 + d + a * a)
        assert out == pytest.approx(peak * y, abs=2e-11, rel=0)
        x, z = 2 * y - x, z + 2 * a * y
        stored = peak * (x * x + z * z) / (2 * d)
        assert stored + 2 * peak * y * y == pytest.approx(
            energy + 2 * u * out, abs=1e-10
        )
        energy = stored
        if i == 255:
            charged = energy
    assert 0 < charged and energy < charged * 1e-5


@pytest.mark.parametrize("shape", [(6, 6, 6), (7, 8, 9)])
def test_full_grid_divergence_matches_transpose(shape):
    scales = np.array([0.13, 0.21, 0.09])
    K, B, weights = _operators(shape, scales)
    rng = np.random.default_rng(42)
    divergence = np.zeros(shape)
    interior, outward = [], []
    for axis, scale in enumerate(scales):
        size = list(shape)
        size[axis] += 1
        velocity = rng.normal(size=size)
        lines = np.moveaxis(velocity, axis, -1).reshape(-1, size[axis])
        interior.append(lines[:, 1:-1].ravel())
        outward.append(np.column_stack((-lines[:, 0], lines[:, -1])).ravel())
        _accumulate_fourth_order_mimetic_divergence(
            divergence,
            velocity,
            axis=axis,
            inverse_spacing_m=scale,
            boundary_pressure_scheme="face_quadratic_time_centered",
            near_wall_closure="fourth_order_mirrored",
        )
    expected = K.T @ np.concatenate(interior) + B.T @ (
        weights * np.concatenate(outward)
    )
    np.testing.assert_allclose(divergence.ravel(), expected, atol=2e-14, rtol=0)


@pytest.mark.parametrize("shape", [(6, 6, 6), (7, 8, 9)])
def test_indexed_gradient_columns_match_every_interior_face(shape):
    # Batch one unit velocity per interior face. The resulting divergence
    # rows must equal the signed gradient evaluated on every cell basis.
    scales = np.array([0.13, 0.21, 0.09])
    K, _, _ = _operators(shape, scales)
    start = 0
    for axis, scale in enumerate(scales):
        size = list(shape)
        size[axis] += 1
        indices = np.moveaxis(np.arange(np.prod(size)).reshape(size), axis, -1)
        interior = indices[..., 1:-1].ravel()
        count = interior.size
        velocity = np.zeros((count, *size))
        velocity.reshape(count, -1)[np.arange(count), interior] = 1
        result = np.zeros((count, *shape))
        _accumulate_fourth_order_mimetic_divergence(
            result,
            velocity,
            axis=axis + 1,
            inverse_spacing_m=scale,
            boundary_pressure_scheme="face_quadratic_time_centered",
            near_wall_closure="fourth_order_mirrored",
        )
        np.testing.assert_allclose(
            result.reshape(count, -1), K[start : start + count], atol=1e-15, rtol=0
        )
        start += count
    assert start == len(K)


def test_six_wall_outward_flux_basis():
    shape = (6, 7, 8)
    scales = np.array([0.13, 0.21, 0.09])
    _, traces, weights = _operators(shape, scales)
    start = 0
    for axis, scale in enumerate(scales):
        size = list(shape)
        size[axis] += 1
        indices = np.moveaxis(np.arange(np.prod(size)).reshape(size), axis, -1)
        boundary = indices[..., [0, -1]].ravel()
        count = boundary.size
        velocity = np.zeros((count, *size))
        velocity.reshape(count, -1)[np.arange(count), boundary] = np.tile(
            [-1, 1], count // 2
        )
        result = np.zeros((count, *shape))
        _accumulate_fourth_order_mimetic_divergence(
            result,
            velocity,
            axis=axis + 1,
            inverse_spacing_m=scale,
            boundary_pressure_scheme="face_quadratic_time_centered",
            near_wall_closure="fourth_order_mirrored",
        )
        block = slice(start, start + count)
        np.testing.assert_allclose(
            result.reshape(count, -1),
            traces[block] * weights[block, None],
            atol=1e-15,
            rtol=0,
        )
        start += count
    assert start == len(traces)


def _analytic_pressure(rhs, courant, sides, gains):
    """Unnormalized row basis from Eigenbasis.lean, independent of eigh."""
    q = np.array([[15, -10, 3], [2, 3, 0], [-9, 6, 65]])
    back = np.array([[195, 668, -9], [-130, 1002, 6], [39, 0, 65]]) / 4342
    forward = inverse = np.eye(1)
    denominator = np.ones(rhs.shape)
    for axis, (low, high) in enumerate(sides):
        size = rhs.shape[axis]
        transform = np.eye(size)
        undo = np.eye(size)
        for name, indices in ((low, [0, 1, 2]), (high, [size - 1, size - 2, size - 3])):
            block = np.ix_(indices, indices)
            transform[block] = q
            undo[block] = back
            np.moveaxis(denominator, axis, 0)[indices[0]] += (
                334 * gains[name] * courant[axis] / 128
            )
        forward = np.kron(forward, transform)
        inverse = np.kron(inverse, undo)
    return inverse @ ((forward @ rhs.ravel()) / denominator.ravel())


@pytest.mark.parametrize("shape", [(6, 6, 6), (6, 7, 8)])
def test_implicit_solve_full_pressure_matches_dense_gram(shape):
    # With zero histories, a single source sample supplies an arbitrary RHS.
    # Read each pressure cell via the public receiver, without reimplementing eigh.
    dims = np.array(shape) * 0.1 + np.array([-0.02, 0.02, 0.01])
    speed = 343.0
    dt = 0.25 / (speed * (7 / 6) * np.linalg.norm(np.array(shape) / dims))
    config = FDTDReferenceConfig(
        room_dim_m=tuple(dims[::-1]),
        grid_spacing_m=0.1,
        duration_s=0.5 * dt,
        cfl=0.25,
        sound_speed_m_s=speed,
        source_position_m=(0.1, 0.1, 0.1),
        receiver_position_m=(0.2, 0.2, 0.2),
        spatial_derivative_order=4,
        near_wall_closure="fourth_order_mirrored",
        boundary_pressure_scheme="face_quadratic_time_centered",
    )
    # Include a rigid block with repeated zero eigenvalues.
    gains = {
        "floor": 0.0,
        "ceiling": 0.11,
        "south": 0.26,
        "north": 0.43,
        "west": 0.71,
        "east": 1.2,
    }
    walls = {
        name: FirstOrderRelaxationAdmittance(
            normalized_admittance_infinite=g,
            normalized_admittance_relaxation=0.0,
            relaxation_frequency_hz=120.0,
        )
        for name, g in gains.items()
    }
    rhs = np.random.default_rng(2026).normal(size=shape)
    _, B, weights = _operators(shape, speed * dt * np.array(shape) / dims)
    sides = (("floor", "ceiling"), ("south", "north"), ("west", "east"))
    gain = np.concatenate(
        [
            np.tile([gains[lo], gains[hi]], rhs.size // shape[axis])
            for axis, (lo, hi) in enumerate(sides)
        ]
    )
    matrix = np.eye(rhs.size) + (B.T * (weights * gain / 2)) @ B
    expected = np.linalg.solve(matrix, rhs.ravel())
    analytic = _analytic_pressure(
        rhs, speed * dt * np.array(shape) / dims, sides, gains
    )
    np.testing.assert_allclose(analytic, expected, atol=5e-13, rtol=0)
    result = np.empty(rhs.size)
    receiver = np.zeros(shape)
    for i in range(rhs.size):
        receiver.flat[i] = 1
        result[i] = simulate_fdtd_reference(
            config,
            boundary_admittance=walls,
            source_signal=np.ones(1),
            source_spatial_weights_zyx=rhs,
            receiver_spatial_weights_zyx=receiver,
            remove_output_dc=False,
        ).rir[0]
        receiver.flat[i] = 0
    np.testing.assert_allclose(result, expected, atol=5e-13, rtol=0)
    np.testing.assert_allclose(result, analytic, atol=5e-13, rtol=0)
    np.testing.assert_allclose(matrix @ result, rhs.ravel(), atol=5e-13, rtol=0)


@pytest.mark.parametrize("lo,hi", [(0.6, 0.0), (0.0, 0.6)])
def test_relaxation_history_from_rest(lo, hi):
    model = FirstOrderRelaxationAdmittance(
        normalized_admittance_infinite=hi,
        normalized_admittance_relaxation=lo - hi,
        relaxation_frequency_hz=120.0,
    )
    rate = 48000.0
    a = np.pi * 120 / rate
    b0, b1, a1 = model.digital_lowpass_coefficients(rate)
    gain = lo * b0 + hi * (1 - b0)
    x = prev = low = 0.0
    for u in np.r_[np.random.default_rng(24).normal(size=512), np.zeros(512)]:
        memory = b1 * prev - a1 * low
        assert memory == pytest.approx(x / (1 + a), abs=2e-13, rel=0)
        y = (x + a * u) / (1 + a)
        out = gain * u + (lo - hi) * memory
        assert out == pytest.approx(lo * y + hi * (u - y), abs=2e-13, rel=0)
        x = 2 * y - x
        prev, low = u, b0 * u + memory
