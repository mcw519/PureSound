"""Exchange raw pressure ports without averaging or DC subtraction."""

from dataclasses import replace

import numpy as np
import pytest

from puresound.audio.rir.physics.impedance.admittance import (
    FirstOrderRelaxationAdmittance,
    PassiveResonantAdmittance,
)
from puresound.audio.rir.physics.wave.fdtd import (
    BOUNDARIES,
    FDTDReferenceConfig,
    simulate_fdtd_reference,
    simulate_reciprocal_fdtd_reference,
)


def room():
    return FDTDReferenceConfig(
        room_dim_m=(0.81, 0.72, 0.58),
        grid_spacing_m=0.1,
        duration_s=0.009,
        source_position_m=(0.04, 0.04, 0.04),
        receiver_position_m=(0.75, 0.46, 0.31),
        cfl=0.25,
        spatial_derivative_order=4,
        near_wall_closure="fourth_order_mirrored",
        boundary_pressure_scheme="face_quadratic_time_centered",
        source_center_hz=600,
        source_delay_s=0.002,
    )


def swapped(cfg):
    return replace(
        cfg,
        source_position_m=cfg.receiver_position_m,
        receiver_position_m=cfg.source_position_m,
    )


def mismatch(x, y):
    return np.linalg.norm(x - y) / max(np.linalg.norm(x), np.linalg.norm(y))


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("wall", ["rigid", "relaxation", "resonant"])
def test_raw_mirrored_exchange(wall, weighted):
    cfg = room()
    kwargs = dict(remove_output_dc=False)
    if wall == "resonant":
        kwargs["boundary_admittance"] = {
            side: PassiveResonantAdmittance(
                normalized_admittance_static=0.03 * (i + 1),
                resonance_frequencies_hz=(320.0, 1600.0),
                quality_factors=(2.0, 32.0),
                peak_normalized_admittances=(0.6, 7.5),
            )
            for i, side in enumerate(BOUNDARIES)
        }
    elif wall == "relaxation":
        kwargs["boundary_admittance"] = FirstOrderRelaxationAdmittance(
            normalized_admittance_infinite=0.12,
            normalized_admittance_relaxation=0.4,
            relaxation_frequency_hz=180.0,
        )
    else:
        kwargs["boundary_absorption"] = 0.0
    s = r = None
    if weighted:
        s, r = np.zeros((2, 6, 7, 8))
        s[0, 0, :2] = [1.0, -0.4]
        r[-1, -2:, -1] = [0.33, 0.67]
    else:
        dt = 0.25 / (
            343 * (7 / 6) * np.linalg.norm(np.array([8, 7, 6]) / cfg.room_dim_m)
        )
        signal = np.zeros(int(np.ceil(cfg.duration_s / dt)))
        signal[0] = 1.0
        kwargs["source_signal"] = signal

    def run(c, a, b):
        result = simulate_fdtd_reference(
            c, source_spatial_weights_zyx=a, receiver_spatial_weights_zyx=b, **kwargs
        )
        assert not result.reciprocity_averaged
        assert np.linalg.norm(result.rir) > 1e-8
        return result.rir

    x, y = run(cfg, s, r), run(swapped(cfg), r, s)
    assert mismatch(x, y) < 1e-10


def test_one_sided_average_retains_raw_discrepancy():
    cfg = replace(
        room(),
        near_wall_closure="third_order_one_sided",
        boundary_pressure_scheme="face_quadratic_time_quadratic",
    )
    kw = dict(boundary_absorption=0.35, remove_output_dc=False)
    x = simulate_fdtd_reference(cfg, **kw).rir
    y = simulate_fdtd_reference(swapped(cfg), **kw).rir
    avg = simulate_reciprocal_fdtd_reference(cfg, **kw)
    mirrored = room()
    a = simulate_fdtd_reference(mirrored, **kw).rir
    b = simulate_fdtd_reference(swapped(mirrored), **kw).rir
    assert mismatch(a, b) < 1e-10
    assert mismatch(x, y) > 1e-6
    assert avg.raw_reciprocity_nrmse == pytest.approx(mismatch(x, y))
    np.testing.assert_array_equal(avg.rir, (x + y) / 2)
