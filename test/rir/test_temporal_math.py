"""Finite-record oracles for the temporal RIR metrics."""

import numpy as np
import pytest

from puresound.audio.rir.metrics import (
    clarity_db,
    compute_drr_db,
    estimate_decay_time,
    schroeder_decay_db,
)
from puresound.audio.rir.metrics.temporal import _fit_decay_curve


@pytest.mark.parametrize("metric", [clarity_db, compute_drr_db])
def test_energy_window_and_extreme_tail(metric):
    assert metric([1.0, 1e-155], 1000, 1) == pytest.approx(3100.0, abs=1e-9)
    for scale in [1.0, -3.0, 1e-4]:
        # Ignore pre-arrival energy and include the boundary sample in the tail.
        x = scale * np.array([100.0, 3.0, 4.0, 1.0, -2.0])
        assert metric(x, 1000, 2, direct_index=1) == pytest.approx(10 * np.log10(5))
    assert metric([0.0, 1.0], 1000, 1, direct_index=0) == pytest.approx(-120.0)
    for x in ([], [0.0], [1.0], [0.0, 0.0]):
        assert metric(x, 1000, 1) == np.inf


@pytest.mark.parametrize("interval", [(0, -10), (-5, -25), (-5, -35)])
def test_exact_geometric_tail(interval):
    fs = 8000
    rt = 0.4
    time = np.arange(3201) / fs
    remaining = 10 ** (-6 * time / rt)
    # Leave the whole remaining energy in the final bin.
    rir = np.sqrt(-np.diff(remaining, append=0.0))
    curve = schroeder_decay_db(rir)
    np.testing.assert_allclose(curve, -60 * time / rt, atol=1e-12)
    fit = estimate_decay_time(
        rir, fs, *interval, noise_compensation=False, rir_algorithm="v2"
    )
    assert fit.rt60_s == pytest.approx(rt, abs=1e-13)
    assert fit.intercept_db == pytest.approx(0.0, abs=1e-12)
    assert fit.r_squared == pytest.approx(1.0)


def test_plateau_silence_and_short_record():
    curve = schroeder_decay_db([0.0, 3.0, 0.0, 4.0, 0.0], direct_index=1, floor_db=-80)
    np.testing.assert_allclose(
        curve, [0.0, 10 * np.log10(0.64), 10 * np.log10(0.64), -80]
    )
    assert np.isnan(schroeder_decay_db(np.zeros(10))).all()
    for x in ([], [0.0], [1.0], np.zeros(128)):
        assert estimate_decay_time(x, 1000, -5, -25) is None
    for bad in [np.nan, np.inf]:
        with pytest.raises(ValueError):
            schroeder_decay_db([1.0, bad])
    for values in (np.full(40, -10.0), np.linspace(-25, -5, 40)):
        assert _fit_decay_curve(values, 1000, -5, -25) is None


def test_noise_subtraction_removes_local_rises(monkeypatch):
    from types import SimpleNamespace

    from puresound.audio.rir.metrics import temporal

    noise = SimpleNamespace(
        correction_applied=True, truncation_sample=5, noise_power=1.0
    )
    monkeypatch.setattr(
        temporal, "estimate_noise_floor_lundeby", lambda *a, **kw: noise
    )
    curve, _ = temporal.noise_compensated_schroeder_decay_db(
        [9.0, 3.0, 0.0, 2.0, 0.0], 1000, direct_index=1, floor_db=-60
    )
    # Raw suffixes [13,4,4,0] become [9,1,2,-1] before clipping and prefix min.
    np.testing.assert_allclose(curve, [0.0, -10 * np.log10(9), -10 * np.log10(9), -60])
