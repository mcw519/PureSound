import json
from dataclasses import replace

import numpy as np
import pytest

from puresound.audio.rir.physics.propagation import atmospheric_absorption_db_per_m
from puresound.audio.rir.scene.dynamic import DynamicSource, MotionKeyframe
from puresound.audio.rir.scene.schema import EnvironmentConfig
from puresound.audio.rir.validation import (
    DirectSoundCase,
    Multitone,
    score_moving_source,
    static_gain_error_db,
)

SAMPLE_RATE = 16000
TONES = Multitone((1000.0, 3000.0), 0.5)
WIDE_TONES = Multitone((1000.0, 4000.0, 5500.0, 7000.0), 0.2)
ENVIRONMENT = EnvironmentConfig(sound_speed_m_s=340.0)
WINDOW_S = (0.25, 1.75)


def case(track, air_absorption=False, tones=TONES):
    source = DynamicSource(
        "s", "a", tuple(MotionKeyframe(t, (d, 0.0, 0.0)) for t, d in track)
    )
    return DirectSoundCase(tones, source, (0.0, 0.0, 0.0), ENVIRONMENT, air_absorption)


def delayed(approach, lag):
    n = np.arange(SAMPLE_RATE * 2)
    return approach.reference((n - lag) / SAMPLE_RATE)[0].sum(axis=0)


def test_emission_time_of_a_constant_speed_approach_is_closed_form():
    # r(tau) = 3 - tau and t = tau + r / c give tau = (t - 3 / c) / (1 - 1 / c).
    approach = case(((0.0, 3.0), (2.0, 1.0)))
    t = np.linspace(0.1, 1.5, 50)
    c = ENVIRONMENT.sound_speed_m_s
    assert approach.emission_times(t) == pytest.approx((t - 3 / c) / (1 - 1 / c), abs=1e-12)


@pytest.mark.parametrize("velocity", [-2.0, 2.0])
def test_emission_bound_at_speed_limits(velocity):
    track = ((0.0, 5.0), (2.0, 5.0 + 2 * velocity))
    moving = replace(case(track), environment=EnvironmentConfig(sound_speed_m_s=250.0))
    reception = np.linspace(0.1, 1.9, 100)
    root = (250 * reception - 5) / (250 + velocity)
    emission = moving.emission_times(reception)
    bound = (abs(velocity) / 250) ** 8 * np.abs(reception - root)
    # At this scale the exact iteration error is smaller than float64 roundoff.
    assert np.all(np.abs(emission - root) <= bound + 4 * np.spacing(reception))
    assert np.all(emission <= reception)
    assert np.all(np.diff(emission) > 0)


def test_moving_score_recovers_lag_snr_and_modulation():
    approach = case(((0.0, 3.0), (2.0, 1.0)))
    n = np.arange(SAMPLE_RATE * 2)
    clean = delayed(approach, 2.5)
    window = slice(SAMPLE_RATE // 4, 7 * SAMPLE_RATE // 4)
    noise = np.random.default_rng(0).standard_normal(n.size)
    noise *= np.sqrt(np.sum(clean[window] ** 2) / np.sum(noise[window] ** 2) / 1000)

    score = score_moving_source(
        clean + noise, approach, sample_rate=SAMPLE_RATE, window_s=WINDOW_S, max_lag_samples=4
    )
    assert score.lag_samples == pytest.approx(2.5, abs=0.01)
    assert score.snr_db == pytest.approx(30.0, abs=0.1)

    modulated = clean * (1 + 0.1 * np.sin(2 * np.pi * 40 * n / SAMPLE_RATE))
    score = score_moving_source(
        modulated, approach, sample_rate=SAMPLE_RATE, window_s=WINDOW_S, max_lag_samples=4
    )
    for tone in score.tones:
        assert tone.modulation_hz == pytest.approx(40.0, abs=0.5)
        assert tone.envelope_ripple_db == pytest.approx(20 * np.log10(1.1 / 0.9), abs=0.05)


@pytest.mark.parametrize(
    "tones, lag, max_lag",
    [
        (WIDE_TONES, 7.5, 8),
        (WIDE_TONES, -7.5, 8),
        (WIDE_TONES, -3.5, 8),
        (WIDE_TONES, 4.5, 8),
        (WIDE_TONES, 3.3, 8),
        (WIDE_TONES, 8.0, 8),
        # Two incommensurate tones whose correlation has a stronger false peak
        # at the search bound than at the true fractional lag.
        (Multitone((4000.0, 6001.0), 0.2), 0.12, 8),
    ],
)
def test_lag_search_finds_the_true_lag_within_its_bounds(tones, lag, max_lag):
    approach = case(((0.0, 3.0), (2.0, 1.0)), tones=tones)
    score = score_moving_source(
        delayed(approach, lag), approach, sample_rate=SAMPLE_RATE, window_s=WINDOW_S, max_lag_samples=max_lag
    )
    assert score.lag_samples == pytest.approx(lag, abs=1e-3)
    assert score.snr_db > 70


@pytest.mark.parametrize("true_lag, max_lag", [(12.0, 4), (0.3, 0)])
def test_lag_search_stays_inside_its_bounds(true_lag, max_lag):
    approach = case(((0.0, 3.0), (2.0, 1.0)), tones=WIDE_TONES)
    score = score_moving_source(
        delayed(approach, true_lag),
        approach,
        sample_rate=SAMPLE_RATE,
        window_s=WINDOW_S,
        max_lag_samples=max_lag,
    )
    assert abs(score.lag_samples) <= max_lag


@pytest.mark.parametrize(
    "tones",
    [WIDE_TONES, Multitone((1000.0, 1501.0), 0.2)],
    ids=["wide", "just-over-band-spacing"],
)
def test_a_faithful_render_has_no_envelope_ripple(tones):
    approach = case(((0.0, 3.0), (2.0, 1.0)), tones=tones)
    score = score_moving_source(
        delayed(approach, 0.0), approach, sample_rate=SAMPLE_RATE, window_s=WINDOW_S, max_lag_samples=2
    )
    assert all(tone.envelope_ripple_db < 0.005 for tone in score.tones)
    assert all(tone.snr_db > 80 for tone in score.tones)


def test_a_silent_render_scores_without_a_ripple():
    approach = case(((0.0, 3.0), (2.0, 1.0)))
    score = score_moving_source(
        np.zeros(SAMPLE_RATE * 2), approach, sample_rate=SAMPLE_RATE, window_s=WINDOW_S, max_lag_samples=2
    )
    assert score.snr_db == pytest.approx(0.0)
    assert all(tone.envelope_ripple_db is tone.modulation_hz is None for tone in score.tones)


@pytest.mark.parametrize("window_s", [(-0.1, 1.0), (0.5, 0.5), (0.5, 0.50003), (0.5, 2.1)])
def test_scoring_rejects_windows_outside_the_signal(window_s):
    approach = case(((0.0, 3.0), (2.0, 1.0)))
    signal = delayed(approach, 0.0)
    with pytest.raises(ValueError, match="window"):
        score_moving_source(signal, approach, sample_rate=SAMPLE_RATE, window_s=window_s, max_lag_samples=2)
    with pytest.raises(ValueError, match="window"):
        static_gain_error_db(signal, approach, sample_rate=SAMPLE_RATE, window_s=window_s)


def test_static_gain_error_measures_level_against_spreading_and_air():
    static = case(((0.0, 4.0),), air_absorption=True)
    t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    alpha = atmospheric_absorption_db_per_m(
        TONES.frequencies_hz,
        temperature_c=ENVIRONMENT.temperature_c,
        relative_humidity_percent=ENVIRONMENT.relative_humidity_percent,
        pressure_pa=ENVIRONMENT.pressure_pa,
    )
    level = 10 ** (0.5 / 20) * TONES.amplitude / 4 * 10 ** (-alpha * 4 / 20)
    rendered = sum(
        a * np.sin(2 * np.pi * f * (t - 4 / 340)) for f, a in zip(TONES.frequencies_hz, level)
    )
    error = static_gain_error_db(rendered, static, sample_rate=SAMPLE_RATE, window_s=(0.25, 0.75))
    assert error == pytest.approx([0.5, 0.5], abs=1e-6)


def test_compare_script_writes_strict_json_for_a_silent_renderer(tmp_path, monkeypatch, capsys):
    from egs.rir_generation import compare_analytic_acoustics as comparison

    def render_silence(source, tones, seconds, algorithm, air_absorption=True):
        return np.zeros(round(seconds * SAMPLE_RATE))

    def reject_nonfinite(token):
        pytest.fail(f"JSON report contains an invalid number: {token}")

    output = tmp_path / "report.json"
    monkeypatch.setattr(comparison, "render", render_silence)
    monkeypatch.setattr("sys.argv", ["compare_analytic_acoustics.py", "--output", str(output)])
    comparison.main()

    assert capsys.readouterr().out.count("N/A") == len(comparison.ALGORITHMS)
    report = json.loads(output.read_text(encoding="utf-8"), parse_constant=reject_nonfinite)
    assert report["legacy_vs_v2_without_air_max_abs"] == 0.0
    for algorithm in comparison.ALGORITHMS:
        moving = report["moving"][algorithm]
        assert moving["snr_db"] == 0.0
        assert all(tone["envelope_ripple_db"] is None for tone in moving["tones"])
        assert report["static_error_db"][algorithm] == {
            str(distance): [None] * len(comparison.STATIC_TONES.frequencies_hz)
            for distance in comparison.STATIC_DISTANCES_M
        }
