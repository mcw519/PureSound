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
ENVIRONMENT = EnvironmentConfig(sound_speed_m_s=340.0)


def case(track, air_absorption=False):
    source = DynamicSource(
        "s", "a", tuple(MotionKeyframe(t, (d, 0.0, 0.0)) for t, d in track)
    )
    return DirectSoundCase(TONES, source, (0.0, 0.0, 0.0), ENVIRONMENT, air_absorption)


def test_emission_time_of_a_constant_speed_approach_is_closed_form():
    # r(tau) = 3 - tau and t = tau + r / c give tau = (t - 3 / c) / (1 - 1 / c).
    approach = case(((0.0, 3.0), (2.0, 1.0)))
    t = np.linspace(0.1, 1.5, 50)
    c = ENVIRONMENT.sound_speed_m_s
    assert approach.emission_times(t) == pytest.approx((t - 3 / c) / (1 - 1 / c), abs=1e-12)


def test_moving_score_recovers_lag_snr_and_modulation():
    approach = case(((0.0, 3.0), (2.0, 1.0)))
    n = np.arange(SAMPLE_RATE * 2)
    clean = approach.reference((n - 2.5) / SAMPLE_RATE)[0].sum(axis=0)
    window = slice(SAMPLE_RATE // 4, 7 * SAMPLE_RATE // 4)
    noise = np.random.default_rng(0).standard_normal(n.size)
    noise *= np.sqrt(np.sum(clean[window] ** 2) / np.sum(noise[window] ** 2) / 1000)

    score = score_moving_source(
        clean + noise, approach, sample_rate=SAMPLE_RATE, window_s=(0.25, 1.75), max_lag_samples=4
    )
    assert score.lag_samples == pytest.approx(2.5, abs=0.01)
    assert score.snr_db == pytest.approx(30.0, abs=0.1)

    modulated = clean * (1 + 0.1 * np.sin(2 * np.pi * 40 * n / SAMPLE_RATE))
    score = score_moving_source(
        modulated, approach, sample_rate=SAMPLE_RATE, window_s=(0.25, 1.75), max_lag_samples=4
    )
    for tone in score.tones:
        assert tone.modulation_hz == pytest.approx(40.0, abs=0.5)
        assert tone.envelope_ripple_db == pytest.approx(20 * np.log10(1.1 / 0.9), abs=0.05)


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
