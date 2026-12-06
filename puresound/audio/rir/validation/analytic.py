"""Closed-form direct sound of a multitone source at a fixed microphone.

Each tone reaches the microphone with the phase it had at its emission time
and the level left after ``1/r`` spreading and, optionally, ISO 9613-1 air
absorption over the travelled distance.  A renderer's direct path scored
against this reference exposes fractional-delay, Doppler, and air-absorption
errors without measured data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import butter, detrend, hilbert, sosfiltfilt

from puresound.audio.rir.physics.propagation import atmospheric_absorption_db_per_m
from puresound.audio.rir.scene.dynamic import DynamicSource
from puresound.audio.rir.scene.schema import EnvironmentConfig

#: Half-width of the band that isolates one tone; tones must lie further apart
#: than twice this.
TONE_BAND_HZ = 250.0
#: Each fixed-point step shrinks the emission-time error by the Mach number,
#: so a handful reaches machine precision at any walking or driving speed.
_EMISSION_ITERATIONS = 8


@dataclass(frozen=True)
class Multitone:
    """``amplitude * sin(2 pi f t)`` summed over ``frequencies_hz``."""

    frequencies_hz: tuple[float, ...]
    amplitude: float

    def __call__(self, time_s: np.ndarray) -> np.ndarray:
        return self.amplitude * np.sin(
            2 * np.pi * np.multiply.outer(self.frequencies_hz, time_s)
        ).sum(axis=0)


@dataclass(frozen=True)
class DirectSoundCase:
    """A multitone emitted along ``source``'s keyframes, heard at one point."""

    multitone: Multitone
    source: DynamicSource
    microphone_m: tuple[float, float, float]
    environment: EnvironmentConfig
    air_absorption: bool

    def _distance(self, time_s: np.ndarray) -> np.ndarray:
        position = self.source.pose_at(time_s)[..., :3]
        return np.linalg.norm(position - np.asarray(self.microphone_m), axis=-1)

    def emission_times(self, reception_s: np.ndarray) -> np.ndarray:
        """Solve ``|s(tau) - m| = c (t - tau)`` for every reception time ``t``."""
        reception = np.asarray(reception_s, dtype=np.float64)
        emission = reception
        for _ in range(_EMISSION_ITERATIONS):
            emission = reception - self._distance(emission) / self.environment.sound_speed_m_s
        return emission

    def reference(self, reception_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-tone pressure and its envelope, each ``(tones, samples)``."""
        emission = self.emission_times(reception_s)
        distance = self._distance(emission)
        frequencies = np.asarray(self.multitone.frequencies_hz)[:, None]
        alpha = (
            atmospheric_absorption_db_per_m(
                frequencies,
                temperature_c=self.environment.temperature_c,
                relative_humidity_percent=self.environment.relative_humidity_percent,
                pressure_pa=self.environment.pressure_pa,
            )
            if self.air_absorption
            else np.zeros_like(frequencies)
        )
        envelope = self.multitone.amplitude / distance * 10 ** (-alpha * distance / 20)
        return envelope * np.sin(2 * np.pi * frequencies * emission), envelope


@dataclass(frozen=True)
class ToneScore:
    frequency_hz: float
    snr_db: float
    #: Peak-to-peak of the detrended rendered/reference envelope ratio.
    envelope_ripple_db: float
    #: Strongest frequency in that ratio.
    modulation_hz: float


@dataclass(frozen=True)
class MovingSourceScore:
    #: Rendered latency: ``signal[n]`` best matches the reference at ``n - lag``.
    lag_samples: float
    snr_db: float
    tones: tuple[ToneScore, ...]


def _snr_db(estimate: np.ndarray, reference: np.ndarray) -> float:
    return float(10 * np.log10(np.sum(reference**2) / np.sum((estimate - reference) ** 2)))


def _window(window_s: tuple[float, float], sample_rate: int) -> np.ndarray:
    return np.arange(round(window_s[0] * sample_rate), round(window_s[1] * sample_rate))


def score_moving_source(
    signal: np.ndarray,
    case: DirectSoundCase,
    *,
    sample_rate: int,
    window_s: tuple[float, float],
    max_lag_samples: int,
) -> MovingSourceScore:
    """Score a rendered direct path against ``case`` over ``window_s``.

    The lag is the integer within ``max_lag_samples`` with the smallest
    residual, refined to a fraction; levels are compared as rendered.
    """
    y = np.asarray(signal, dtype=np.float64)
    index = _window(window_s, sample_rate)

    def reference(lag: float) -> tuple[np.ndarray, np.ndarray]:
        return case.reference((index - lag) / sample_rate)

    def residual(lag: float) -> float:
        return float(np.sum((y[index] - reference(lag)[0].sum(axis=0)) ** 2))

    coarse = min(range(-max_lag_samples, max_lag_samples + 1), key=residual)
    lag = float(
        minimize_scalar(
            residual, bounds=(coarse - 1, coarse + 1), method="bounded", options={"xatol": 1e-4}
        ).x
    )
    tones, envelopes = reference(lag)
    frequencies = np.fft.rfftfreq(index.size, 1 / sample_rate)
    scores = []
    for frequency, tone, envelope in zip(case.multitone.frequencies_hz, tones, envelopes):
        band = (frequency - TONE_BAND_HZ, frequency + TONE_BAND_HZ)
        isolated = sosfiltfilt(butter(4, band, btype="band", fs=sample_rate, output="sos"), y)
        ratio_db = detrend(20 * np.log10(np.abs(hilbert(isolated))[index] / envelope))
        spectrum = np.abs(np.fft.rfft(ratio_db))
        scores.append(
            ToneScore(
                frequency_hz=frequency,
                snr_db=_snr_db(isolated[index], tone),
                envelope_ripple_db=float(np.ptp(ratio_db)),
                modulation_hz=float(frequencies[1 + np.argmax(spectrum[1:])]),
            )
        )
    return MovingSourceScore(lag, _snr_db(y[index], tones.sum(axis=0)), tuple(scores))


def static_gain_error_db(
    signal: np.ndarray,
    case: DirectSoundCase,
    *,
    sample_rate: int,
    window_s: tuple[float, float],
) -> np.ndarray:
    """Per-tone rendered level minus the reference level, in dB.

    Meant for a static source; ``window_s`` should hold whole periods of
    every tone so the single-bin amplitudes do not leak.
    """
    index = _window(window_s, sample_rate)
    frequencies = np.asarray(case.multitone.frequencies_hz)[:, None]
    basis = np.exp(-2j * np.pi * frequencies * index / sample_rate)
    measured = 2 * np.abs(basis @ np.asarray(signal, dtype=np.float64)[index]) / index.size
    _, envelope = case.reference(index / sample_rate)
    return 20 * np.log10(measured / envelope.mean(axis=1))
