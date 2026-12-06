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
from scipy.signal import butter, correlate, detrend, hilbert, sosfiltfilt

from puresound.audio.rir.physics.propagation import atmospheric_absorption_db_per_m
from puresound.audio.rir.scene.dynamic import DynamicSource
from puresound.audio.rir.scene.schema import EnvironmentConfig

#: Half-width of the band that isolates one tone; tones must lie further apart
#: than twice this.
TONE_BAND_HZ = 250.0
#: Each fixed-point step shrinks the emission-time error by the Mach number,
#: so a handful reaches machine precision at any walking or driving speed.
_EMISSION_ITERATIONS = 8
#: The lag search steps by ``1 / _LAG_OVERSAMPLING`` samples. A whole-sample
#: search can rank a spurious lag, at which a few tones happen to line up,
#: above a true lag that falls between samples.
_LAG_OVERSAMPLING = 4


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
        """Per-tone pressure and its envelope at ``reception_s``, each ``(tones, samples)``."""
        return self.reference_at(self.emission_times(reception_s))

    def reference_at(self, emission_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-tone pressure and its envelope of the sound emitted at ``emission_s``."""
        distance = self._distance(emission_s)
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
        return envelope * np.sin(2 * np.pi * frequencies * emission_s), envelope


@dataclass(frozen=True)
class ToneScore:
    frequency_hz: float
    snr_db: float
    #: Peak-to-peak of the detrended rendered/reference envelope ratio; ``None``
    #: when the rendered tone is silent and the ratio is undefined.
    envelope_ripple_db: float | None
    #: Strongest frequency in that ratio; ``None`` under the same condition.
    modulation_hz: float | None


@dataclass(frozen=True)
class MovingSourceScore:
    #: Rendered latency: ``signal[n]`` best matches the reference at ``n - lag``.
    lag_samples: float
    snr_db: float
    tones: tuple[ToneScore, ...]


def _snr_db(estimate: np.ndarray, reference: np.ndarray) -> float:
    with np.errstate(divide="ignore"):
        return float(10 * np.log10(np.sum(reference**2) / np.sum((estimate - reference) ** 2)))


def _window(window_s: tuple[float, float], sample_rate: int, length: int) -> np.ndarray:
    start, stop = (round(edge * sample_rate) for edge in window_s)
    if not 0 <= start <= stop - 2 <= length - 2:
        raise ValueError(
            f"window {window_s} s must span at least two samples inside the "
            f"{length / sample_rate:.3f} s signal"
        )
    return np.arange(start, stop)


def _isolate_tone(signal: np.ndarray, frequency_hz: float, sample_rate: int) -> np.ndarray:
    band = (frequency_hz - TONE_BAND_HZ, frequency_hz + TONE_BAND_HZ)
    return sosfiltfilt(butter(4, band, btype="band", fs=sample_rate, output="sos"), signal)



def _refine_lag(residual, coarse: float, max_lag_samples: int) -> float:
    return float(
        minimize_scalar(
            residual,
            bounds=(max(coarse - 0.5, -max_lag_samples), min(coarse + 0.5, max_lag_samples)),
            method="bounded",
            options={"xatol": 1e-4},
        ).x
    )


def score_moving_source(
    signal: np.ndarray,
    case: DirectSoundCase,
    *,
    sample_rate: int,
    window_s: tuple[float, float],
    max_lag_samples: int,
) -> MovingSourceScore:
    """Score a rendered direct path against ``case`` over ``window_s``.

    The lag is chosen by refining each cross-correlation peak and both search
    bounds, within half a sample and never beyond ``max_lag_samples``, and
    keeping the candidate with the smallest residual; levels are compared as
    rendered. Each tone's SNR compares the full rendered and reference
    mixtures after the same band-pass filter. The Hilbert envelopes of
    those filtered signals are used to measure ripple.
    """
    y = np.asarray(signal, dtype=np.float64)
    index = _window(window_s, sample_rate, y.size)
    pad = max_lag_samples + 1
    grid = np.arange(-pad, y.size + pad)
    emission = case.emission_times(grid / sample_rate)

    def reference(samples: np.ndarray) -> np.ndarray:
        return case.reference_at(np.interp(samples, grid, emission))[0]

    def residual(lag: float) -> float:
        return float(np.sum((y[index] - reference(index - lag).sum(axis=0)) ** 2))

    fine = np.arange(
        _LAG_OVERSAMPLING * (index[0] - max_lag_samples),
        _LAG_OVERSAMPLING * (index[-1] + 1 + max_lag_samples),
    )
    spread = np.zeros(_LAG_OVERSAMPLING * index.size)
    spread[::_LAG_OVERSAMPLING] = y[index]
    correlation = correlate(
        reference(fine / _LAG_OVERSAMPLING).sum(axis=0), spread, mode="valid", method="fft"
    )
    lags = max_lag_samples - np.arange(correlation.size) / _LAG_OVERSAMPLING
    peaks = np.flatnonzero(
        np.r_[True, correlation[1:] >= correlation[:-1]]
        & np.r_[correlation[:-1] >= correlation[1:], True]
    )
    candidates = {float(lags[0]), float(lags[-1]), *(float(lags[i]) for i in peaks)}
    lag = min(
        (_refine_lag(residual, coarse, max_lag_samples) for coarse in candidates),
        key=residual,
    )
    reference_mix = reference(np.arange(y.size) - lag).sum(axis=0)
    frequencies = np.fft.rfftfreq(index.size, 1 / sample_rate)
    scores = []
    for frequency in case.multitone.frequencies_hz:
        isolated = _isolate_tone(y, frequency, sample_rate)
        rendered_envelope = np.abs(hilbert(isolated))[index]
        reference_isolated = _isolate_tone(reference_mix, frequency, sample_rate)
        reference_envelope = np.abs(hilbert(reference_isolated))[index]
        ripple_db = modulation_hz = None
        if np.all(rendered_envelope > 0):
            ratio_db = detrend(20 * np.log10(rendered_envelope / reference_envelope))
            ripple_db = float(np.ptp(ratio_db))
            modulation_hz = float(frequencies[1 + np.argmax(np.abs(np.fft.rfft(ratio_db))[1:])])
        scores.append(
            ToneScore(
                frequency_hz=frequency,
                snr_db=_snr_db(isolated[index], reference_isolated[index]),
                envelope_ripple_db=ripple_db,
                modulation_hz=modulation_hz,
            )
        )
    return MovingSourceScore(lag, _snr_db(y[index], reference_mix[index]), tuple(scores))


def static_gain_error_db(
    signal: np.ndarray,
    case: DirectSoundCase,
    *,
    sample_rate: int,
    window_s: tuple[float, float],
) -> np.ndarray:
    """Per-tone rendered level minus the reference level, in dB.

    Meant for a static source; ``window_s`` should hold whole periods of
    every tone so the single-bin amplitudes do not leak. A zero measured
    level against a positive reference yields negative infinity.
    """
    index = _window(window_s, sample_rate, np.size(signal))
    frequencies = np.asarray(case.multitone.frequencies_hz)[:, None]
    basis = np.exp(-2j * np.pi * frequencies * index / sample_rate)
    measured = 2 * np.abs(basis @ np.asarray(signal, dtype=np.float64)[index]) / index.size
    _, envelope = case.reference(index / sample_rate)
    with np.errstate(divide="ignore"):
        return 20 * np.log10(measured / envelope.mean(axis=1))
