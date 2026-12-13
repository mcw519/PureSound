"""Reference-dependent quality scores for two aligned waveforms."""

from __future__ import annotations

from threading import Lock
from typing import Any
import warnings

import numpy as np


# Warning filters are process-wide on Python 3.12. Keep concurrent web jobs
# from restoring each other's filters in the middle of a STOI calculation.
_STOI_LOCK = Lock()
_SHORT_STOI = "Not enough STFT frames"


def _finite(value: float | None) -> float | None:
    if value is None or not np.isfinite(value):
        return None
    return float(value)


def _aligned(reference: Any, candidate: Any) -> tuple[np.ndarray, np.ndarray]:
    target = np.asarray(reference, dtype=np.float64).reshape(-1)
    estimate = np.asarray(candidate, dtype=np.float64).reshape(-1)
    length = min(target.size, estimate.size)
    return target[:length], estimate[:length]


def si_sdr(reference: Any, candidate: Any) -> float | None:
    """SI-SDR in dB, bounded to ±120 dB for finite reports.

    With no AC energy in either signal the ratio is undefined. Normalize
    each signal separately so the numerical floor is independent of gain.
    """
    target, estimate = _aligned(reference, candidate)
    if target.size < 2:
        return None

    def unit_ac(signal):
        peak = np.max(np.abs(signal))
        if not np.isfinite(peak) or peak == 0:
            return None
        signal = signal / peak
        signal = signal - signal[0]
        signal -= signal.mean()
        norm = np.linalg.norm(signal)
        return signal / norm if norm > 0 else None

    target, estimate = unit_ac(target), unit_ac(estimate)
    if target is None or estimate is None:
        return None
    projection = float(estimate @ target)
    residual = estimate - projection * target
    return float(10.0 * np.log10(max(projection**2, 1e-12) / max(float(residual @ residual), 1e-12)))


def stoi_score(target, estimate, sample_rate, *, unavailable=None) -> float | None:
    """Distinguish pystoi's insufficient-frame warning from a real low score."""
    try:
        from pystoi.stoi import stoi

        with _STOI_LOCK, warnings.catch_warnings():
            warnings.filterwarnings("error", message=_SHORT_STOI, category=RuntimeWarning)
            return _finite(float(stoi(target, estimate, sample_rate)))
    except RuntimeWarning as exc:
        if unavailable is not None and str(exc).startswith(_SHORT_STOI):
            unavailable["stoi"] = "insufficient_frames"
    except Exception:
        # The optional scorer may be absent or unable to process this pair.
        pass
    return None


def reference_metrics(
    reference: Any,
    candidate: Any,
    sample_rate: int,
    *,
    unavailable: dict[str, str] | None = None,
) -> dict[str, float | None]:
    """Compare two aligned waveforms using reference-dependent quality scores."""

    target, estimate = _aligned(reference, candidate)
    if target.size < 2:
        return {"si_sdr_db": None, "snr_db": None, "correlation": None, "stoi": None, "pesq_wb": None}
    si_sdr_db = si_sdr(target, estimate)
    target = target - np.mean(target)
    estimate = estimate - np.mean(estimate)
    target_energy = float(np.dot(target, target))
    error = estimate - target
    snr = 10.0 * np.log10(max(target_energy, 1e-12) / max(float(np.dot(error, error)), 1e-12))
    correlation = float(np.dot(target, estimate) / np.sqrt(max(target_energy * float(np.dot(estimate, estimate)), 1e-12)))
    result: dict[str, float | None] = {
        "si_sdr_db": si_sdr_db,
        "snr_db": _finite(float(snr)),
        "correlation": _finite(correlation),
        "stoi": None,
        "pesq_wb": None,
    }
    clean, guess = target.astype(np.float32), estimate.astype(np.float32)
    result["stoi"] = stoi_score(clean, guess, sample_rate, unavailable=unavailable)
    if sample_rate == 16_000:
        try:
            from pesq import pesq

            result["pesq_wb"] = _finite(float(pesq(16_000, clean, guess, "wb")))
        except Exception:
            pass
    return result


__all__ = ["reference_metrics", "si_sdr", "stoi_score"]
