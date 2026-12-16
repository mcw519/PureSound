"""Low/high band crossover, direct alignment, and causal clipping.

The causal Linkwitz-Riley crossover, the low-to-high band energy matching,
the Pyroomacoustics fixed-delay removal, and the ``floor(distance / c * fs)``
causality clip.
The clip preserves the arrival sample itself and zeroes everything strictly
before it; ``puresound.audio.rir.contracts.RIRArray.violates_causality``
checks the same boundary from the consumer side.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt

from puresound.audio.rir.contracts import HybridRIRConfig
from puresound.audio.rir.render.arrays import coerce_rir_array
from puresound.audio.rir.scene.sampling import HybridRIRScene
from puresound.audio.rir.scene.schema import RoomSceneV2


def effective_crossover_match_band(
    config: HybridRIRConfig,
) -> tuple[float, float]:
    """Return a valid energy-audit band centered on the actual crossover."""
    nyquist = float(config.sample_rate) / 2.0
    if config.crossover_match_band_hz is None:
        lo_hz = 0.7 * float(config.crossover_hz)
        hi_hz = 1.3 * float(config.crossover_hz)
    else:
        lo_hz, hi_hz = config.crossover_match_band_hz
        if not float(lo_hz) < float(config.crossover_hz) < float(hi_hz):
            raise ValueError(
                "crossover_match_band_hz must contain crossover_hz"
            )
    # Keep the usual guard bands unless they would exclude the crossover.
    fc = float(config.crossover_hz)
    floor = 20.0 if fc > 20.0 else 0.7 * fc
    lo_hz = max(floor, min(float(lo_hz), nyquist * 0.95))
    ceiling = nyquist * 0.99
    if ceiling <= fc:
        ceiling = fc + (nyquist - fc) / 2
    hi_hz = min(ceiling, max(lo_hz + 1.0, float(hi_hz)))
    if not 0 < lo_hz < fc < hi_hz < nyquist:
        raise ValueError("cannot represent a match band around crossover_hz below Nyquist")
    return float(lo_hz), float(hi_hz)


def match_low_band_to_high_band(
    low_band: np.ndarray,
    high_band: np.ndarray,
    config: HybridRIRConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale one input using the same overlap weighting on both.

    Returns the scaled band, the applied gain, and the gain *before* clipping.
    The two differ whenever ``crossover_match_gain_range`` binds; the caller
    needs both to report the clipping (see the note at the clip).
    """
    lo_hz, hi_hz = effective_crossover_match_band(config)
    if hi_hz <= lo_hz:
        gain = np.ones((low_band.shape[0], 1), dtype=np.float64)
        return low_band, gain, gain

    sos_bp = butter(
        2,
        [lo_hz, hi_hz],
        btype="bandpass",
        fs=int(config.sample_rate),
        output="sos",
    )
    filt = sosfiltfilt if low_band.shape[-1] > 64 else sosfilt
    low_ref = filt(sos_bp, low_band, axis=-1)
    high_ref = filt(sos_bp, high_band, axis=-1)
    low_rms = np.sqrt(np.mean(low_ref**2, axis=-1, keepdims=True))
    high_rms = np.sqrt(np.mean(high_ref**2, axis=-1, keepdims=True))
    target_ratio = 10.0 ** (float(config.crossover_match_target_db) / 20.0)
    raw_gain = high_rms * target_ratio / np.maximum(low_rms, 1e-12)
    gain_min, gain_max = config.crossover_match_gain_range
    gain = np.clip(raw_gain, float(gain_min), float(gain_max))
    # Report the unclipped value so the caller can reproduce the diagnostic
    # even if a gain bound or the source-convention policy prevents applying it.
    return low_band * gain, gain, raw_gain


def hybrid_crossover(
    rir_low: np.ndarray,
    rir_high: np.ndarray,
    config: HybridRIRConfig,
) -> np.ndarray:
    output, _metadata = hybrid_crossover_with_metadata(
        rir_low,
        rir_high,
        config,
    )
    return output


def hybrid_crossover_with_metadata(
    rir_low: np.ndarray,
    rir_high: np.ndarray,
    config: HybridRIRConfig,
    *,
    measure_unapplied_energy_gain: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    low = coerce_rir_array(rir_low, config.num_sources, config.num_samples)
    high = coerce_rir_array(rir_high, config.num_sources, config.num_samples)
    # Linkwitz-Riley (4th order = Butterworth applied twice), filtered causally
    # so the RIR stays causal (no pre-ringing before the direct path). The LR
    # filters sum to an all-pass for identical inputs. They do not align the
    # phase of independently simulated transfers.
    sos_lp = butter(
        2,
        float(config.crossover_hz),
        btype="lowpass",
        fs=int(config.sample_rate),
        output="sos",
    )
    sos_hp = butter(
        2,
        float(config.crossover_hz),
        btype="highpass",
        fs=int(config.sample_rate),
        output="sos",
    )
    low_gain = np.ones((low.shape[0], 1), dtype=np.float64)
    raw_low_gain = low_gain
    unapplied_low_gain = None
    effective_match_band_hz = effective_crossover_match_band(config)
    if config.match_crossover_energy and config.rir_algorithm == "v2":
        low, low_gain, raw_low_gain = match_low_band_to_high_band(low, high, config)
    elif config.rir_algorithm == "v2" and measure_unapplied_energy_gain:
        _, _, unapplied_low_gain = match_low_band_to_high_band(low, high, config)

    low_band = sosfilt(sos_lp, sosfilt(sos_lp, low, axis=-1), axis=-1)
    high_band = sosfilt(sos_hp, sosfilt(sos_hp, high, axis=-1), axis=-1)
    if config.match_crossover_energy and config.rir_algorithm == "legacy":
        low_band, low_gain, raw_low_gain = match_low_band_to_high_band(
            low_band, high_band, config
        )
    out = low_band + high_band

    fade_samples = int(
        round(float(config.tail_fade_ms) * 1e-3 * float(config.sample_rate))
    )
    if fade_samples < 0:
        raise ValueError("tail_fade_ms cannot be negative")
    fade_samples = min(fade_samples, out.shape[-1])
    if fade_samples > 1:
        fade = np.square(
            np.cos(np.linspace(0.0, 0.5 * math.pi, fade_samples))
        )
        fade[-1] = 0.0
        out[..., -fade_samples:] *= fade
    elif fade_samples == 1:
        out[..., -1] = 0.0
    peak = float(np.max(np.abs(out)))
    normalization_gain = 1.0
    if (
        config.output_mode == "peak_normalized"
        and peak > 1e-9
        and config.normalize_peak > 0
    ):
        normalization_gain = float(config.normalize_peak) / peak
        out = out * normalization_gain
    metadata = {
        "filter": "causal_linkwitz_riley_fourth_order",
        "crossover_hz": float(config.crossover_hz),
        "energy_matching_requested": bool(config.match_crossover_energy),
        "energy_matching_applied": bool(config.match_crossover_energy),
        "effective_match_band_hz": [
            float(effective_match_band_hz[0]),
            float(effective_match_band_hz[1]),
        ],
        "low_band_gain_by_channel": [
            float(value) for value in low_gain[:, 0]
        ],
        "low_band_gain_requested_by_channel": [
            float(value) for value in raw_low_gain[:, 0]
        ],
        "low_band_gain_range": [
            float(config.crossover_match_gain_range[0]),
            float(config.crossover_match_gain_range[1]),
        ],
        "low_band_gain_clipped_channels": [
            index
            for index, (applied, requested) in enumerate(
                zip(low_gain[:, 0], raw_low_gain[:, 0])
            )
            if not math.isclose(
                float(applied), float(requested), rel_tol=1e-9, abs_tol=1e-12
            )
        ],
        "post_sum_peak_normalization_gain": float(normalization_gain),
        "tail_fade": {
            "policy": "raised_cosine_squared_to_zero",
            "duration_ms": float(config.tail_fade_ms),
            "sample_count": int(fade_samples),
        },
    }
    if config.rir_algorithm == "v2":
        # Measure the blend at the actual crossover before the common tail fade.
        # Compare with the magnitude we would get if these same phasors agreed.
        omega = 2.0 * np.pi * float(config.crossover_hz) / float(config.sample_rate)
        kernel = np.exp(-1j * omega * np.arange(config.num_samples))
        low_at_fc = low_band @ kernel
        high_at_fc = high_band @ kernel
        aligned_magnitude = np.abs(low_at_fc) + np.abs(high_at_fc)
        interference_db = [
            float(20.0 * np.log10(np.clip(abs(lo + hi) / magnitude, 1e-12, 1.0)))
            if magnitude > 1e-12 else None
            for lo, hi, magnitude in zip(low_at_fc, high_at_fc, aligned_magnitude)
        ]
        metadata.update(
            energy_matching_reference="same_bandpass_on_unfiltered_inputs",
            interference_db_at_crossover_by_channel=interference_db,
            phase_alignment_policy="physical_backend_timing",
        )
    if unapplied_low_gain is not None:
        metadata["unapplied_low_band_rms_gain_by_channel"] = (
            unapplied_low_gain[:, 0].tolist()
        )
    return out.astype(np.float32), metadata


def align_high_band_direct(
    rir: np.ndarray,
    scene: HybridRIRScene,
    config: HybridRIRConfig,
) -> np.ndarray:
    """Shift the geometric RIR so the direct path lands at ``distance / c``.

    Pyroomacoustics offsets every RIR by a constant fractional-delay length, so
    its direct path arrives later than the true geometric time. The low-frequency
    wave band carries the physical propagation delay from injection, so removing
    this constant offset keeps the two bands time-aligned at the direct path.
    """
    rir = np.asarray(rir, dtype=np.float64)
    mic = np.asarray(scene.mic_pos, dtype=np.float64)
    srcs = np.asarray(scene.source_pos, dtype=np.float64)
    fs = int(config.sample_rate)
    c = max(float(config.sound_speed), 1e-6)
    n = rir.shape[-1]
    shifts: list[int] = []
    for idx in range(min(rir.shape[0], srcs.shape[0])):
        distance = float(np.linalg.norm(srcs[idx] - mic))
        expected = int(round(distance / c * fs))
        lo = max(0, expected - 16)
        hi = min(n, expected + 160)
        if hi <= lo:
            continue
        channel = np.abs(rir[idx])
        peak = float(channel.max())
        if peak <= 0.0:
            continue
        seg = channel[lo:hi]
        threshold = 0.3 * peak
        crossing = int(np.argmax(seg >= threshold))
        if seg[crossing] < threshold:
            continue
        shifts.append((lo + crossing) - expected)
    shift = int(round(float(np.median(shifts)))) if shifts else 0
    if shift > 0:
        out = np.zeros_like(rir)
        out[:, : n - shift] = rir[:, shift:]
    else:
        out = rir.copy()

    # Fractional-delay kernels and the stochastic ray-tracing tail can leave
    # low-level samples before the physical source-to-receiver travel time.
    # Moving the common Pyroomacoustics filter delay to the left also moves
    # those samples to t=0. A real acoustic path cannot arrive before d/c, so
    # enforce that invariant independently for every source after alignment.
    for idx in range(min(out.shape[0], srcs.shape[0])):
        distance = float(np.linalg.norm(srcs[idx] - mic))
        first_physical_sample = int(math.floor(distance / c * fs))
        out[idx, : max(0, min(first_physical_sample, n))] = 0.0
    return out


def clip_rir_before_physical_arrival(
    rir: np.ndarray,
    scene: HybridRIRScene | RoomSceneV2,
    config: HybridRIRConfig,
) -> np.ndarray:
    """Enforce the discrete geometric-arrival support on each source channel.

    The low-frequency ARD/modal approximation is causal in its continuous wave
    model, but a finite voxel/modal reconstruction can produce tiny numerical
    support before the source-to-receiver travel time.  Keeping those samples
    would make a hybrid RIR fail the bank's hard causality invariant and would
    smear the direct arrival.  The bank's causality contract is therefore
    applied to every low-band backend before crossover.  The first allowed
    sample is ``floor(distance / c * fs)``; the boundary sample itself is
    preserved.
    """
    output = np.asarray(rir, dtype=np.float64).copy()
    if output.ndim != 2:
        raise ValueError(f"expected [channels, samples] RIR, got {output.shape}")
    distances = scene.source_distances()
    sound_speed = max(float(config.sound_speed), 1e-6)
    sample_rate = float(config.sample_rate)
    for channel, distance in enumerate(distances[: output.shape[0]]):
        first_physical = int(
            math.floor(float(distance) / sound_speed * sample_rate)
        )
        if first_physical > 0:
            output[channel, : min(first_physical, output.shape[1])] = 0.0
    return output


__all__ = [
    "align_high_band_direct",
    "clip_rir_before_physical_arrival",
    "effective_crossover_match_band",
    "hybrid_crossover",
    "hybrid_crossover_with_metadata",
    "match_low_band_to_high_band",
]
