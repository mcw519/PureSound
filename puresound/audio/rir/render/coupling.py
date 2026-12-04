"""Causal PathEvent-early / multiband-FDN-late coupling.

The coupling does not depend on the hybrid generator or any backend.
Callers opt in with a PathEvent waveform, a physical direct-arrival sample, and
material-derived octave decay targets.  Samples through the transition start
are preserved exactly; a complementary equal-power crossfade then replaces
the coherent later paths with an internally contractive FDN tail.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from scipy.signal import butter, sosfilt

from puresound.audio.rir.contracts import RIRAlgorithm, validate_rir_algorithm
from puresound.audio.rir.render.directional_decay import DirectionalDecay, apply_directional_decay
from puresound.audio.rir.render.multiband_fdn import (
    MultibandFDNDesign,
    MultibandFDNRender,
    _fdn_partition_sos,
    design_multiband_fdn,
    render_multiband_fdn,
)


PATH_EVENT_FDN_COUPLING_POLICY = "puresound.path_event_fdn_coupling.v1"


@dataclass(frozen=True)
class PathEventFDNCouplingResult:
    """One coupled RIR plus its timing, energy, and FDN design evidence."""

    rir: np.ndarray
    coherent_component: np.ndarray
    diffuse_component: np.ndarray
    early_weight: np.ndarray
    late_weight: np.ndarray
    design: MultibandFDNDesign
    metadata: Mapping[str, Any]


def equal_power_transition_weights(
    sample_count: int,
    transition_start_sample: int,
    transition_end_sample: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return complementary cosine/sine weights with exact endpoint values."""

    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    start = int(transition_start_sample)
    end = int(transition_end_sample)
    if not 0 <= start < end < sample_count:
        raise ValueError(
            "transition must satisfy 0 <= start < end < sample_count"
        )

    early = np.ones(sample_count, dtype=np.float64)
    late = np.zeros(sample_count, dtype=np.float64)
    phase = np.linspace(0.0, 0.5 * math.pi, end - start + 1)
    early[start : end + 1] = np.cos(phase)
    late[start : end + 1] = np.sin(phase)
    early[end + 1 :] = 0.0
    late[end + 1 :] = 1.0
    return early, late


def _transition_samples(
    sample_count: int,
    sample_rate: int,
    direct_sample: int,
    mixing_time_s: float,
    transition_duration_s: float,
) -> tuple[int, int, int]:
    center = direct_sample + int(round(mixing_time_s * sample_rate))
    width = max(2, int(round(transition_duration_s * sample_rate)))
    start = max(direct_sample + 1, center - width // 2)
    end = start + width
    if end >= sample_count:
        end = sample_count - 1
        start = end - width
    if start <= direct_sample or start < 0 or end <= start:
        raise ValueError(
            "RIR is too short for the requested direct-relative mixing transition"
        )
    return int(center), int(start), int(end)


def transition_samples(
    sample_count: int,
    sample_rate: int,
    direct_sample: int,
    mixing_time_s: float,
    transition_duration_s: float,
) -> tuple[int, int, int]:
    """Public validated direct-relative transition timing contract."""

    return _transition_samples(
        sample_count,
        sample_rate,
        direct_sample,
        mixing_time_s,
        transition_duration_s,
    )


def _positive_root(
    target: float,
    coherent_energy: float,
    cross_inner_product: float,
    diffuse_energy: float,
) -> float:
    """Positive g with coherent + 2 g cross + g² diffuse = target, else 0."""

    tiny = np.finfo(np.float64).tiny
    if target <= tiny or diffuse_energy <= tiny:
        return 0.0
    remaining = max(0.0, target - coherent_energy)
    discriminant = max(0.0, cross_inner_product**2 + diffuse_energy * remaining)
    return (-cross_inner_product + math.sqrt(discriminant)) / diffuse_energy


def _energy_preserving_diffuse_gain(
    original: np.ndarray,
    coherent: np.ndarray,
    diffuse: np.ndarray,
    transition_start_sample: int,
    *,
    target_energy: float | None = None,
) -> tuple[float, dict[str, float]]:
    """Solve the positive quadratic root that preserves post-start energy."""

    start = int(transition_start_sample)
    original_tail = original[start:]
    coherent_tail = coherent[start:]
    diffuse_tail = diffuse[start:]
    finite_original_energy = float(np.dot(original_tail, original_tail))
    target = (
        finite_original_energy
        if target_energy is None
        else float(target_energy)
    )
    if not np.isfinite(target) or target < finite_original_energy:
        raise ValueError(
            "diffuse target energy must be finite and no smaller than the "
            "finite coherent reference"
        )
    coherent_energy = float(np.dot(coherent_tail, coherent_tail))
    diffuse_energy = float(np.dot(diffuse_tail, diffuse_tail))
    cross_inner_product = float(np.dot(coherent_tail, diffuse_tail))
    gain = _positive_root(target, coherent_energy, cross_inner_product, diffuse_energy)
    output_tail = coherent_tail + gain * diffuse_tail
    realized = float(np.dot(output_tail, output_tail))
    relative_error = (
        abs(realized - target) / target
        if target > np.finfo(np.float64).tiny
        else 0.0
    )
    return float(gain), {
        "target_original_post_transition_energy": target,
        "finite_original_post_transition_energy": finite_original_energy,
        "weighted_coherent_energy": coherent_energy,
        "weighted_fdn_energy_before_gain": diffuse_energy,
        "coherent_fdn_cross_inner_product": cross_inner_product,
        "fdn_output_gain": float(gain),
        "realized_coupled_post_transition_energy": realized,
        "relative_energy_error": float(relative_error),
    }


def energy_preserving_diffuse_gain(
    original: np.ndarray,
    coherent: np.ndarray,
    diffuse: np.ndarray,
    transition_start_sample: int,
    *,
    target_energy: float | None = None,
) -> tuple[float, dict[str, float]]:
    """Public positive-root solve used by mono and synchronized renderers."""

    return _energy_preserving_diffuse_gain(
        original,
        coherent,
        diffuse,
        transition_start_sample,
        target_energy=target_energy,
    )


def extrapolated_path_tail_energy_target(
    original: np.ndarray,
    transition_start_sample: int,
    sample_rate: int,
    target_rt60_s_by_hz: Mapping[float, float],
    *,
    terminal_window_s: float = 0.05,
    activity: np.ndarray | None = None,
) -> tuple[float, dict[str, float | int | str]]:
    """Extend a finite PathEvent tail with its material RT60 decay law.

    A maximum-order path renderer stops producing events long before a long
    material decay reaches the end of the RIR.  The final active window gives
    a local energy density; the material-derived median RT60 analytically
    integrates that density from the last event to the render boundary.
    ``activity`` (default: the signal itself) locates the last event, so a
    band-filtered tail uses its source's terminal window, not its filter ringing.
    """

    signal = np.asarray(original, dtype=np.float64).squeeze()
    start = int(transition_start_sample)
    if signal.ndim != 1 or not 0 <= start < signal.size:
        raise ValueError("invalid PathEvent tail for energy extrapolation")
    reference = signal if activity is None else np.asarray(activity, dtype=np.float64).squeeze()
    if reference.shape != signal.shape:
        raise ValueError("activity must have the shape of the PathEvent tail")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    rt60_values = np.asarray(
        [float(value) for value in target_rt60_s_by_hz.values()],
        dtype=np.float64,
    )
    if (
        rt60_values.size == 0
        or not np.all(np.isfinite(rt60_values))
        or np.any(rt60_values <= 0.0)
    ):
        raise ValueError("material RT60 targets must be finite and positive")

    tail = signal[start:]
    finite_energy = float(np.dot(tail, tail))
    events = reference[start:]
    peak = float(np.max(np.abs(events))) if events.size else 0.0
    active = np.flatnonzero(np.abs(events) > max(peak * 1e-10, 1e-15))
    effective_rt60 = float(np.median(rt60_values))
    if active.size == 0:
        return finite_energy, {
            "policy": "material_rt60_finite_path_extrapolation.v1",
            "finite_energy": finite_energy,
            "extrapolated_energy": 0.0,
            "effective_rt60_s": effective_rt60,
            "last_active_sample": start,
            "remaining_samples": int(signal.size - start - 1),
        }

    last = start + int(active[-1])
    remaining = int(signal.size - last - 1)
    window = max(8, int(round(float(terminal_window_s) * sample_rate)))
    window_start = max(start, last - window + 1)
    terminal = signal[window_start : last + 1]
    local_mean_energy = float(np.dot(terminal, terminal) / max(terminal.size, 1))
    decay_per_sample = math.exp(
        -6.0 * math.log(10.0) / (effective_rt60 * float(sample_rate))
    )
    extrapolated = (
        local_mean_energy
        * decay_per_sample
        * (1.0 - decay_per_sample**remaining)
        / max(1.0 - decay_per_sample, np.finfo(np.float64).eps)
        if remaining > 0
        else 0.0
    )
    target = finite_energy + extrapolated
    return float(target), {
        "policy": "material_rt60_finite_path_extrapolation.v1",
        "finite_energy": finite_energy,
        "extrapolated_energy": float(extrapolated),
        "effective_rt60_s": effective_rt60,
        "terminal_window_samples": int(terminal.size),
        "terminal_mean_energy_per_sample": local_mean_energy,
        "last_active_sample": int(last),
        "remaining_samples": remaining,
    }


def complete_path_tail_energy_target(
    band: np.ndarray,
    transition_start_sample: int,
    complete_until_sample: int,
    sample_rate: int,
    rt60_s: float,
    *,
    terminal_window_s: float = 0.05,
) -> tuple[float, dict[str, float | int | str]]:
    """Band tail energy counted only where the renderer enumerated every path.

    Before ``complete_until_sample`` the band signal is the full image sum: the
    paths the order bound omits, their kernels and their causal filters all
    start at or after it. After it the enumerated paths thin out, so they are
    not counted; the band RT60 carries the level of the last
    ``terminal_window_s`` before it on to the end of the RIR instead.
    """

    band = np.asarray(band, dtype=np.float64)
    start, complete_until = int(transition_start_sample), int(complete_until_sample)
    if not (0 <= start < complete_until <= band.size and 0.0 < rt60_s < math.inf and sample_rate > 0):
        raise ValueError("need 0 <= start < complete_until <= len(band), a finite positive RT60 and rate")
    alpha = 6.0 * math.log(10.0) / (float(rt60_s) * float(sample_rate))
    window = band[max(start, complete_until - int(round(terminal_window_s * sample_rate))) : complete_until]
    remaining = band.size - complete_until
    # At energy decay exp(-alpha) per sample, the window holds
    # L * sum_{j=1..W} exp(alpha j) for level L at complete_until, and the
    # remaining samples L * sum_{k=0..R-1} exp(-alpha k).
    continuation = (
        float(np.dot(window, window)) * -math.expm1(-alpha * remaining) / math.expm1(alpha * window.size)
    )
    finite = float(np.dot(band[start:complete_until], band[start:complete_until]))
    return finite + continuation, {
        "policy": "complete_image_interval_band_rt60_continuation.v1",
        "finite_energy": finite,
        "extrapolated_energy": continuation,
        "effective_rt60_s": float(rt60_s),
        "complete_until_sample": int(complete_until),
        "terminal_window_samples": int(window.size),
        "remaining_samples": int(remaining),
    }


def _band_energy_preserving_gains(
    signal: np.ndarray,
    coherent: np.ndarray,
    fdn: MultibandFDNRender,
    late_weight: np.ndarray,
    start: int,
    sample_rate: int,
    filter_order: int,
    complete_until: int | None = None,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Solve the positive root separately in every FDN band.

    The target and the coherent energy are split with the FDN's own
    power-complementary partition, so each band keeps the PathEvent tail
    energy of its octave; band b's FDN output carries all of its own energy.
    The analysis starts at the lower edge of the lowest FDN octave: below it
    the image-source tail carries a near-DC build-up that no FDN band models
    and the hybrid crossover removes. Without a ``complete_until`` sample the
    band target extrapolates from the last rendered event instead.
    """

    design = fdn.design
    centers = design.centers_hz
    lowest_edge_hz = centers[0] / math.sqrt(2.0)
    highpass = butter(
        filter_order, lowest_edge_hz, btype="highpass", fs=float(sample_rate), output="sos",
    )
    path = sosfilt(highpass, signal)
    early = sosfilt(highpass, coherent)
    realized_tail = early[start:].copy()
    gains = np.zeros(len(centers), dtype=np.float64)
    bands: dict[str, Any] = {}
    extrapolations: dict[str, Any] = {}
    for index, (center, rt60_s) in enumerate(zip(centers, design.target_rt60_s)):
        partition = _fdn_partition_sos(sample_rate, centers, index, filter_order)
        band_path = path if partition is None else sosfilt(partition, path)
        band_early = (early if partition is None else sosfilt(partition, early))[start:]
        if complete_until is None:
            target, extrapolations[f"{center:g}"] = extrapolated_path_tail_energy_target(
                band_path, start, sample_rate, {center: rt60_s}, activity=signal,
            )
        else:
            target, extrapolations[f"{center:g}"] = complete_path_tail_energy_target(
                band_path, start, complete_until, sample_rate, rt60_s,
            )
        fdn_tail = sosfilt(highpass, fdn.band_rirs[center] * late_weight)[start:]
        coherent_energy = float(np.dot(band_early, band_early))
        cross_inner_product = float(np.dot(early[start:], fdn_tail))
        fdn_energy = float(np.dot(fdn_tail, fdn_tail))
        gains[index] = _positive_root(target, coherent_energy, cross_inner_product, fdn_energy)
        realized_tail += gains[index] * fdn_tail
        bands[f"{center:g}"] = {
            "target_post_transition_energy": target,
            "coherent_energy": coherent_energy,
            "coherent_fdn_cross_inner_product": cross_inner_product,
            "fdn_energy_before_gain": fdn_energy,
            "fdn_output_gain": float(gains[index]),
        }
    target = sum(band["target_post_transition_energy"] for band in bands.values())
    realized = float(np.dot(realized_tail, realized_tail))
    return gains, {
        "analysis_highpass_hz": lowest_edge_hz,
        "bands": bands,
        "target_post_transition_energy": target,
        "realized_coupled_post_transition_energy": realized,
        "relative_energy_error": abs(realized - target) / target if target > 0.0 else 0.0,
    }, extrapolations


def couple_path_event_rir_with_fdn(
    path_event_rir: Any,
    sample_rate: int,
    direct_sample: int,
    target_rt60_s_by_hz: Mapping[float, float],
    *,
    mixing_time_s: float = 0.024,
    transition_duration_s: float = 0.016,
    delay_line_count: int = 16,
    seed: int = 0,
    filter_order: int = 4,
    directional_decay: DirectionalDecay | None = None,
    rir_algorithm: RIRAlgorithm = "legacy",
    complete_until_sample: int | None = None,
) -> PathEventFDNCouplingResult:
    """Replace coherent later paths with a causal, energy-matched FDN tail.

    The FDN is excited by the PathEvent response multiplied by the early
    transition weight.  Direct and early event amplitudes therefore seed the
    late state, while paths after the transition cannot keep injecting a sparse
    coherent pattern.  A positive-root solve preserves the energy from the
    transition start through the end of the finite RIR: one scalar over the
    full band in legacy, one root per FDN band in v2.  In v2,
    ``complete_until_sample`` is the first sample a path the renderer omitted
    could reach. When the crossfade ends before it, each band target counts
    the rendered paths only up to it.
    """

    validate_rir_algorithm(rir_algorithm)
    signal = np.asarray(path_event_rir, dtype=np.float64).squeeze()
    if signal.ndim == 0:
        signal = signal.reshape(1)
    if signal.ndim != 1:
        raise ValueError("PathEvent RIR must be one-dimensional")
    if signal.size < 3 or not np.all(np.isfinite(signal)):
        raise ValueError("PathEvent RIR must contain at least three finite samples")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    direct = int(direct_sample)
    if not 0 <= direct < signal.size:
        raise ValueError("direct_sample lies outside the PathEvent RIR")
    if not np.isfinite(mixing_time_s) or mixing_time_s <= 0.0:
        raise ValueError("mixing_time_s must be finite and positive")
    if not np.isfinite(transition_duration_s) or transition_duration_s <= 0.0:
        raise ValueError("transition_duration_s must be finite and positive")

    center, start, end = _transition_samples(
        signal.size,
        int(sample_rate),
        direct,
        float(mixing_time_s),
        float(transition_duration_s),
    )
    early_weight, late_weight = equal_power_transition_weights(
        signal.size,
        start,
        end,
    )
    design = design_multiband_fdn(
        int(sample_rate),
        target_rt60_s_by_hz,
        target_mixing_time_s=float(mixing_time_s),
        delay_line_count=int(delay_line_count),
        seed=int(seed),
    )

    excitation = signal * early_weight
    fdn = render_multiband_fdn(
        design,
        excitation,
        filter_order=int(filter_order),
    )
    coherent = excitation
    # The coherent part runs through the crossfade, so the rendered field
    # must be complete there; otherwise extrapolate from the last event.
    complete_until = (
        None if complete_until_sample is None or complete_until_sample < end
        else min(int(complete_until_sample), signal.size)
    )
    if rir_algorithm == "v2":
        band_gains, energy_metadata, extrapolation_metadata = _band_energy_preserving_gains(
            signal, coherent, fdn, late_weight, start, int(sample_rate), int(filter_order),
            complete_until,
        )
        diffuse = late_weight * np.sum(
            [gain * band for gain, band in zip(band_gains, fdn.band_rirs.values())], axis=0,
        )
    else:
        diffuse_before_gain = fdn.rir * late_weight
        target_energy, extrapolation_metadata = extrapolated_path_tail_energy_target(
            signal,
            start,
            int(sample_rate),
            target_rt60_s_by_hz,
        )
        diffuse_gain, energy_metadata = _energy_preserving_diffuse_gain(
            signal,
            coherent,
            diffuse_before_gain,
            start,
            target_energy=target_energy,
        )
        diffuse = diffuse_gain * diffuse_before_gain
        band_gains = np.full(design.band_count, diffuse_gain)
    if directional_decay is not None:
        diffuse, max_gain_db = apply_directional_decay(
            diffuse,
            fdn.band_rirs,
            directional_decay,
            sample_rate=int(sample_rate),
            transition_start=start,
            transition_end=end,
            mixing_time_s=mixing_time_s,
            band_gains=band_gains,
        )
    coupled = coherent + diffuse
    pre_transition_error = float(
        np.max(np.abs(coupled[: start + 1] - signal[: start + 1]))
    )
    metadata = {
        "policy": PATH_EVENT_FDN_COUPLING_POLICY,
        "scope": "opt_in_path_event_early_multiband_fdn_late",
        "sample_rate": int(sample_rate),
        "sample_count": int(signal.size),
        "seed": int(seed),
        "direct_sample": direct,
        "direct_time_s": float(direct / sample_rate),
        "mixing_time_s_after_direct": float(mixing_time_s),
        "transition_duration_s": float(transition_duration_s),
        "transition_center_sample": center,
        "transition_start_sample": start,
        "transition_end_sample": end,
        "transition_start_s_after_direct": float((start - direct) / sample_rate),
        "transition_end_s_after_direct": float((end - direct) / sample_rate),
        "crossfade": "complementary_equal_power_cosine_sine",
        "injection": "path_event_response_times_early_weight",
        "post_transition_energy_policy": (
            "per_fdn_band_positive_quadratic_root_above_the_lowest_octave"
            if rir_algorithm == "v2"
            else "material_rt60_extrapolated_positive_quadratic_root"
        ),
        "pre_transition_max_abs_error": pre_transition_error,
        "finite_output": bool(np.all(np.isfinite(coupled))),
        "energy": energy_metadata,
        "path_tail_extrapolation": extrapolation_metadata,
        "fdn_design": design.to_dict(include_coefficients=False),
    }
    if rir_algorithm == "v2" and complete_until_sample is not None:
        metadata["complete_until_sample"] = int(complete_until_sample)
        if complete_until is None:
            metadata["path_tail_fallback"] = "complete_image_interval_ends_before_the_crossfade_end"
    if directional_decay is not None:
        metadata["directional_decay"] = {
            "policy": "six_wall_ray_energy_transport",
            "transition_end_sample": end,
            "max_band_gain_db": max_gain_db,
            "post_directional_energy": float(np.dot(coupled[start:], coupled[start:])),
        }
    return PathEventFDNCouplingResult(
        rir=np.asarray(coupled, dtype=np.float64),
        coherent_component=np.asarray(coherent, dtype=np.float64),
        diffuse_component=np.asarray(diffuse, dtype=np.float64),
        early_weight=early_weight,
        late_weight=late_weight,
        design=design,
        metadata=metadata,
    )


__all__ = [
    "PATH_EVENT_FDN_COUPLING_POLICY",
    "PathEventFDNCouplingResult",
    "complete_path_tail_energy_target",
    "couple_path_event_rir_with_fdn",
    "energy_preserving_diffuse_gain",
    "equal_power_transition_weights",
    "extrapolated_path_tail_energy_target",
    "transition_samples",
]
