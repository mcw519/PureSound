"""Bank-level acoustic, listening, and downstream evidence contracts for M6 releases."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import binom, t as student_t

from puresound.audio.rir.bank.schema import RIRBankManifest, canonical_json_sha256
from puresound.audio.rir.bank.release import (
    RIRBankReleaseManifest,
    audit_m6_variant_release,
)


M6_THROUGHPUT_SCHEMA_VERSION = "puresound.m6_generation_throughput.v1"
M6_LISTENING_SCHEMA_VERSION = "puresound.m6_controlled_listening.v1"
M6_DOWNSTREAM_SCHEMA_VERSION = "puresound.m6_downstream_evaluation.v1"
M6_EVALUATION_SCHEMA_VERSION = "puresound.m6_bank_evaluation.v1"
M6_ACCEPTANCE_SCHEMA_VERSION = "puresound.m6_measured_acceptance.v1"
EVIDENCE_TIERS = ("contract_fixture", "empirical")


def _paired_t_confidence_interval(
    values: Sequence[Any],
    *,
    confidence_level: float = 0.95,
) -> tuple[float, float] | None:
    samples = np.asarray(tuple(values), dtype=np.float64)
    if (
        samples.ndim != 1
        or samples.size < 2
        or not np.isfinite(samples).all()
        or not 0.0 < float(confidence_level) < 1.0
    ):
        return None
    mean = float(np.mean(samples))
    standard_error = float(np.std(samples, ddof=1) / math.sqrt(samples.size))
    if standard_error == 0.0:
        return mean, mean
    critical = float(
        student_t.ppf(
            0.5 + 0.5 * float(confidence_level),
            int(samples.size - 1),
        )
    )
    return mean - critical * standard_error, mean + critical * standard_error


def _finite(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _integer(value: Any, default: int | None = None) -> int | None:
    if isinstance(value, bool):
        return default
    try:
        result = int(value)
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(numeric) or numeric != float(result):
        return default
    return result


def _sha256(value: Any) -> bool:
    digest = str(value or "").lower()
    return len(digest) == 64 and all(char in "0123456789abcdef" for char in digest)


def _load_json(value: str | Path | Mapping[str, Any] | None) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return dict(value)
    parsed = json.loads(Path(value).read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("evidence JSON root must be an object")
    return parsed


def _release_and_distributions(
    release_root: Path,
) -> tuple[RIRBankReleaseManifest, dict[str, dict[str, Any]]]:
    release = RIRBankReleaseManifest.from_json(
        (release_root / "rir_bank_release.json").read_text(encoding="utf-8")
    )
    distributions = {
        variant.variant_id: json.loads(
            (release_root / variant.distribution_path).read_text(encoding="utf-8")
        )
        for variant in release.variants
    }
    return release, distributions


def _channel_map(distribution: Mapping[str, Any]) -> dict[tuple[str, int], dict[str, Any]]:
    return {
        (str(row["item_id"]), int(row["channel"])): dict(row)
        for row in distribution["channels"]
    }


def _variant_invariance(
    calibrated: Mapping[str, Any],
    normalized: Mapping[str, Any],
) -> dict[str, Any]:
    first = _channel_map(calibrated)
    second = {
        (str(row["item_id"]).removesuffix("__peak_normalized"), int(row["channel"])): row
        for row in normalized["channels"]
    }
    metrics = ("drr_db", "c50_db", "c80_db", "t20_s", "mixing_time_s")
    errors: dict[str, float | None] = {}
    for metric in metrics:
        values = [
            abs(float(row[metric]) - float(second[key][metric]))
            for key, row in first.items()
            if key in second and row.get(metric) is not None and second[key].get(metric) is not None
        ]
        errors[metric] = max(values) if values else None
    matched = set(first) == set(second)
    return {
        "status": "pass" if matched else "fail",
        "matched_channel_identities": matched,
        "maximum_absolute_error": errors,
        "level_dependent_peak_change_expected": True,
    }


def _normalized_wasserstein(
    first: Sequence[Any],
    reference: Sequence[Any],
) -> float | None:
    a = np.asarray(
        [float(value) for value in first if value is not None and math.isfinite(float(value))],
        dtype=np.float64,
    )
    b = np.asarray(
        [
            float(value)
            for value in reference
            if value is not None and math.isfinite(float(value))
        ],
        dtype=np.float64,
    )
    if not a.size or not b.size:
        return None
    quantiles = np.linspace(0.0, 1.0, 101)
    distance = float(np.mean(np.abs(np.quantile(a, quantiles) - np.quantile(b, quantiles))))
    scale = float(np.quantile(b, 0.95) - np.quantile(b, 0.05))
    return distance / max(scale, 1e-12)


def compare_release_distributions(release_root: str | Path) -> dict[str, Any]:
    """Compare level variants and, when present, synthetic against measured."""

    root = Path(release_root)
    release, distributions = _release_and_distributions(root)
    calibrated = distributions.get("synthetic_calibrated")
    normalized = distributions.get("synthetic_peak_normalized")
    invariance = (
        _variant_invariance(calibrated, normalized)
        if calibrated is not None and normalized is not None
        else {
            "status": "not_evaluable",
            "reason": "calibrated and normalized variants are both required",
        }
    )
    real_variants = [
        variant for variant in release.variants if variant.origin == "real"
    ]
    if calibrated is None or not real_variants:
        measured = {
            "status": "not_evaluable",
            "reason": "no QC-passed measured variant is present in this release",
            "distances": None,
        }
    else:
        real = distributions[real_variants[0].variant_id]
        metrics = (
            "distance_m",
            "drr_db",
            "c50_db",
            "c80_db",
            "t20_s",
            "spectral_tilt_db_per_octave",
            "mixing_time_s",
            "late_median_normalized_density",
        )
        measured = {
            "status": "evaluated",
            "reference_variant_id": real_variants[0].variant_id,
            "distance_policy": "quantile_wasserstein_divided_by_reference_p05_p95_span",
            "distances": {
                metric: _normalized_wasserstein(
                    [row.get(metric) for row in calibrated["channels"]],
                    [row.get(metric) for row in real["channels"]],
                )
                for metric in metrics
            },
        }
    result: dict[str, Any] = {
        "schema_version": "puresound.m6_acoustic_distribution_comparison.v1",
        "release_sha256": release.release_sha256,
        "variant_scale_invariance": invariance,
        "synthetic_to_measured": measured,
    }
    result["comparison_sha256"] = canonical_json_sha256(result)
    return result


# Sabine critical distance of an omnidirectional source: sqrt(A / (16 pi))
# with A = 24 ln(10) V / (c T), in metres for V in m^3 and T in seconds.
_CRITICAL_DISTANCE_FACTOR = math.sqrt(
    24.0 * math.log(10.0) / (16.0 * math.pi * 343.0)
)
# Source distance divided by the critical distance.
_DISTANCE_BIN_EDGES = (0.0, 0.5, 1.0, 2.0, 4.0, math.inf)
# The bank QC default for a usable decay fit.
_MINIMUM_BAND_FIT_R_SQUARED = 0.70
_MINIMUM_MEASURED_ROOMS = 3
_MINIMUM_SYNTHETIC_ROOMS = 5
# Synthetic rooms are compared only where measured rooms exist.
_OVERLAP_FACTORS = {"volume_m3": 1.5, "mid_t20_s": 1.25}
# The octave bands of the bank QC report. Level, clarity and decay shape are
# read per band: a broadband value weights each band by its width and by the
# spectrum of the measurement source, so it mostly reports the response above
# 2 kHz.
_OCTAVE_BANDS = ("250", "500", "1000", "2000")
#: gate -> (observable, tolerance, tolerance is relative, binned by distance)
_ACCEPTANCE_GATES: dict[str, tuple[tuple[str, float, bool, bool], ...]] = {
    "band_reverberation_time": (
        ("t20_250_over_1000", 0.15, True, False),
        ("t20_500_over_1000", 0.15, True, False),
        ("t20_2000_over_1000", 0.15, True, False),
    ),
    "direct_and_clarity_versus_distance": tuple(
        (f"{name}_{center}", tolerance, False, True)
        for name, tolerance in (("drr_residual_db", 3.0), ("c50_residual_db", 2.0))
        for center in _OCTAVE_BANDS
    ),
    "decay_curve_shape": tuple(
        (f"{name}_{center}", tolerance, relative, binned)
        for name, tolerance, relative, binned in (
            ("t30_over_t20_minus_one", 0.05, False, False),
            ("edt_over_t20", 0.15, True, True),
        )
        for center in _OCTAVE_BANDS
    ),
    "early_reflection_structure": (
        ("mixing_time_ms_per_root_volume", 0.25, True, False),
        ("late_normalized_echo_density", 0.25, True, False),
    ),
}


def _positive(value: Any) -> float | None:
    number = _finite(value)
    return number if number is not None and number > 0.0 else None


def _channel_observables(
    metrics: Mapping[str, Any],
    distance_m: float | None,
    volume_m3: float | None,
) -> dict[str, Any]:
    """Scale-free observables of one channel.

    Level and clarity are reported per octave band as the excess over a
    diffuse field with the channel's own volume and distance and the band's
    own decay time, so a different mix of room sizes, distances and decay
    spectra does not read as a different sound field.
    """
    octave = metrics.get("octave_bands")
    entries = {
        center: octave[center]
        for center in _OCTAVE_BANDS
        if isinstance(octave, Mapping) and isinstance(octave.get(center), Mapping)
    }
    band: dict[str, float] = {}
    for center, entry in entries.items():
        fit = entry.get("decay_fit_r2")
        quality = _finite(fit.get("t20")) if isinstance(fit, Mapping) else None
        decay = _positive(entry.get("t20_s"))
        if decay and quality is not None and quality >= _MINIMUM_BAND_FIT_R_SQUARED:
            band[center] = decay
    values: dict[str, float] = {}
    if "1000" in band:
        for center in ("250", "500", "2000"):
            if center in band:
                values[f"t20_{center}_over_1000"] = band[center] / band["1000"]
    mid = [band[center] for center in ("500", "1000") if center in band]
    mid_t20 = sum(mid) / len(mid) if mid else None

    echo = metrics.get("echo_density")
    if isinstance(echo, Mapping):
        density = _positive(echo.get("late_median_normalized_density"))
        if density:
            values["late_normalized_echo_density"] = density
        mixing = _positive(echo.get("mixing_time_s"))
        if mixing and volume_m3:
            values["mixing_time_ms_per_root_volume"] = 1e3 * mixing / math.sqrt(volume_m3)

    # The distance bin of a channel is its distance over the critical distance
    # of the mid bands, the same in every band.
    normalized_distance = None
    over_critical: dict[str, float] = {}
    if volume_m3 and distance_m and mid_t20:
        critical = _CRITICAL_DISTANCE_FACTOR * math.sqrt(volume_m3 / mid_t20)
        normalized_distance = distance_m / critical
        over_critical = {
            center: distance_m / (_CRITICAL_DISTANCE_FACTOR * math.sqrt(volume_m3 / decay))
            for center, decay in band.items()
        }
    for center, entry in entries.items():
        # No fit-quality filter on the shape: a curved decay is the quantity of
        # interest, and it is exactly what a straight-line criterion would discard.
        edt, t20, t30 = (_positive(entry.get(name)) for name in ("edt_s", "t20_s", "t30_s"))
        if t20 and t30:
            values[f"t30_over_t20_minus_one_{center}"] = t30 / t20 - 1.0
        if normalized_distance is None:
            continue
        if edt and t20:
            values[f"edt_over_t20_{center}"] = edt / t20
        if center not in over_critical:
            continue
        drr = _finite(entry.get("drr_db"))
        if drr is not None:
            values[f"drr_residual_db_{center}"] = drr + 20.0 * math.log10(
                over_critical[center]
            )
        c50 = _finite(entry.get("c50_db"))
        if c50 is not None:
            late = math.exp(-6.0 * math.log(10.0) * 0.05 / band[center])
            values[f"c50_residual_db_{center}"] = c50 - 10.0 * math.log10(
                (over_critical[center] ** -2 + 1.0 - late) / late
            )
    return {
        "volume_m3": volume_m3,
        "mid_t20_s": mid_t20,
        "normalized_distance": normalized_distance,
        "values": values,
    }


def _acceptance_rooms(bank_root: Path) -> tuple[dict[str, list[dict[str, Any]]], set[str]]:
    """Group the QC-passed channels of one bank by physical room."""
    manifest = RIRBankManifest.from_json(
        (bank_root / "rir_bank_manifest.json").read_text(encoding="utf-8")
    )
    rooms: dict[str, list[dict[str, Any]]] = {}
    spaces: set[str] = set()
    for item in manifest.items:
        if item.qc_status != "pass" or item.qc_report_path is None:
            continue
        spaces.add(item.acoustic_space_id)
        scene = json.loads((bank_root / item.metadata_path).read_text(encoding="utf-8"))["scene"]
        report = json.loads((bank_root / item.qc_report_path).read_text(encoding="utf-8"))
        dimensions = scene.get("dimensions_m", scene.get("room_dim"))
        volume = (
            float(np.prod(np.asarray(dimensions, dtype=np.float64)))
            if isinstance(dimensions, list) and len(dimensions) == 3
            else None
        )
        # A measured item can hold channels of several rooms, and one measured
        # room can span several acoustic spaces (one per loudspeaker position).
        measured = {
            int(entry["channel"]): entry.get("measured_room")
            for entry in scene.get("channel_map", [])
            if isinstance(entry, Mapping) and "channel" in entry
        }
        for channel in report["channels"]:
            room = measured.get(int(channel["channel"]))
            room = room if isinstance(room, Mapping) else {}
            rooms.setdefault(
                str(room.get("room_id", item.acoustic_space_id)), []
            ).append(
                _channel_observables(
                    channel.get("metrics", {}),
                    _positive(channel.get("distance_m")),
                    _positive(room.get("volume_m3", volume)),
                )
            )
    return rooms, spaces


def _room_medians(
    rooms: Mapping[str, Sequence[Mapping[str, Any]]],
    observable: str,
    distance_bin: int | None,
) -> np.ndarray:
    """One value per room: rooms, not their correlated channels, are the sample."""
    medians = []
    for channels in rooms.values():
        values = [
            channel["values"][observable]
            for channel in channels
            if observable in channel["values"]
            and (
                distance_bin is None
                or _DISTANCE_BIN_EDGES[distance_bin]
                <= channel["normalized_distance"]
                < _DISTANCE_BIN_EDGES[distance_bin + 1]
            )
        ]
        if values:
            medians.append(float(np.median(values)))
    return np.asarray(medians, dtype=np.float64)


def _compare_room_samples(
    measured: np.ndarray,
    synthetic: np.ndarray,
    tolerance: float,
    relative: bool,
) -> dict[str, Any]:
    """Equivalence of the room medians plus coverage of the measured rooms.

    ``pass`` needs the bootstrap interval of the median difference inside the
    tolerance; ``fail`` needs it entirely outside, or significantly more
    measured rooms outside the synthetic range than chance allows. Anything
    else is ``inconclusive``: too few rooms to decide.
    """

    def bias(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
        if relative:
            return np.median(candidate, axis=-1) / np.median(reference, axis=-1) - 1.0
        return np.median(candidate, axis=-1) - np.median(reference, axis=-1)

    # A fixed generator keeps the report content addressed.
    rng = np.random.default_rng(0)
    draws = bias(
        measured[rng.integers(0, measured.size, size=(2000, measured.size))],
        synthetic[rng.integers(0, synthetic.size, size=(2000, synthetic.size))],
    )
    low, high = (float(value) for value in np.quantile(draws, [0.025, 0.975]))
    # A measured room counts as uncovered only beyond the tolerance, which is
    # the size of a difference that does not matter.
    lower, upper = np.quantile(synthetic, [0.025, 0.975])
    if relative:
        lower, upper = lower * (1.0 - tolerance), upper * (1.0 + tolerance)
    else:
        lower, upper = lower - tolerance, upper + tolerance
    outside = int(np.sum((measured < lower) | (measured > upper)))
    # A range estimated from m rooms misses a matching room with probability
    # near 0.05 + 2 / (m + 1).
    expected_outside = min(1.0, 0.05 + 2.0 / (synthetic.size + 1))
    uncovered_p_value = float(binom.sf(outside - 1, measured.size, expected_outside))
    if low > tolerance or high < -tolerance or uncovered_p_value < 1e-3:
        status = "fail"
    elif -tolerance <= low and high <= tolerance:
        status = "pass"
    else:
        status = "inconclusive"
    return {
        "status": status,
        "measured_rooms": int(measured.size),
        "synthetic_rooms": int(synthetic.size),
        "bias": float(bias(measured, synthetic)),
        "bias_confidence_interval_95": [low, high],
        "tolerance": tolerance,
        "tolerance_kind": "relative" if relative else "absolute",
        "measured_rooms_beyond_tolerance_of_synthetic_95_percent_range": outside,
        "uncovered_p_value": uncovered_p_value,
    }


def compare_bank_to_measured_reference(
    synthetic_bank_root: str | Path,
    reference_bank_root: str | Path,
) -> dict[str, Any]:
    """Gate a synthetic bank against held-out measured rooms.

    A gate passes when every observable it can evaluate passes
    :func:`_compare_room_samples`, and fails when any of them fails.
    """
    measured, measured_spaces = _acceptance_rooms(Path(reference_bank_root))
    candidates, _ = _acceptance_rooms(Path(synthetic_bank_root))

    def room_value(channels: Sequence[Mapping[str, Any]], key: str) -> float | None:
        values = [channel[key] for channel in channels if channel[key] is not None]
        return float(np.median(values)) if values else None

    synthetic = dict(candidates)
    overlap: dict[str, list[float]] = {}
    for key, factor in _OVERLAP_FACTORS.items():
        reference = [
            value for value in (room_value(rows, key) for rows in measured.values())
            if value is not None
        ]
        if not reference:
            continue
        low, high = min(reference) / factor, max(reference) * factor
        overlap[key] = [low, high]
        synthetic = {
            room: rows for room, rows in synthetic.items()
            if (value := room_value(rows, key)) is not None and low <= value <= high
        }

    gates: dict[str, Any] = {}
    for gate, observables in _ACCEPTANCE_GATES.items():
        cells = []
        for observable, tolerance, relative, binned in observables:
            for distance_bin in range(len(_DISTANCE_BIN_EDGES) - 1) if binned else (None,):
                reference = _room_medians(measured, observable, distance_bin)
                candidate = _room_medians(synthetic, observable, distance_bin)
                cell: dict[str, Any] = {
                    "observable": observable,
                    "distance_over_critical_distance": (
                        None if distance_bin is None
                        else [
                            _DISTANCE_BIN_EDGES[distance_bin],
                            _finite(_DISTANCE_BIN_EDGES[distance_bin + 1]),
                        ]
                    ),
                }
                if (
                    reference.size < _MINIMUM_MEASURED_ROOMS
                    or candidate.size < _MINIMUM_SYNTHETIC_ROOMS
                ):
                    cell.update(
                        status="not_evaluable",
                        measured_rooms=int(reference.size),
                        synthetic_rooms=int(candidate.size),
                    )
                else:
                    cell.update(_compare_room_samples(reference, candidate, tolerance, relative))
                cells.append(cell)
        statuses = {cell["status"] for cell in cells}
        if "fail" in statuses:
            status = "fail"
        elif statuses <= {"not_evaluable"}:
            status = "not_evaluable"
        elif statuses <= {"pass", "not_evaluable"}:
            status = "pass"
        else:
            status = "inconclusive"
        gates[gate] = {"status": status, "cells": cells}

    gate_statuses = {gate["status"] for gate in gates.values()}
    result: dict[str, Any] = {
        "schema_version": M6_ACCEPTANCE_SCHEMA_VERSION,
        "status": (
            "fail" if "fail" in gate_statuses
            else "pass" if gate_statuses == {"pass"}
            else "inconclusive"
        ),
        "measured_rooms": len(measured),
        "synthetic_rooms": len(candidates),
        "synthetic_rooms_in_measured_range": len(synthetic),
        "measured_range": overlap,
        "measured_acoustic_spaces": sorted(measured_spaces),
        "gates": gates,
    }
    result["acceptance_sha256"] = canonical_json_sha256(result)
    return result


def validate_throughput_report(
    report: Mapping[str, Any] | None,
    *,
    release_sha256: str,
) -> dict[str, Any]:
    if report is None:
        return {
            "valid": False,
            "empirical": False,
            "checks": {"report_present": False},
            "reason": "throughput report is missing",
        }
    elapsed = _finite(report.get("elapsed_seconds"))
    generated = _integer(report.get("items_generated"), -1)
    skipped = _integer(report.get("items_skipped"), -1)
    failed = _integer(report.get("items_failed"), -1)
    task_count = _integer(report.get("task_count"), -1)
    worker_count = _integer(report.get("num_workers"), 0)
    assert generated is not None
    assert skipped is not None
    assert failed is not None
    assert task_count is not None
    assert worker_count is not None
    rate = _finite(report.get("items_per_second"))
    checks = {
        "schema_matches": report.get("schema_version") == M6_THROUGHPUT_SCHEMA_VERSION,
        "release_matches": report.get("release_sha256") == release_sha256,
        "counts_are_consistent": (
            min(generated, skipped, failed, task_count) >= 0
            and generated + skipped + failed == task_count
        ),
        "elapsed_time_is_positive": elapsed is not None and elapsed > 0.0,
        "reported_rate_is_consistent": bool(
            elapsed is not None
            and elapsed > 0.0
            and rate is not None
            and math.isclose(rate, generated / elapsed, rel_tol=1e-9, abs_tol=1e-12)
        ),
        "worker_count_is_positive": worker_count > 0,
        "failure_count_is_explicit": failed >= 0,
    }
    return {
        "valid": bool(all(checks.values())),
        "empirical": bool(all(checks.values())),
        "checks": checks,
        "summary": {
            "task_count": task_count,
            "items_generated": generated,
            "items_skipped": skipped,
            "items_failed": failed,
            "elapsed_seconds": elapsed,
            "items_per_second": rate,
        },
    }


def validate_listening_report(
    report: Mapping[str, Any] | None,
    *,
    release_sha256: str,
) -> dict[str, Any]:
    if report is None:
        return {
            "valid": False,
            "empirical": False,
            "checks": {"report_present": False},
            "reason": "controlled listening report is missing",
        }
    raw_protocol = report.get("protocol", {})
    raw_results = report.get("results", {})
    raw_artifacts = report.get("artifacts", {})
    protocol = raw_protocol if isinstance(raw_protocol, Mapping) else {}
    results = raw_results if isinstance(raw_results, Mapping) else {}
    artifacts = raw_artifacts if isinstance(raw_artifacts, Mapping) else {}
    tier = report.get("evidence_tier")
    participants = _integer(protocol.get("participant_count"), 0)
    assert participants is not None
    margin = _finite(results.get("noninferiority_margin"))
    ci_low = _finite(results.get("confidence_interval_low"))
    explicitly_nonhuman = bool(
        protocol.get("explicitly_not_human_responses")
    )
    empirical_records_valid = True
    empirical_statistics_valid = True
    if tier == "empirical":
        assignments = artifacts.get("assignment_records")
        responses = artifacts.get("response_records")
        analysis_record = artifacts.get("analysis_record")
        empirical_records_valid = bool(
            isinstance(assignments, list)
            and assignments
            and isinstance(responses, list)
            and responses
            and isinstance(analysis_record, Mapping)
            and canonical_json_sha256(assignments)
            == artifacts.get("assignment_sha256")
            and canonical_json_sha256(responses)
            == artifacts.get("responses_sha256")
            and canonical_json_sha256(analysis_record)
            == artifacts.get("analysis_sha256")
        )
        participant_values: dict[str, list[float]] = {}
        if empirical_records_valid:
            for response in responses:
                if not isinstance(response, Mapping):
                    empirical_records_valid = False
                    break
                participant_id = str(response.get("participant_id", "")).strip()
                value = _finite(response.get("primary_endpoint_difference"))
                if not participant_id or value is None:
                    empirical_records_valid = False
                    break
                participant_values.setdefault(participant_id, []).append(value)
        participant_means = [
            float(np.mean(values))
            for _participant_id, values in sorted(participant_values.items())
        ]
        interval = _paired_t_confidence_interval(participant_means)
        estimate = _finite(results.get("estimate"))
        analysis_estimate = (
            _finite(analysis_record.get("estimate"))
            if isinstance(analysis_record, Mapping)
            else None
        )
        analysis_ci_low = (
            _finite(analysis_record.get("confidence_interval_low"))
            if isinstance(analysis_record, Mapping)
            else None
        )
        empirical_statistics_valid = bool(
            empirical_records_valid
            and len(participant_values) == participants
            and interval is not None
            and estimate is not None
            and ci_low is not None
            and analysis_estimate is not None
            and analysis_ci_low is not None
            and math.isclose(
                estimate,
                float(np.mean(participant_means)),
                rel_tol=1e-9,
                abs_tol=1e-12,
            )
            and math.isclose(
                ci_low,
                interval[0],
                rel_tol=1e-9,
                abs_tol=1e-12,
            )
            and math.isclose(
                analysis_estimate,
                estimate,
                rel_tol=1e-9,
                abs_tol=1e-12,
            )
            and math.isclose(
                analysis_ci_low,
                ci_low,
                rel_tol=1e-9,
                abs_tol=1e-12,
            )
        )
    checks = {
        "schema_matches": report.get("schema_version") == M6_LISTENING_SCHEMA_VERSION,
        "release_matches": report.get("release_sha256") == release_sha256,
        "evidence_tier_is_declared": tier in EVIDENCE_TIERS,
        "randomized_and_double_blind": bool(
            protocol.get("randomized") and protocol.get("double_blind")
        ),
        "common_loudness_policy": bool(protocol.get("common_loudness_master_gain")),
        "hidden_reference_and_anchor_present": bool(
            protocol.get("hidden_reference") and protocol.get("degraded_anchor")
        ),
        "room_disjoint_stimuli": bool(protocol.get("room_disjoint_stimuli")),
        "participant_count_is_declared": participants > 0,
        "empirical_claim_is_not_explicitly_nonhuman": bool(
            tier != "empirical" or not explicitly_nonhuman
        ),
        "empirical_artifacts_are_parsed_and_content_addressed": bool(
            tier != "empirical" or empirical_records_valid
        ),
        "empirical_participant_statistics_are_recomputed": bool(
            tier != "empirical" or empirical_statistics_valid
        ),
        "analysis_is_complete": bool(results.get("completed")),
        "noninferiority_is_recomputed": bool(
            margin is not None
            and margin >= 0.0
            and ci_low is not None
            and ci_low >= -margin
        ),
        "artifacts_are_content_addressed": bool(
            all(
                _sha256(artifacts.get(name))
                for name in ("assignment_sha256", "responses_sha256", "analysis_sha256")
            )
        ),
    }
    valid = bool(all(checks.values()))
    empirical = bool(valid and tier == "empirical" and participants >= 20)
    return {
        "valid": valid,
        "empirical": empirical,
        "checks": checks,
        "participant_count": participants,
        "evidence_tier": tier,
        "artifact_sha256": {
            name: artifacts.get(name)
            for name in (
                "assignment_sha256",
                "responses_sha256",
                "analysis_sha256",
            )
        },
    }


def _recipe_space_hash(
    release_root: Path,
    release: RIRBankReleaseManifest,
    recipe_id: str,
    split: str,
) -> str | None:
    recipe = next((item for item in release.recipes if item.recipe_id == recipe_id), None)
    if recipe is None or recipe.status != "ready" or recipe.split_indexes is None:
        return None
    path = release_root / recipe.split_indexes[split].path
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return canonical_json_sha256(
        sorted({str(row["acoustic_space_id"]) for row in rows})
    )


def validate_downstream_report(
    report: Mapping[str, Any] | None,
    *,
    release_root: str | Path,
    release: RIRBankReleaseManifest,
) -> dict[str, Any]:
    if report is None:
        return {
            "valid": False,
            "empirical": False,
            "checks": {"report_present": False},
            "reason": "room-disjoint downstream report is missing",
        }
    raw_protocol = report.get("protocol", {})
    raw_results = report.get("results", [])
    raw_artifacts = report.get("artifacts", {})
    protocol = raw_protocol if isinstance(raw_protocol, Mapping) else {}
    results = raw_results if isinstance(raw_results, list) else []
    artifacts = raw_artifacts if isinstance(raw_artifacts, Mapping) else {}
    tier = report.get("evidence_tier")
    recipe_id = str(protocol.get("recipe_id", ""))
    raw_seeds = protocol.get("seeds", ())
    parsed_seeds = (
        tuple(_integer(value) for value in raw_seeds)
        if isinstance(raw_seeds, Sequence) and not isinstance(raw_seeds, str)
        else ()
    )
    seeds = tuple(value for value in parsed_seeds if value is not None)
    seeds_well_formed = len(seeds) == len(parsed_seeds) and bool(parsed_seeds)
    expected_train_hash = _recipe_space_hash(
        Path(release_root), release, recipe_id, "train"
    )
    expected_test_hash = _recipe_space_hash(
        Path(release_root), release, recipe_id, "test"
    )
    result_consistency = True
    all_lower_bounds_positive = True
    recomputed_intervals: list[dict[str, float]] = []
    for result in results:
        if not isinstance(result, Mapping):
            result_consistency = False
            all_lower_bounds_positive = False
            continue
        try:
            baseline = np.asarray(
                result.get("baseline_by_seed", ()), dtype=np.float64
            )
            candidate = np.asarray(
                result.get("candidate_by_seed", ()), dtype=np.float64
            )
        except (TypeError, ValueError):
            result_consistency = False
            all_lower_bounds_positive = False
            continue
        if (
            baseline.size != len(seeds)
            or candidate.size != len(seeds)
            or not np.isfinite(baseline).all()
            or not np.isfinite(candidate).all()
        ):
            result_consistency = False
            continue
        direction = 1.0 if bool(result.get("higher_is_better")) else -1.0
        improvement = direction * (candidate - baseline)
        reported_mean = _finite(result.get("mean_improvement"))
        ci_low = _finite(result.get("confidence_interval_low"))
        interval = _paired_t_confidence_interval(improvement)
        result_consistency = bool(
            result_consistency
            and reported_mean is not None
            and math.isclose(
                reported_mean,
                float(np.mean(improvement)),
                rel_tol=1e-9,
                abs_tol=1e-12,
            )
            and ci_low is not None
            and interval is not None
            and math.isclose(
                ci_low,
                interval[0],
                rel_tol=1e-9,
                abs_tol=1e-12,
            )
        )
        all_lower_bounds_positive = bool(
            all_lower_bounds_positive
            and interval is not None
            and interval[0] > 0.0
        )
        if interval is not None:
            recomputed_intervals.append(
                {
                    "confidence_interval_low": float(interval[0]),
                    "confidence_interval_high": float(interval[1]),
                }
            )
    checks = {
        "schema_matches": report.get("schema_version") == M6_DOWNSTREAM_SCHEMA_VERSION,
        "release_matches": report.get("release_sha256") == release.release_sha256,
        "evidence_tier_is_declared": tier in EVIDENCE_TIERS,
        "ready_recipe_is_named": expected_train_hash is not None and expected_test_hash is not None,
        "at_least_three_unique_seeds": seeds_well_formed and len(set(seeds)) >= 3,
        "train_and_test_space_hashes_match_release": bool(
            protocol.get("train_acoustic_spaces_sha256") == expected_train_hash
            and protocol.get("test_acoustic_spaces_sha256") == expected_test_hash
        ),
        "room_disjoint_evaluation_is_declared": bool(
            protocol.get("room_disjoint") and protocol.get("evaluation_split") == "test"
        ),
        "frozen_training_and_model_recipe": bool(
            protocol.get("frozen_training_recipe")
            and protocol.get("frozen_model_recipe")
        ),
        "at_least_one_task_result": len(results) > 0,
        "per_seed_results_are_consistent": result_consistency,
        "all_primary_confidence_bounds_improve": all_lower_bounds_positive,
        "artifacts_are_content_addressed": bool(
            all(
                _sha256(artifacts.get(name))
                for name in ("training_recipe_sha256", "checkpoints_sha256", "analysis_sha256")
            )
        ),
    }
    valid = bool(all(checks.values()))
    empirical = bool(valid and tier == "empirical")
    return {
        "valid": valid,
        "empirical": empirical,
        "checks": checks,
        "seed_count": len(set(seeds)),
        "task_count": len(results),
        "evidence_tier": tier,
        "artifact_sha256": {
            name: artifacts.get(name)
            for name in (
                "training_recipe_sha256",
                "checkpoints_sha256",
                "analysis_sha256",
            )
        },
        "recomputed_confidence_intervals": recomputed_intervals,
    }


def evaluate_m6_release(
    release_root: str | Path,
    *,
    throughput_report: str | Path | Mapping[str, Any] | None = None,
    listening_report: str | Path | Mapping[str, Any] | None = None,
    downstream_report: str | Path | Mapping[str, Any] | None = None,
    acceptance_reference_bank: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate a variant release while keeping external evidence fail closed.

    ``acceptance_reference_bank`` is a QC-passed measured bank whose rooms are
    in none of the release's variants.
    """

    root = Path(release_root)
    release, distributions = _release_and_distributions(root)
    release_audit = audit_m6_variant_release(root)
    acoustics = compare_release_distributions(root)
    calibrated = next(
        (v for v in release.variants if v.variant_id == "synthetic_calibrated"), None
    )
    if acceptance_reference_bank is None or calibrated is None:
        acceptance: dict[str, Any] = {
            "status": "not_evaluable",
            "reason": "a held-out measured bank and a calibrated variant are both required",
        }
    else:
        acceptance = compare_bank_to_measured_reference(
            root / calibrated.bank_path, acceptance_reference_bank
        )
        shared = sorted(
            set(acceptance["measured_acoustic_spaces"])
            & {
                str(row["acoustic_space_id"])
                for variant in release.variants
                if variant.origin == "real"
                for row in distributions[variant.variant_id]["items"]
            }
        )
        if shared:
            acceptance = {
                "status": "invalid",
                "reason": "reference rooms are also in a measured variant of the release",
                "shared_acoustic_spaces": shared,
            }
    throughput = validate_throughput_report(
        _load_json(throughput_report), release_sha256=str(release.release_sha256)
    )
    listening = validate_listening_report(
        _load_json(listening_report), release_sha256=str(release.release_sha256)
    )
    downstream = validate_downstream_report(
        _load_json(downstream_report), release_root=root, release=release
    )
    invariant = acoustics["variant_scale_invariance"]
    invariant_errors = invariant.get("maximum_absolute_error", {})
    scale_invariance_passed = bool(
        invariant.get("status") == "pass"
        and all(
            value is None or float(value) <= 1e-4
            for value in invariant_errors.values()
        )
    )
    implementation_checks = {
        "m6_4_release_audit_passed": release_audit["valid"],
        "distribution_comparison_is_content_addressed": bool(
            acoustics.get("comparison_sha256")
            == canonical_json_sha256(
                {
                    key: value
                    for key, value in acoustics.items()
                    if key != "comparison_sha256"
                }
            )
        ),
        "level_variant_acoustic_invariance_passed": scale_invariance_passed,
        "generation_throughput_and_failures_reported": throughput["valid"],
        "listening_contract_is_fail_closed": bool(
            listening["valid"] or listening.get("reason")
        ),
        "downstream_contract_is_fail_closed": bool(
            downstream["valid"] or downstream.get("reason")
        ),
    }
    measured_status = acoustics["synthetic_to_measured"]["status"]
    empirical_checks = {
        "measured_acoustic_distribution_compared": measured_status == "evaluated",
        "held_out_measured_acceptance_passed": acceptance["status"] == "pass",
        "controlled_listening_empirical_passed": listening["empirical"],
        "room_disjoint_downstream_empirical_passed": downstream["empirical"],
    }
    implementation_passed = bool(all(implementation_checks.values()))
    empirical_passed = bool(all(empirical_checks.values()))
    report: dict[str, Any] = {
        "schema_version": M6_EVALUATION_SCHEMA_VERSION,
        "milestone": "M6.5",
        "release_id": release.release_id,
        "release_sha256": release.release_sha256,
        "release_audit": release_audit,
        "acoustic_distribution_evaluation": acoustics,
        "measured_acceptance_evaluation": acceptance,
        "throughput_evaluation": throughput,
        "listening_evaluation": listening,
        "downstream_evaluation": downstream,
        "implementation_checks": implementation_checks,
        "empirical_checks": empirical_checks,
        "implementation_exit": {
            "passed": implementation_passed,
            "m6_5_evaluation_pipeline_complete": implementation_passed,
        },
        "empirical_exit": {
            "passed": empirical_passed,
            "missing_evidence": [
                name for name, passed in empirical_checks.items() if not passed
            ],
        },
        "production_enablement": {
            "ready": bool(implementation_passed and empirical_passed),
            "reason": (
                "production requires measured acoustic, controlled listening, "
                "and room-disjoint downstream empirical evidence"
            ),
        },
    }
    report["evaluation_sha256"] = canonical_json_sha256(report)
    return report


__all__ = [
    "M6_ACCEPTANCE_SCHEMA_VERSION",
    "M6_DOWNSTREAM_SCHEMA_VERSION",
    "M6_EVALUATION_SCHEMA_VERSION",
    "M6_LISTENING_SCHEMA_VERSION",
    "M6_THROUGHPUT_SCHEMA_VERSION",
    "compare_bank_to_measured_reference",
    "compare_release_distributions",
    "evaluate_m6_release",
    "validate_downstream_report",
    "validate_listening_report",
    "validate_throughput_report",
]
