import math

import numpy as np
import pytest

from puresound.audio.rir.bank import evaluation
from puresound.audio.rir.bank.evaluation import (
    M6_LISTENING_SCHEMA_VERSION,
    M6_THROUGHPUT_SCHEMA_VERSION,
    validate_listening_report,
    validate_throughput_report,
)

RELEASE_SHA = "a" * 64


def test_missing_or_malformed_external_evidence_is_invalid_instead_of_raising():
    assert validate_throughput_report(None, release_sha256=RELEASE_SHA)["valid"] is False
    assert validate_listening_report(None, release_sha256=RELEASE_SHA)["empirical"] is False

    throughput = {
        "schema_version": M6_THROUGHPUT_SCHEMA_VERSION,
        "release_sha256": RELEASE_SHA,
        "task_count": None,
        "items_generated": "not-an-integer",
        "items_skipped": [],
        "items_failed": {},
        "elapsed_seconds": "not-a-number",
        "items_per_second": None,
        "num_workers": False,
    }
    listening = {
        "schema_version": M6_LISTENING_SCHEMA_VERSION,
        "release_sha256": RELEASE_SHA,
        "evidence_tier": "empirical",
        "protocol": [],
        "results": "invalid",
        "artifacts": None,
    }

    assert validate_throughput_report(throughput, release_sha256=RELEASE_SHA)[
        "valid"
    ] is False
    assert validate_listening_report(listening, release_sha256=RELEASE_SHA)[
        "valid"
    ] is False


def test_throughput_contract_recomputes_rate_and_counts():
    report = {
        "schema_version": M6_THROUGHPUT_SCHEMA_VERSION,
        "release_sha256": RELEASE_SHA,
        "task_count": 6,
        "items_generated": 5,
        "items_skipped": 1,
        "items_failed": 0,
        "elapsed_seconds": 2.0,
        "items_per_second": 2.5,
        "num_workers": 2,
    }
    assert validate_throughput_report(report, release_sha256=RELEASE_SHA)["valid"]
    report["items_per_second"] = 3.0
    assert not validate_throughput_report(report, release_sha256=RELEASE_SHA)["valid"]


@pytest.mark.parametrize(
    "protocol_overrides,failed_check",
    [
        ({"double_blind": False}, "randomized_and_double_blind"),
        (
            {"explicitly_not_human_responses": True},
            "empirical_claim_is_not_explicitly_nonhuman",
        ),
    ],
    ids=["unblinded", "explicitly_nonhuman"],
)
def test_listening_contract_rejects_an_empirical_claim_it_cannot_back(
    protocol_overrides, failed_check
):
    report = {
        "schema_version": M6_LISTENING_SCHEMA_VERSION,
        "release_sha256": RELEASE_SHA,
        "evidence_tier": "empirical",
        "protocol": {
            "randomized": True,
            "double_blind": True,
            "common_loudness_master_gain": True,
            "hidden_reference": True,
            "degraded_anchor": True,
            "room_disjoint_stimuli": True,
            "participant_count": 24,
            **protocol_overrides,
        },
        "results": {
            "completed": True,
            "noninferiority_margin": 0.1,
            "confidence_interval_low": 0.0,
        },
        "artifacts": {
            "assignment_sha256": "1" * 64,
            "responses_sha256": "2" * 64,
            "analysis_sha256": "3" * 64,
        },
    }

    result = validate_listening_report(report, release_sha256=RELEASE_SHA)

    assert result["valid"] is False
    assert result["empirical"] is False
    assert result["checks"][failed_check] is False


def _diffuse_metrics(volume, t20, distance, *, drr_offset_db=0.0, band_2000=1.0, curvature=0.0):
    """QC metrics of a channel in an ideal diffuse field, with optional departures."""

    def band(decay):
        critical = math.sqrt(24 * math.log(10) * volume / (16 * math.pi * 343.0 * decay))
        late = 10 ** (-6 * 0.05 / decay)
        direct = (critical / distance) ** 2
        return {
            "drr_db": 10 * math.log10(direct) + drr_offset_db,
            "c50_db": 10 * math.log10((direct + 1 - late) / late),
            "edt_s": decay,
            "t20_s": decay,
            "t30_s": decay * (1 + curvature),
            "decay_fit_r2": {"t20": 0.99},
        }

    return {
        "octave_bands": {
            "250": band(t20), "500": band(t20), "1000": band(t20),
            "2000": band(t20 * band_2000),
        },
        "echo_density": {
            "mixing_time_s": 1e-3 * math.sqrt(volume),
            "late_median_normalized_density": 0.9,
        },
    }


def _rooms(count, seed, **departures):
    """Rooms of 40-400 m3 with twelve channels each and realistic room-to-room spread."""
    rng = np.random.default_rng(seed)
    rooms = {}
    for index in range(count):
        volume = float(rng.uniform(40, 400))
        t20 = float(rng.uniform(0.3, 0.9))
        offset = departures.get("drr_offset_db", 0.0) + float(rng.normal(0, 1.0))
        rooms[f"room{seed}_{index}"] = [
            evaluation._channel_observables(
                _diffuse_metrics(
                    volume, t20, distance, drr_offset_db=offset,
                    band_2000=departures.get("band_2000", 1.0) * float(rng.normal(1, 0.03)),
                    curvature=departures.get("curvature", 0.0) + float(rng.normal(0, 0.01)),
                ),
                distance, volume,
            )
            for distance in rng.uniform(0.3, 6.0, size=12)
        ]
    return rooms


def _gate_statuses(monkeypatch, measured, synthetic):
    banks = {"measured": (measured, set()), "synthetic": (synthetic, set())}
    monkeypatch.setattr(evaluation, "_acceptance_rooms", lambda root: banks[root.name])
    report = evaluation.compare_bank_to_measured_reference("synthetic", "measured")
    return report, {name: gate["status"] for name, gate in report["gates"].items()}


def test_acceptance_observables_vanish_in_a_diffuse_field():
    # The 2 kHz band decays faster than the mid bands that set the distance bin.
    observed = evaluation._channel_observables(
        _diffuse_metrics(120.0, 0.5, 2.0, band_2000=0.6), 2.0, 120.0
    )
    assert observed["normalized_distance"] == pytest.approx(2.0 / (0.0566 * math.sqrt(240)), rel=2e-3)
    values = observed["values"]
    assert values["t20_2000_over_1000"] == pytest.approx(0.6)
    for center in ("250", "500", "1000", "2000"):
        assert values[f"drr_residual_db_{center}"] == pytest.approx(0.0, abs=1e-9)
        assert values[f"c50_residual_db_{center}"] == pytest.approx(0.0, abs=1e-9)
        assert values[f"edt_over_t20_{center}"] == 1.0
        assert values[f"t30_over_t20_minus_one_{center}"] == 0.0
    assert values["mixing_time_ms_per_root_volume"] == pytest.approx(1.0)


def test_acceptance_passes_matching_rooms_and_isolates_each_departure(monkeypatch):
    measured = _rooms(16, seed=1)
    report, statuses = _gate_statuses(monkeypatch, measured, _rooms(200, seed=2))
    assert report["status"] == "pass" and set(statuses.values()) == {"pass"}

    # A difference inside the tolerance is not a failure.
    report, _ = _gate_statuses(monkeypatch, measured, _rooms(200, seed=3, drr_offset_db=1.5))
    assert report["status"] == "pass"

    for departure, failing in (
        ({"drr_offset_db": 5.0}, "direct_and_clarity_versus_distance"),
        ({"band_2000": 0.7}, "band_reverberation_time"),
        ({"curvature": 0.2}, "decay_curve_shape"),
    ):
        report, statuses = _gate_statuses(monkeypatch, measured, _rooms(200, seed=3, **departure))
        assert report["status"] == "fail"
        assert [name for name, status in statuses.items() if status == "fail"] == [failing]


def test_acceptance_counts_rooms_not_channels_and_requires_coverage(monkeypatch):
    two_rooms = dict(list(_rooms(16, seed=1).items())[:2])
    report, statuses = _gate_statuses(monkeypatch, two_rooms, _rooms(200, seed=2))
    assert report["status"] == "inconclusive"
    assert set(statuses.values()) == {"not_evaluable"}

    # The same median, but the synthetic rooms span a fraction of the measured ones.
    measured = _rooms(16, seed=1)
    narrow = {
        name: [
            {**channel, "values": {
                **channel["values"],
                "late_normalized_echo_density": 0.9 + 0.001 * index,
            }}
            for channel in channels
        ]
        for index, (name, channels) in enumerate(_rooms(200, seed=2).items())
    }
    wide = {
        name: [
            {**channel, "values": {
                **channel["values"],
                "late_normalized_echo_density": 0.4 + index / 15,
            }}
            for channel in channels
        ]
        for index, (name, channels) in enumerate(measured.items())
    }
    report, statuses = _gate_statuses(monkeypatch, wide, narrow)
    cell = report["gates"]["early_reflection_structure"]["cells"][-1]
    assert cell["observable"] == "late_normalized_echo_density"
    assert cell["measured_rooms_beyond_tolerance_of_synthetic_95_percent_range"] >= 5
    assert cell["uncovered_p_value"] < 1e-3
    assert statuses["early_reflection_structure"] == "fail"


def test_acceptance_compares_only_synthetic_rooms_inside_the_measured_range(monkeypatch):
    measured = _rooms(16, seed=1)
    large = {
        name: [{**channel, "volume_m3": 5000.0} for channel in channels]
        for name, channels in _rooms(50, seed=4, drr_offset_db=9.0).items()
    }
    matching = _rooms(200, seed=2)
    alone, _ = _gate_statuses(monkeypatch, measured, matching)
    report, statuses = _gate_statuses(monkeypatch, measured, {**matching, **large})
    assert report["synthetic_rooms"] == 250
    assert report["synthetic_rooms_in_measured_range"] == alone["synthetic_rooms_in_measured_range"]
    assert statuses["direct_and_clarity_versus_distance"] == "pass"
