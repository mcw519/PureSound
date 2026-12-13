"""Regression checks for the standalone Acoustic World benchmark."""

import json

import numpy as np
import pytest

from tools.benchmark_world import SCENES, benchmark, compare, fixture


@pytest.mark.parametrize("scene", SCENES)
def test_world_fixture_is_reproducible(scene):
    spec, assets = fixture(scene, "legacy")
    other, repeated = fixture(scene, "legacy")
    assert spec.to_dict() == other.to_dict()
    for key, samples in assets.items():
        np.testing.assert_array_equal(samples, repeated[key])


def test_comparison_checks_every_track_and_input(tmp_path):
    report, audio = benchmark(*fixture("static", "legacy"), repeats=1)
    assert report["peak_rss_bytes"] > 0
    assert report["rtf"] == report["median_s"] / 4
    assert all(value > 0 for value in report["profile_cumulative_s"].values())
    baseline = tmp_path / "static.npz"
    np.savez(baseline, report=json.dumps(report), **audio)
    assert compare(baseline, report, audio)["passed"]
    audio["reference-near"][0] += 0.01
    result = compare(baseline, report, audio)
    assert not result["passed"]
    assert not result["tracks"]["reference-near"]["passed"]
    with pytest.raises(ValueError, match="tracks differ"):
        compare(baseline, report, {})
    with pytest.raises(ValueError, match="inputs differ"):
        compare(baseline, dict(report, assets={}), audio)
