"""Offline checks. No C4DM recordings required."""

import numpy as np
import pytest

from tools.evaluate_world_rir import classroom, errors, evaluate, metrics


def test_geometry_and_options():
    base = classroom(30, 0, False)
    advanced = classroom(30, 0, True)
    assert base.room == advanced.room
    assert base.room.receivers[0].pose.position_m == [4.5, 1.85, 1.5]
    assert base.room.surfaces[-1].material_id.startswith("plasterboard")
    assert advanced.render_settings.hybrid_modal and advanced.max_order == 4


def test_arrival_precedes_louder_reflection():
    signal = np.zeros(16000)
    signal[[80, 200]] = [0.5, 1.0]
    assert metrics(signal)["arrival_ms"] == 5
    with pytest.raises(ValueError):
        metrics(signal * 0)


def test_bias_and_missing_pairs():
    rows = {
        "30x00y": {
            "measured": {"arrival_ms": 8, "t20_s": None},
            "v2": {"arrival_ms": 4, "t20_s": 1},
        },
        "60x00y": {
            "measured": {"arrival_ms": 13, "t20_s": 2},
            "v2": {"arrival_ms": 8, "t20_s": 1},
        },
    }
    stats = errors(rows, "v2")
    assert stats["relative_arrival_ms"]["mae"] == 0.5
    assert stats["t20_s"] == dict(count=1, missing=1, bias=-1.0, mae=1.0)


def test_reject_unknown_archive(tmp_path):
    path = tmp_path / "room.zip"
    path.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="C4DM"):
        evaluate(path)
