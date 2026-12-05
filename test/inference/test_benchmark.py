"""Benchmarking the catalog's streaming artifacts: what is selected, what a
record carries, and the ``puresound models benchmark`` command."""

from __future__ import annotations

import json

import pytest

from puresound.cli import main
from puresound.inference import ModelZoo
from puresound.inference.benchmark import (
    STREAMING_PROCESSOR,
    _summarize_hops,
    run_benchmark,
    streaming_artifacts,
)


@pytest.fixture(scope="module")
def zoo():
    return ModelZoo.default()


def test_every_streaming_artifact_is_selected_and_nothing_else(zoo):
    pairs = streaming_artifacts(zoo)
    expected = {
        (model.id, artifact.variant)
        for model in zoo.list()
        for artifact in model.artifacts
        if artifact.processor == STREAMING_PROCESSOR
    }
    assert {(model.id, artifact.variant) for model, artifact in pairs} == expected
    assert all(artifact.processor == STREAMING_PROCESSOR for _, artifact in pairs)


def test_selection_narrows_by_model_and_variant(zoo):
    pairs = streaming_artifacts(zoo, ["voice-isolate-dpcrn-v8"], ["flash"])
    assert [(model.id, artifact.variant) for model, artifact in pairs] == [
        ("voice-isolate-dpcrn-v8", "flash")
    ]


def test_hop_rtf_and_percentiles_use_the_documented_units():
    summary = _summarize_hops([1_000_000, 2_000_000, 3_000_000, 4_000_000], 10.0)

    assert summary["timed_hops"] == 4
    assert summary["mean_hop_ms"] == pytest.approx(2.5)
    assert summary["p50_hop_ms"] == pytest.approx(2.5)
    assert summary["p95_hop_ms"] == pytest.approx(3.85)
    assert summary["p99_hop_ms"] == pytest.approx(3.97)
    assert summary["rtf"] == pytest.approx(2.5 / 10.0)
    assert summary["over_hop_budget"] == 0

    with pytest.raises(ValueError, match="positive"):
        _summarize_hops([], 10.0)
    with pytest.raises(ValueError, match="positive"):
        _summarize_hops([1], 0)


@pytest.mark.parametrize(
    "models, variants, error, match",
    [
        # Each of these would otherwise measure nothing and still succeed.
        (["speaker-verification-ps-spk-v1-1"], None, ValueError, "no streaming artifact"),
        (None, ["no-such-variant"], ValueError, "no-such-variant"),
        (["no-such-model"], None, KeyError, "no-such-model"),
    ],
)
def test_a_selection_that_measures_nothing_is_refused(zoo, models, variants, error, match):
    with pytest.raises(error, match=match):
        streaming_artifacts(zoo, models, variants)


def test_a_record_names_the_graph_and_threads_its_timing_belongs_to(zoo, monkeypatch):
    monkeypatch.delenv("PURESOUND_ORT_FRAME_BLOCK", raising=False)
    record = run_benchmark(zoo, models=["voice-isolate-dpcrn-v8"], variants=["default"],
                           seconds=1.0, repeats=2)

    assert record["schema_version"] == 2
    assert record["machine"]["onnxruntime"]
    assert record["settings"]["protocol"] == "process_samples_one_manifest_hop_v1"
    assert record["settings"]["pacing"] == "none"
    assert record["benchmark_script_sha256"]
    (result,) = record["results"]
    assert result["model_id"] == "voice-isolate-dpcrn-v8" and result["variant"] == "default"
    assert result["engine"] == "portable"
    assert result["rtf"] == pytest.approx(result["mean_hop_ms"] / result["hop_duration_ms"])
    assert result["rtf"] > 0 and len(result["rtf_repeats"]) == 2
    assert result["timed_hops"] == 100
    assert len(result["hop_latency_ns_repeats"]) == 2
    assert all(len(repeat) == 50 for repeat in result["hop_latency_ns_repeats"])
    assert result["p95_hop_ms"] > 0 and result["p99_hop_ms"] >= result["p95_hop_ms"]
    assert result["hop_samples"] == 160 and result["hop_duration_ms"] == pytest.approx(10.0)
    assert result["warmup_hops"] == 50 and result["pacing"] == "none"
    assert result["timed_audio_seconds"] == pytest.approx(0.5)
    assert result["provider"] == "CPUExecutionProvider"
    assert result["execution_graph"] == "dpcrn_v8.onnx" and result["native_ssm"] is False
    assert result["artifact_sha256"] == result["artifact_catalog_sha256"]
    assert result["manifest_sha256"] and result["input_samples_sha256"]
    # Only an int8 artifact has a distance from the float graph to report.
    assert result["int8_relative_error"] is None
    # The manifest recommends one thread for the optimized streaming graphs.
    assert result["intra_op_threads"] == 1
    assert result["frame_block_graph"] == "dpcrn_v8.block.onnx"
    # The frame-block companion needs a multi-hop input chunk; the measured
    # one-hop realtime calls do not exercise it.
    assert result["frame_block_hops"] == 0
    assert result["frame_block_size"] == 32
    assert 1 <= result["frame_block_intra_op_threads"] <= 4
    # The record carries the catalog card of what it measured, so it reads alone.
    card = record["models"]["voice-isolate-dpcrn-v8"]
    assert card["task"] == "voice_isolation" and card["display_name"]
    assert card["card"] == "egs/voice_isolate/pretrained_ckpt/README.md"
    assert set(card["artifacts"]) == {"default", "flash"}
    assert all(artifact["size_bytes"] > 0 for artifact in card["artifacts"].values())


def test_the_command_prints_a_table_and_writes_the_record(tmp_path, capsys):
    path = tmp_path / "bench.json"
    assert main(["models", "benchmark", "--model", "voice-isolate-dpcrn-v8", "--variant", "flash",
                 "--seconds", "1.0", "--repeats", "1", "--json", str(path)]) == 0
    output = capsys.readouterr().out
    assert "voice-isolate-dpcrn-v8" in output
    assert "p95 hop" in output
    record = json.loads(path.read_text(encoding="utf-8"))
    assert [(r["model_id"], r["variant"]) for r in record["results"]] == [
        ("voice-isolate-dpcrn-v8", "flash")
    ]
    assert 0 < record["results"][0]["int8_relative_error"] < 0.1
