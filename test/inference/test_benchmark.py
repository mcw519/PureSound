"""Benchmarking the catalog's streaming artifacts: what is selected, what a
record carries, and the ``puresound models benchmark`` command."""

from __future__ import annotations

import json
import os

import pytest

from puresound.cli import main
from puresound.inference import ModelZoo
from puresound.inference.benchmark import STREAMING_PROCESSOR, run_benchmark, streaming_artifacts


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
                           seconds=0.5, repeats=2)

    assert record["schema_version"] == 2
    assert record["machine"]["onnxruntime"]
    assert record["settings"]["modes"] == ["stream", "clip"] and record["settings"]["engines"] == ["portable"]
    assert record["settings"]["threads"] == 1
    stream, clip = record["results"][:2]
    # A one-CPU machine has no parallel figure to give.
    assert len(record["results"]) == (3 if (os.cpu_count() or 1) > 1 else 2)
    for result in record["results"]:
        assert result["model_id"] == "voice-isolate-dpcrn-v8" and result["variant"] == "default"
        assert result["engine"] == "portable"
        assert result["rtf"] > 0 and len(result["rtf_repeats"]) == 2 and result["cpu_per_audio"] > 0
        assert result["provider"] == "CPUExecutionProvider"
        assert result["execution_graph"] == "dpcrn_v8.onnx" and result["native_ssm"] is False
        assert not result["native_vi_frame"]
        # Only an int8 artifact has a distance from the float graph to report.
        assert result["int8_relative_error"] is None
        # The frame graph itself always runs on one thread.
        assert result["intra_op_threads"] == 1
    # Frame by frame, one hop per call: nothing to batch, so no block.
    assert stream["mode"] == "stream" and stream["hop_samples"] == 160
    assert "frame_block_hops" not in stream
    # The whole clip runs the multi-frame companion, held to the one thread too.
    assert clip["mode"] == "clip" and clip["parallel"] is False and stream["parallel"] is False
    assert clip["frame_block_graph"] == "dpcrn_v8.block.onnx"
    assert clip["frame_block_hops"] == clip["frame_block_size"] == 32
    assert clip["frame_block_intra_op_threads"] == 1
    # Beside it, what infer() gives an application: the companion on its own threads.
    for parallel in record["results"][2:]:
        assert parallel["mode"] == "clip" and parallel["parallel"] is True
        assert 1 < parallel["frame_block_intra_op_threads"] <= 4
    # The record carries the catalog card of what it measured, so it reads alone.
    card = record["models"]["voice-isolate-dpcrn-v8"]
    assert card["task"] == "voice_isolation" and card["display_name"]
    assert card["card"] == "egs/voice_isolate/pretrained_ckpt/README.md"
    assert set(card["artifacts"]) == {"default", "flash"}
    assert all(artifact["size_bytes"] > 0 for artifact in card["artifacts"].values())


def test_portable_rows_ignore_native_libraries_in_the_environment(zoo, monkeypatch, tmp_path):
    # A broken library left in the environment would otherwise be tried, and
    # a working one would silently turn the portable rows native.
    monkeypatch.setenv("PURESOUND_DPCRN_FRAME_LIBRARY", str(tmp_path / "missing.dylib"))
    record = run_benchmark(zoo, models=["voice-isolate-dpcrn-v8"], variants=["default"],
                           modes=["stream"], seconds=0.3, repeats=1)
    (result,) = record["results"]
    assert result["engine"] == "portable" and not result["native_vi_frame"]
    assert os.environ["PURESOUND_DPCRN_FRAME_LIBRARY"] == str(tmp_path / "missing.dylib")


def test_a_native_engine_needs_its_library(zoo, tmp_path):
    with pytest.raises(FileNotFoundError, match="native-ssm"):
        run_benchmark(zoo, models=["voice-isolate-dpcrn-v8"], native={"native-ssm": tmp_path / "none.so"})
    with pytest.raises(ValueError, match="modes"):
        run_benchmark(zoo, models=["voice-isolate-dpcrn-v8"], modes=["batch"])


def test_a_native_engine_that_does_not_engage_leaves_no_row(zoo, tmp_path):
    # The VI models have no native SSM companion graph: the engine has nothing to run.
    library = tmp_path / "libpuresound_ssm.so"
    library.write_bytes(b"not a library")
    record = run_benchmark(zoo, models=["voice-isolate-dpcrn-v8"], variants=["default"], modes=["stream"],
                           native={"native-ssm": library}, seconds=0.3, repeats=1)
    assert [(r["engine"], r["mode"]) for r in record["results"]] == [("portable", "stream")]


def test_the_command_prints_a_table_and_writes_the_record(tmp_path, capsys):
    path = tmp_path / "bench.json"
    assert main(["models", "benchmark", "--model", "voice-isolate-dpcrn-v8", "--variant", "flash",
                 "--mode", "stream", "--seconds", "0.5", "--repeats", "1", "--json", str(path)]) == 0
    out = capsys.readouterr().out
    assert "voice-isolate-dpcrn-v8" in out and "stream" in out
    record = json.loads(path.read_text(encoding="utf-8"))
    assert [(r["model_id"], r["variant"], r["engine"], r["mode"]) for r in record["results"]] == [
        ("voice-isolate-dpcrn-v8", "flash", "portable", "stream")
    ]
    assert 0 < record["results"][0]["int8_relative_error"] < 0.1


@pytest.mark.parametrize("engine, details, engaged", [
    ("portable", {}, True),
    ("native-ssm", {"native_ssm": True}, True),
    ("native-ssm", {"native_ssm": False}, False),
    ("native-frame", {"native_vi_frame": True}, True),
    # A whole clip the multi-frame companion ran is not the single-hop engine's figure.
    ("native-frame", {"native_mamba_frame": True, "frame_block_hops": 992}, False),
    ("native-frame", {}, False),
])
def test_a_native_row_needs_its_engine_to_have_done_the_work(engine, details, engaged):
    from puresound.inference.benchmark import _engaged

    assert _engaged(engine, details) is engaged
