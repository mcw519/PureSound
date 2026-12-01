import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from puresound.inference import InferenceCancelled, ModelZoo, load_model
from puresound.streaming import StreamingOrt


VI_MODELS = [f"voice-isolate-dpcrn-{id}" for id in ("v8", "curriculum-v1", "curriculum-v2")]
NS_MODELS = [f"noise-suppression-dpcrn-mamba-v{id}" for id in (1, 2, 3)]


@pytest.mark.parametrize("model", VI_MODELS + NS_MODELS)
def test_frame_block_matches_single_hop_rollout(model, monkeypatch):
    monkeypatch.delenv("PURESOUND_ORT_SSM_LIBRARY", raising=False)
    monkeypatch.delenv("PURESOUND_VI_FRAME_LIBRARY", raising=False)
    monkeypatch.setenv("PURESOUND_ORT_FRAME_BLOCK", "off")
    reference = load_model(model, provider="cpu").open_stream()
    monkeypatch.delenv("PURESOUND_ORT_FRAME_BLOCK")
    runtime = load_model(model, provider="cpu")
    stream = runtime.open_stream()
    other = runtime.open_stream()
    assert other.frame_block is stream.frame_block
    signal = np.random.default_rng(72).normal(0, 0.12, 18413).astype(np.float32)

    expected = np.concatenate([reference.process_samples(signal), reference.flush()])
    # Small chunks advance through startup one hop at a time. The large chunk
    # switches to the block graph and back before a partial final hop.
    chunks = (signal[:379], signal[379:1177], signal[1177:17132], signal[17132:])
    parts = [stream.process_samples(chunk) for chunk in chunks]
    assert parts[0].size == 0 and parts[1].size == 5 * stream.hop_length
    assert stream.frame_block_hops == 96
    actual = np.concatenate([*parts, stream.flush()])
    assert actual.size == signal.size + stream.dry_delay
    assert stream.flush().size == 0
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-5)
    for name in stream.state:
        np.testing.assert_allclose(
            stream.state[name], reference.state[name], atol=1e-4, rtol=2e-4, err_msg=name
        )

    independent = np.concatenate([other.process_samples(signal), other.flush()])
    stream.reset()
    assert stream.frame_block_hops == 0
    repeated = np.concatenate([stream.process_samples(signal), stream.flush()])
    np.testing.assert_array_equal(independent, repeated)


@pytest.mark.parametrize("model", [VI_MODELS[0], NS_MODELS[-1]])
def test_python_sdk_switches_only_when_a_full_block_is_available(model, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "sdk/python"))
    from puresound_streaming import PureSoundStreamingRuntime

    path = ModelZoo.default().artifact_path(model)
    monkeypatch.delenv("PURESOUND_ORT_FRAME_BLOCK", raising=False)
    sdk = PureSoundStreamingRuntime(path, provider="cpu")
    monkeypatch.setenv("PURESOUND_ORT_FRAME_BLOCK", "off")
    reference = PureSoundStreamingRuntime(path, provider="cpu")
    signal = np.random.default_rng(11).normal(0, 0.13, 13571).astype(np.float32)
    chunks = [signal[i:i + 160] for i in range(0, 1600, 160)]
    for i, chunk in enumerate(chunks):
        output = sdk.process_samples(chunk)
        assert output.size == (0 if i < 3 else 160) and sdk.frame_block_hops == 0
        np.testing.assert_array_equal(output, reference.process_samples(chunk))
    actual = np.concatenate([sdk.process_samples(signal[1600:]), sdk.flush()])
    expected = np.concatenate([reference.process_samples(signal[1600:]), reference.flush()])
    assert sdk.frame_block_hops > 0 and reference.frame_block_hops == 0
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-5)
    sdk.reset()
    assert sdk.frame_block_hops == 0


def test_invalid_frame_block_falls_back_once(tmp_path, monkeypatch):
    monkeypatch.delenv("PURESOUND_ORT_FRAME_BLOCK", raising=False)
    zoo = ModelZoo.default()
    released = zoo.artifact_path("voice-isolate-dpcrn-v8")
    manifest = json.loads(released.with_suffix(".json").read_text())
    path = tmp_path / released.name
    shutil.copyfile(released, path)
    path.with_suffix(".json").write_text(json.dumps(manifest))
    path.with_suffix(".block.onnx").write_bytes(b"invalid")
    stream = StreamingOrt(path, provider="cpu")
    samples = np.random.default_rng(70).normal(0, 0.2, 13000).astype(np.float32)
    with pytest.warns(RuntimeWarning, match="frame block SHA256 mismatch") as warnings:
        actual = np.concatenate([stream.process_samples(samples), stream.flush()])
    assert len(warnings) == 1 and stream.frame_block_hops == 0
    monkeypatch.setenv("PURESOUND_ORT_FRAME_BLOCK", "off")
    baseline = StreamingOrt(path, provider="cpu")
    expected = np.concatenate([baseline.process_samples(samples), baseline.flush()])
    np.testing.assert_array_equal(actual, expected)


def test_python_sdk_rejects_a_corrupt_companion(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "sdk/python"))
    from puresound_streaming import PureSoundStreamingRuntime

    released = ModelZoo.default().artifact_path(NS_MODELS[0])
    model = tmp_path / released.name
    shutil.copyfile(released, model)
    shutil.copyfile(released.with_suffix(".json"), model.with_suffix(".json"))
    model.with_suffix(".block.onnx").write_bytes(b"invalid")
    monkeypatch.delenv("PURESOUND_ORT_FRAME_BLOCK", raising=False)
    sdk = PureSoundStreamingRuntime(model, provider="cpu")
    with pytest.warns(RuntimeWarning, match="frame block SHA256 mismatch"):
        actual = sdk.process_samples(np.zeros(10000, dtype=np.float32))
    assert actual.size > 0 and sdk.frame_block_hops == 0


def test_frame_block_preserves_progress_and_cancellation(monkeypatch):
    monkeypatch.delenv("PURESOUND_ORT_FRAME_BLOCK", raising=False)
    runtime = load_model("voice-isolate-dpcrn-v8", provider="cpu")
    samples = np.zeros(12813, dtype=np.float32)
    progress = []

    def report(value, phase):
        if phase == "processing_frames":
            progress.append(value)

    complete = runtime.infer({"audio": samples}, progress_callback=report)
    assert complete.metadata["frame_block_hops"] == 64
    assert len(progress) == (complete.outputs["audio"].size + 159) // 160
    assert progress == sorted(progress)
    progress.clear()
    with pytest.raises(InferenceCancelled):
        runtime.infer({"audio": samples}, progress_callback=report,
                      cancel_check=lambda: len(progress) == 4)
    assert len(progress) == 4
