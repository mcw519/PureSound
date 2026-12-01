from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import soundfile as sf

from puresound.inference import ModelZoo, load_model
from puresound.streaming.native.build import build_frame_library
from puresound.streaming.native.dpcrn_frame import frame_available


@pytest.fixture(scope="module")
def native_library(tmp_path_factory):
    if not frame_available():
        pytest.skip("native DPCRN frame requires Apple Silicon and macOS 14 or later")
    return build_frame_library(tmp_path_factory.mktemp("dpcrn-frame") / "libdpcrn.dylib")


@pytest.fixture(autouse=True)
def isolate_library_selection(monkeypatch):
    for key in ("PURESOUND_DPCRN_FRAME_LIBRARY", "PURESOUND_VI_FRAME_LIBRARY", "PURESOUND_ORT_SSM_LIBRARY"):
        monkeypatch.delenv(key, raising=False)


def stream_hops(stream, samples):
    chunks = [stream.process_samples(samples[i:i + 160]) for i in range(0, len(samples), 160)]
    counts = [chunk.size for chunk in chunks]
    chunks.append(stream.flush())
    assert stream.flush().size == 0
    return np.concatenate(chunks), counts


@pytest.mark.parametrize("variant", ["v8", "curriculum-v1", "curriculum-v2"])
def test_native_vi_matches_audio_timing_and_state(native_library, monkeypatch, variant):
    model_id = f"voice-isolate-dpcrn-{variant}"
    monkeypatch.delenv("PURESOUND_VI_FRAME_LIBRARY", raising=False)
    portable = load_model(model_id, provider="cpu").open_stream()
    monkeypatch.setenv("PURESOUND_VI_FRAME_LIBRARY", str(native_library))
    model = load_model(model_id, provider="cpu")
    native = model.open_stream()
    assert native.native_vi_frame_enabled and not portable.native_vi_frame_enabled
    assert native.native_vi_pcm_enabled == (variant == "curriculum-v2")

    clip = ModelZoo.default().path_for("puresound/web/static/samples/near-and-far.wav")
    real, _ = sf.read(clip, dtype="float32")
    rng = np.random.default_rng(15)
    for spectrum in rng.normal(0, 0.2, (48, 1, 257, 2)).astype(np.float32):
        expected_frame = portable.run_frame(spectrum)
        np.testing.assert_allclose(native.run_frame(spectrum), expected_frame, atol=2e-6, rtol=2e-5)
        for name, state in portable.state.items():
            np.testing.assert_allclose(native.state[name], state, atol=8e-4, rtol=6e-4, err_msg=name)
    native.reset()
    portable.reset()
    assert native.native_vi_pcm_enabled == (variant == "curriculum-v2")
    signal = np.concatenate([real[:63793], rng.normal(0, 0.025, 18017).astype(np.float32)])
    expected, before = stream_hops(portable, signal)
    actual, after = stream_hops(native, signal)
    assert before == after and after[:5] == [0, 0, 0, 160, 160]
    assert len(actual) == len(signal) + native.dry_delay and native.dry_delay == 480
    assert native.frame_block_hops == 0
    assert native.native_vi_pcm_enabled == (variant == "curriculum-v2")
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-5)
    for name, state in portable.state.items():
        np.testing.assert_allclose(native.state[name], state, atol=8e-4, rtol=6e-4, err_msg=name)

    other = model.open_stream()
    assert native.session is other.session
    native.reset()
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(stream_hops, native, signal)
        second = executor.submit(stream_hops, other, signal[::-1])
        output, sizes = first.result()
        reversed_output, _ = second.result()
    assert sizes == before
    np.testing.assert_allclose(output, expected, atol=2e-6, rtol=2e-5)
    portable.reset()
    np.testing.assert_allclose(reversed_output, stream_hops(portable, signal[::-1])[0],
                               atol=2e-6, rtol=2e-5)


def test_curriculum_v2_pcm_switches_to_frame_stream_without_losing_audio(native_library, monkeypatch):
    model_id = "voice-isolate-dpcrn-curriculum-v2"
    monkeypatch.delenv("PURESOUND_VI_FRAME_LIBRARY", raising=False)
    portable = load_model(model_id, provider="cpu").open_stream()
    monkeypatch.setenv("PURESOUND_VI_FRAME_LIBRARY", str(native_library))
    model = load_model(model_id, provider="cpu")
    native = model.open_stream()
    assert native.native_vi_pcm_enabled
    # Put 511 samples in the analysis buffer before sending a full hop. The
    # oldest dry sample is then farther back than it is on the 160-sample grid.
    pcm_sizes = [160, 160, 160, 31, *([160] * 8)]
    sizes = [*pcm_sizes, 6701, 17]
    samples = np.random.default_rng(62).normal(0, 0.1, sum(sizes)).astype(np.float32)
    samples[[1, 512, 1700]] = [np.nan, np.inf, -np.inf]
    for index, size in enumerate(sizes):
        start = native.received
        packet = samples[start:start + size]
        np.testing.assert_allclose(native.process_samples(packet), portable.process_samples(packet),
                                   atol=2e-6, rtol=2e-5)
        assert native.native_vi_pcm_enabled == (index < len(pcm_sizes))
    assert native.frame_block_hops > 0
    np.testing.assert_allclose(native.flush(), portable.flush(), atol=2e-6, rtol=2e-5)
    assert native.emitted == portable.emitted == len(samples) + 480
    native.reset()
    assert native.native_vi_pcm_enabled
    assert not model.open_stream({"pcs": True}).native_vi_pcm_enabled


def test_invalid_vi_library_falls_back_without_selecting_it_for_flash(native_library, monkeypatch):
    monkeypatch.setenv("PURESOUND_VI_FRAME_LIBRARY", str(native_library.with_name("missing.dylib")))
    with pytest.warns(RuntimeWarning, match="Could not load native VI frame"):
        default = load_model("voice-isolate-dpcrn-v8", provider="cpu").open_stream()
    flash = load_model("voice-isolate-dpcrn-v8", provider="cpu", variant="flash").open_stream()
    assert not default.native_vi_frame_enabled and not flash.native_vi_frame_enabled


@pytest.mark.parametrize("version", [1, 2, 3])
def test_mamba_frame_matches_portable_hop_schedule_waveform_and_state(native_library, monkeypatch, version):
    model_id = f"noise-suppression-dpcrn-mamba-v{version}"
    portable = load_model(model_id, provider="cpu").open_stream()
    monkeypatch.setenv("PURESOUND_DPCRN_FRAME_LIBRARY", str(native_library))
    model = load_model(model_id, provider="cpu")
    native = model.open_stream()
    assert native.native_mamba_frame_enabled and native.native_pcm_enabled
    assert not native.native_vi_frame_enabled

    clip = ModelZoo.default().path_for("puresound/web/static/samples/noisy-speech.wav")
    audio, _ = sf.read(clip, dtype="float32")
    signal = np.concatenate([audio, np.zeros(997, dtype=np.float32)])
    expected, before = stream_hops(portable, signal)
    actual, after = stream_hops(native, signal)
    assert before == after and after[:5] == [0, 0, 0, 160, 160]
    assert actual.size == signal.size + native.dry_delay and native.dry_delay == 480
    assert native.frame_block_hops == 0 and native.native_pcm_enabled
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-5)
    for name, state in portable.state.items():
        np.testing.assert_allclose(native.state[name], state, atol=8e-4, rtol=6e-4, err_msg=name)
    native.reset()
    assert native.native_pcm_enabled


def test_mamba_pcm_transfers_state_on_large_chunk(native_library, monkeypatch):
    model_id = "noise-suppression-dpcrn-mamba-v3"
    portable = load_model(model_id, provider="cpu").open_stream()
    monkeypatch.setenv("PURESOUND_DPCRN_FRAME_LIBRARY", str(native_library))
    model = load_model(model_id, provider="cpu")
    native = model.open_stream()
    assert native.native_pcm_enabled
    assert not model.open_stream({"pcs": True}).native_pcm_enabled
    assert not load_model(model_id, provider="cpu", variant="flash").open_stream().native_mamba_frame_enabled
    rng = np.random.default_rng(19)
    for size in (160, 160, 160, 159, 160, 160, 6987, 11):
        packet = rng.normal(0, 0.1, size).astype(np.float32)
        np.testing.assert_allclose(native.process_samples(packet), portable.process_samples(packet),
                                   atol=2e-6, rtol=2e-5)
    assert not native.native_pcm_enabled and native.frame_block_hops > 0
    np.testing.assert_allclose(native.flush(), portable.flush(), atol=2e-6, rtol=2e-5)
