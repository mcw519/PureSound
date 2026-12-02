# PureSound Streaming SDK

繁體中文版本：[`README.zh-TW.md`](README.zh-TW.md)

Portable Python runtime for exported PureSound streaming ONNX models.

This package is meant to be copied or installed into another project without
installing the full PureSound training repository. It only needs:

- `numpy`
- `onnxruntime`
- an exported `model.onnx`
- the matching `model.json` manifest

Choose exactly one ONNX Runtime extra:

```bash
python -m pip install "sdk/python[cpu]"   # CPU (includes CoreML on macOS)
python -m pip install "sdk/python[cuda]"  # NVIDIA CUDA 12.x
```

The runtime accepts `auto`, `cpu`, `cuda`, `coreml`, and `mps`. `auto` prefers
CUDA, then CPU. It skips CoreML because the graph runs one frame per call, which
CoreML dispatches more slowly than one CPU thread computes it; request `coreml`
to use it anyway. `mps` is an alias for CoreML because ONNX Runtime does not
have a native MPS execution provider. Confirm the active provider
with `onnxruntime.get_available_providers()`.

On the CPU provider the runtime gives ONNX Runtime the number of intra-op
threads the manifest recommends (`cpu_optimization.intra_op_num_threads`, 1 for
the released graphs), as the `puresound` package does. A frame graph is too small
to split: ONNX Runtime's default of one thread per core runs it more slowly and
keeps every core busy. Pass `intra_op_num_threads=` to choose another number.

## Install From This Folder

```bash
python -m pip install "sdk/python[cpu]"
```

Or copy `puresound_streaming/` into your project.

## Usage

```python
import numpy as np

from puresound_streaming import PureSoundStreamingRuntime

runtime = PureSoundStreamingRuntime("model.onnx", "model.json", provider="auto")

audio = np.zeros(16000, dtype=np.float32)
enhanced = runtime.process_samples(audio)
enhanced = np.concatenate([enhanced, runtime.flush()])
```

For realtime systems that use PCM int16:

```python
out_i16 = runtime.process_int16(input_i16)
tail_i16 = runtime.flush_int16()
```

## Enhance a WAV File

`examples/enhance_wav_file.py` is a runnable offline example (reads a file,
streams it through the runtime, writes the enhanced result). It needs
`soundfile` in addition to the SDK's own deps:

```bash
python examples/enhance_wav_file.py model.onnx input.wav output.wav
python examples/enhance_wav_file.py model.onnx input.wav output.wav \
    --manifest model.json --provider cuda
```

Input must be 16 kHz mono; the SDK does not resample. Its output is verified
byte-identical to the training repo's own ORT inference path
(`puresound.streaming.StreamingDpcrnOrt`) for the DPCRN export.

## CPU file and chunk acceleration

Deploy the model `.onnx`, its `.json` manifest and the sibling `.block.onnx`.
The CPU runtime automatically uses the verified block graph when a full block
is already available after startup. Released FP32 VI models use 32 hops and
NS Mamba models use 16 hops. Smaller chunks keep their single-hop schedule.
Set `PURESOUND_ORT_FRAME_BLOCK=off` before creating the runtime for a per-frame
comparison. An injected session uses the frame path. If companion verification
or loading fails, the SDK falls back to the primary graph.

```python
runtime = PureSoundStreamingRuntime("dpcrn_mamba_v3.onnx", provider="cpu")
output = np.concatenate([runtime.process_samples(samples), runtime.flush()])
print(runtime.frame_block_hops)  # frames handled by the companion since reset
```

Use `samples` as mono 16 kHz float32 PCM. The standalone SDK runs standard ONNX
only. The compiled speed-ups (native SSM, the Apple Silicon native frame) need
the full `puresound` package; the [runtime guide](../../docs/usage/streaming/dpcrn_onnx.md#running-faster-on-the-cpu)
compares them.

## LiveKit Agent Shape

`examples/livekit_frame_processor.py` is a minimal sketch showing the adapter
shape a LiveKit Agent host project can wrap around the runtime:

```python
class PureSoundLiveKitFrameProcessor:
    def __init__(self, onnx_path: str, manifest_path: str | None = None, provider: str = "auto"):
        self.runtime = PureSoundStreamingRuntime(onnx_path, manifest_path, provider=provider)

    def process_pcm16(self, pcm: bytes | memoryview | np.ndarray) -> np.ndarray:
        if isinstance(pcm, np.ndarray):
            samples = pcm.astype(np.int16, copy=False)
        else:
            samples = np.frombuffer(pcm, dtype=np.int16)
        return self.runtime.process_int16(samples)

    def flush_pcm16(self) -> np.ndarray:
        return self.runtime.flush_int16()
```

The SDK intentionally does not import LiveKit. Each host project wires this
adapter into its own `rtc.FrameProcessor` (or equivalent) and converts the
returned int16 PCM back into its own audio frame type.

## Supported Profiles

The current SDK supports the `stft_frame_ort` processor profile, used by both
the DPARN and DPCRN voice-isolate exports (the manifest's `model_type` differs
but the per-frame STFT streaming contract is shared). Future PureSound models
can use the same SDK by exporting a compatible manifest, or by adding another
processor profile. An export with auxiliary-head outputs
(`extra_output_names` in the manifest) runs too; the SDK steps over those
outputs and does not return them.

The public runtime intentionally stays model-neutral:

```python
from puresound_streaming import PureSoundStreamingRuntime
```

Model-specific behavior belongs in processor classes registered by manifest
`processor` name, not in model-specific runtime aliases.

## License

Original SDK code is licensed under [Apache-2.0](LICENSE); see [NOTICE](NOTICE)
for exclusions. PureSound's own trained models, including model zoo checkpoints
and ONNX exports, also use Apache-2.0. Dependencies and third-party models retain
their own licenses.
When copying the SDK into another project, include LICENSE and NOTICE.
