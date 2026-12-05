# PureSound

[License: Apache-2.0](LICENSE)

Traditional Chinese: [README.zh-TW.md](README.zh-TW.md)

PureSound is a PyTorch toolkit for single-channel speech enhancement: training
recipes with on-the-fly data synthesis, a benchmark gate, streaming ONNX export,
and a model zoo you can run from the command line, a local web UI or a small
standalone Python runtime.

## Released models

Listed in [`model_zoo/catalog.yaml`](model_zoo/catalog.yaml). Every model takes
16 kHz mono audio; input is converted when needed.

| task | model id | role | use it for |
| --- | --- | --- | --- |
| Voice isolation | `voice-isolate-dpcrn-curriculum-v1` | default | keeps the talker near the microphone and suppresses distant talkers and noise; strongest on the capture hardware it was tuned for |
| Voice isolation | `voice-isolate-dpcrn-curriculum-v2` | candidate | a wider curriculum model: lower WER and deeper distant-talker suppression than v1, at 1.4x the CPU |
| Voice isolation | `voice-isolate-dpcrn-v8` | candidate | the conservative choice when the capture hardware is unknown |
| Noise suppression | `noise-suppression-dpcrn-mamba-v3` | candidate | wider streaming model with higher PESQ, STOI and DNSMOS; word-deletion gates remain unresolved |
| Noise suppression | `noise-suppression-dpcrn-mamba-v2` | default | streaming noise suppression, balanced quality and CPU cost |
| Noise suppression | `noise-suppression-dpcrn-mamba-v1` | candidate | the same model without its final quality fine-tune; deletes fewer words on clean read speech |
| Speaker verification | `speaker-verification-ps-spk-v1-1` | default | 192-dimensional speaker embeddings |
| Speaker verification | `speaker-verification-ps-spk-v1` | alternative | the earlier embedding release |

What each version was judged on is in the recipe's checkpoint notes:
[voice isolation](egs/voice_isolate/pretrained_ckpt/README.md),
[noise suppression](egs/noise_suppression/pretrained_ckpt/README.md),
[speaker embedding](egs/speaker_embedding/README.md).

## Install

Python 3.12 or newer; [uv](https://docs.astral.sh/uv/) is the recommended setup.
Choose one ONNX Runtime backend:

```bash
git clone <project-url>
cd PureSound

# CPU ONNX Runtime (CoreML on macOS)
uv sync --locked --group dev --extra cpu

# NVIDIA CUDA ONNX Runtime
uv sync --locked --group dev --extra cuda
```

The `cpu` and `cuda` extras cannot be installed together, and the `asr` extra
(local Whisper for the WER stage) cannot be combined with `cuda`.

With pip instead:

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

## Quick start

List the released models and the ONNX Runtime providers available here:

```bash
uv run puresound models list
uv run puresound providers
```

Run a model on a file:

```bash
uv run puresound infer voice-isolate-dpcrn-curriculum-v1 \
  --input audio=input.wav --output audio=output.wav --provider auto

uv run puresound infer speaker-verification-ps-spk-v1-1 \
  --input enrollment=enrollment.wav --input test=test.wav
```

The speaker-verification call prints the cosine similarity and the verdict.

Measure streaming models one manifest hop per call (usually 160 samples / 10 ms).
The benchmark warms up 50 hops, then records each call without real-time sleeps.
It reports mean RTF, p95/p99 latency, calls over the hop budget and cold start.
The JSON record includes hashes for the model, manifest, input and benchmark code
so results can be reproduced and compared across CI runs:

```bash
uv run puresound models benchmark
```

On Apple Silicon, pass the optional native frame library to compare it with the
portable ONNX path:

```bash
uv run puresound models benchmark \
  --native-frame-library build/libpuresound_dpcrn.dylib
```

Start the local web UI at <http://127.0.0.1:7860>:

```bash
uv run puresound web
```

It has no authentication; do not expose it to an untrusted network.

To embed a released model in another project without installing PureSound, use
the standalone runtime in [`sdk/python`](sdk/python/README.md): it needs only
NumPy, ONNX Runtime, the ONNX file and its JSON manifest.

## Apple Silicon (M-series Macs)

PureSound runs on M1–M4 Macs as arm64 code, without Rosetta. The `cpu` extra
installs the arm64 ONNX Runtime, which also includes CoreML:

```bash
uv sync --locked --group dev --extra cpu
uv run puresound providers   # lists CoreMLExecutionProvider and CPUExecutionProvider
```

With `--provider auto`, each model gets the faster backend. The streaming models
(voice isolation, noise suppression) run on the CPU, because CoreML's per-call
overhead outweighs a 10 ms frame: on an M4 every DPCRN ran 1.7–4.7× slower
under CoreML. Speaker verification runs on CoreML. Ask for one explicitly with
`--provider cpu` or `--provider coreml` (`mps` is an alias for CoreML).

**What "native engine" means.** By default every model runs through ONNX
Runtime. ONNX Runtime is a general-purpose engine that reads a model's `.onnx`
file and runs it on any platform. That generality costs time on every call,
and a live stream makes a call every 10 ms. The native engine is an optional
alternative for Apple Silicon: a small C++ library that you compile on your own
Mac. It does the same computation for each hop (the 10 ms of audio a stream
advances per call) with kernels written for these models and Apple's Accelerate
framework.

- **No separate model:** it reads the weights from the same `.onnx` file and
  checks the file's hash.
- **Same output:** its waveform matches ONNX Runtime within the parity
  tolerance. On an M4 the largest difference was 3×10⁻⁷.
- **Faster:** on an M4 it handled a hop 1.8–3.5× faster than ONNX Runtime.
- **Optional:** without it, everything below still runs on the portable ONNX
  graph.

It needs macOS 14 or newer and the Xcode command line tools
(`xcode-select --install`). Build it once, then point PureSound at it:

```bash
uv run python -m puresound.streaming.native.build --dpcrn-frame \
  --output build/libpuresound_dpcrn.dylib
export PURESOUND_DPCRN_FRAME_LIBRARY="$PWD/build/libpuresound_dpcrn.dylib"
```

It covers the default (float) variants of the released voice-isolation models
and of noise suppression v1–v3; `flash` (int8) artifacts always use ONNX
Runtime. Feed a stream one hop at a time:

```python
import numpy as np
import soundfile as sf
from puresound.inference import load_model

runtime = load_model("voice-isolate-dpcrn-curriculum-v1", provider="cpu")
stream = runtime.open_stream()
audio, rate = sf.read("input.wav", dtype="float32")
hop = runtime.hop_length  # 160 samples = 10 ms at 16 kHz
chunks = [stream.process_samples(audio[i:i + hop]) for i in range(0, len(audio), hop)]
chunks.append(stream.flush())
sf.write("output.wav", np.concatenate(chunks), rate)
print("native engine:", stream.native_vi_frame_enabled or stream.native_mamba_frame_enabled)
```

Without the variable, or on a Mac it cannot load on, the same code runs the
portable ONNX graph. `puresound infer` on a whole file already batches frames,
so it gains little from the native engine.

The native engine splits each hop over two cores. Whether the `flash` (int8)
variant pays off depends on the chip. On an M4, ONNX Runtime runs float matrix
products on its matrix unit (SME), so flash is no faster than the default
variant; on GitHub's M1 runners it has measured faster. Measure on your own Mac
and compare the `stream` rows:

```bash
uv run puresound models benchmark \
  --native-frame-library build/libpuresound_dpcrn.dylib
```

The [DPCRN streaming notes](docs/usage/streaming/dpcrn_onnx.md#apple-silicon-single-hop-dpcrn)
have the measurements and the fused NS path.

## Train a model

Each recipe under `egs/` is run from its own directory, because a recipe's data
and output paths are relative to it. Point the metafile and folder paths in the
recipe at your data first.

```bash
cd egs/voice_isolate
uv run python main.py config/train_dpcrn.yaml --training
```

| task | recipe |
| --- | --- |
| Noise suppression | [egs/noise_suppression](egs/noise_suppression/README.md) |
| Voice isolation | [egs/voice_isolate](egs/voice_isolate/README.md) |
| Speaker embedding | [egs/speaker_embedding](egs/speaker_embedding/README.md) |
| Target speaker extraction (frozen legacy) | [egs/target_speaker_extraction](egs/target_speaker_extraction/README.md) |
| RIR bank generation | [egs/rir_generation](egs/rir_generation/README.md) |

## Documentation

[docs/index.md](docs/index.md) is the entry point, in three parts:

- [Architecture](docs/architecture/index.md) — how the packages fit together and
  how data flows from corpus to deployment
- [Algorithms](docs/index.md#algorithms) — what each model, loss, synthesis stage
  and metric computes
- [Usage](docs/index.md#usage) — preparing data, training, evaluating, exporting
  and deploying

Where a new file belongs: [docs/repository_layout.md](docs/repository_layout.md).

## Development

```bash
uv run python test/run_repo_checks.py --suite standard   # everyday
uv run python test/run_repo_checks.py                    # full suite, before a release
./build_puresound.sh                                     # build the package
```

```text
puresound/   the library
egs/         recipe drivers, configs, released checkpoints
docs/        documentation
model_zoo/   released-model catalog
sdk/python/  standalone streaming runtime
test/        tests and public fixtures
```

## License

Original PureSound code, SDKs, configuration files, documentation, and models
trained by Milo Wu or PureSound contributors are licensed under [Apache-2.0](LICENSE),
including the model zoo's checkpoints and ONNX exports. Others may use, modify,
use commercially, and redistribute these models under the license's terms.
See [NOTICE](NOTICE) for the scope and exclusions. Third-party material, including
third-party models, retains its own license. Datasets and audio recordings are
excluded unless explicitly licensed otherwise; check their individual license and
provenance information before reuse.
