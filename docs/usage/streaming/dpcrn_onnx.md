# DPCRN streaming ONNX

Traditional Chinese: [dpcrn_onnx.zh-TW.md](dpcrn_onnx.zh-TW.md)

DPCRN streaming inference uses a per-frame ONNX model. Python (or the portable
SDK) owns audio buffering, the fixed Hann STFT, overlap-add iSTFT and the state
tensors; ONNX Runtime runs one DPCRN feature frame at a time. This is the
deployment path of every released checkpoint -- voice isolation
(`egs/voice_isolate/pretrained_ckpt/streaming/`) and noise suppression
(`egs/noise_suppression/pretrained_ckpt/streaming/`).

DPCRN and DPARN subclass the same `Unet` base, so the encoder/decoder stepping,
state layout, feature/mask/iSTFT front-end, export and manifest are shared
(`puresound/streaming/base.py`). What differs is the bottleneck: DPCRN's intra
path runs over frequency and carries no cross-frame state; the inter path over
time is the only operator whose state persists across frames.

## Export, verify, run

`egs/voice_isolate/scripts/streaming_onnx.py` drives the library for any DPCRN
checkpoint, of either task:

```bash
# export a checkpoint to per-frame ONNX + JSON manifest
uv run python egs/voice_isolate/scripts/streaming_onnx.py export \
    egs/voice_isolate/config/infer_dpcrn.yaml \
    egs/voice_isolate/pretrained_ckpt/dpcrn_curriculum_v1.ckpt /path/to/model.onnx

# offline vs ORT streaming parity (aligned by the latency, edges trimmed)
uv run python egs/voice_isolate/scripts/streaming_onnx.py verify \
    egs/voice_isolate/config/infer_dpcrn.yaml \
    egs/voice_isolate/pretrained_ckpt/dpcrn_curriculum_v1.ckpt \
    egs/voice_isolate/pretrained_ckpt/streaming/dpcrn_curriculum_v1.onnx \
    --input_audio speech.wav

# file-to-file streaming inference, and the streaming real-time factor
uv run python egs/voice_isolate/scripts/streaming_onnx.py infer <onnx> in.wav out.wav
uv run python egs/voice_isolate/scripts/streaming_onnx.py benchmark <onnx> --seconds 10
```

| Subcommand | Flags worth knowing |
| --- | --- |
| `export` | `--manifest_path` (default: beside the ONNX), `--opset`, `--dry-blend` (default 0.9, the voice-isolation release setting), `--onset-guard` with `--guard-t-arm`, `--guard-t-forget`, `--guard-tau-dn`, `--guard-margin-db` |
| `verify` | `--input_audio` (default: synthetic noise), `--seconds`, `--trim`, `--provider`, `--no-onset-guard` |
| `infer` | `--manifest_path`, `--provider`, `--no-onset-guard` |
| `benchmark` | `--seconds`, `--provider` |

**Noise-suppression checkpoints are exported at `--dry-blend 1.0`**, the
operating point their records were scored at; the default 0.9 would ship a
system the gate never measured:

```bash
uv run python egs/voice_isolate/scripts/streaming_onnx.py export \
    egs/noise_suppression/config/infer_dpcrn.yaml \
    egs/noise_suppression/pretrained_ckpt/dpcrn_mamba_v2.ckpt \
    /path/to/dpcrn_mamba_v2.onnx --dry-blend 1.0
```

Judge a new export on real speech (`verify --input_audio`). The default
white-noise probe is a stress signal: its parity figure tracks how aggressively a
version modulates its mask, not whether the streaming graph is correct.

## Frame blocks for files and large chunks

Ship the original `.onnx`, its JSON manifest and the sibling `.block.onnx`
together. On the CPU, the repository runtime and Python SDK use the companion
once the model has completed startup and the input already covers a whole block.
VI v8, curriculum-v1 and curriculum-v2 use 32 hops. NS Mamba v1, v2 and v3 use
16 hops. The NS graphs batch the projections and depthwise convolution and
advance the Mamba state in time order. Both graph sizes carry the primary
graph's state ports. The runtime verifies the graph hashes and ports and falls
back to the frame graph if the companion is unavailable or incompatible.

The first output call, analysis window and look-ahead stay the same. A stream
that sends one 160-sample hop every 10 ms continues to run one frame at a time.
The block path serves audio already supplied in a file or a large chunk. On the
repository runtime, an explicitly enabled NS native SSM session takes precedence.
`flash` variants use their own per-frame graphs.

```bash
uv run puresound infer noise-suppression-dpcrn-mamba-v3 \
    --input audio=input.wav --provider cpu --output audio=output.wav
```

Set `PURESOUND_ORT_FRAME_BLOCK=off` before loading the Python runtime or SDK to
compare with per-frame execution. The repository's inference metadata includes
`frame_block_hops` when a block ran. The [Python SDK](../../../sdk/python/README.md)
reports the count directly. The [Web SDK](../../../sdk/web/README.md) opts in by
passing `frameBlock` with the companion URL or bytes.

For compatible custom checkpoints, add `--optimization portable --frame-block-hops 16`
to `egs/voice_isolate/scripts/streaming_onnx.py export`. Use `32` to match the
released VI companions. The exporter compares spectra, recurrent state and
cached tensors against the frame graph before publishing the companion. This
option requires a fixed-batch FP32 graph with look-ahead and no auxiliary or
deep-filter outputs.

### Apple M4 measurements

These warmed file measurements include waveform processing and flush. The
frame graph used one ORT thread and the block graph up to four. VI used 18 s
and five timed runs. NS used 20 s and four timed runs, alternating backend order.

| FP32 model | Frames per block | Median speedup vs frame graph |
|---|---:|---:|
| VI v8 | 32 | 2.32× |
| VI curriculum-v1 | 32 | 2.42× |
| VI curriculum-v2 | 32 | 2.42× |
| NS Mamba v1 | 16 | 2.03× |
| NS Mamba v2 | 16 | 2.10× |
| NS Mamba v3 | 16 | 1.83× |

## Apple Silicon single-hop DPCRN

The repository runtime can load one library for the released FP32 VI models and
NS DPCRN-Mamba v1–v3 on macOS 14 or newer. Build it, set the library path, and
start a CPU stream with `load_model(..., provider="cpu").open_stream()`.

```bash
uv run python -m puresound.streaming.native.build --dpcrn-frame --output build/libpuresound_dpcrn.dylib
export PURESOUND_DPCRN_FRAME_LIBRARY="$PWD/build/libpuresound_dpcrn.dylib"
```

Existing VI deployments can still use `--vi-frame`, `PURESOUND_VI_FRAME_LIBRARY`,
and `benchmark_vi_realtime.py`. For NS, a successfully loaded native SSM session
takes precedence when `PURESOUND_ORT_SSM_LIBRARY` is set. Unset it to select the
full-frame path.

The three NS models and VI curriculum-v2 can run STFT, model and overlap-add in
one native call on chunks of up to 160 samples. Both tasks share the CNN, intra
LSTM, FFT and stream state. The NS kernel fuses Mamba projections, depthwise
convolution, and FP32 state update and readout. PCS, onset guard, and larger
chunks use the spectral path. Standard ONNX handles fallback and remains the
single-hop path in the standalone Python and Web SDKs.

The following commands compare the full frame with the existing native SSM and
standard ONNX at 10 ms intervals.

```bash
uv run python -m puresound.streaming.native.build --output build/libpuresound_ssm.dylib
uv run python model_zoo/benchmark_dpcrn_realtime.py --task noise_suppression \
    --library build/libpuresound_dpcrn.dylib --reference-library build/libpuresound_ssm.dylib \
    --repeats 3 --seconds 12
```

### PyTorch, ONNX, and native results for NS and VI

On Apple M4 with PyTorch 2.14.0 and ONNX Runtime 1.26.0, each model ran three
six-second rounds. The benchmark released
160 mono FP32 samples at 16 kHz every 10 ms. All backends for a model used the
same audio and release settings, with rotated backend order. Timings include
STFT, model, overlap-add, and post-processing. They exclude model loading,
flush, the wait before each release, and the first 40 hops of each round.
Each model and backend had 1,680 timed hops.

- **PyTorch** runs the eager FP32 frame model from the same checkpoint through
  the same audio streaming loop as ONNX.
- **Standard ONNX** runs the released FP32 frame graph. Both PyTorch and ONNX
  use one intra-op thread.
- **Native** uses the Apple Silicon DPCRN frame library. All three NS models
  and VI curriculum-v2 use native PCM. VI v8 and curriculum-v1 use the native
  spectral operator.

The native waveform must match standard ONNX within `atol=2e-6` and
`rtol=2e-5`. The benchmark reports the PyTorch waveform's maximum error and
the number of samples outside that tolerance.

Latency columns show median / P99 in ms.

| Model | PyTorch | Standard ONNX | Native | Native vs PyTorch | Native vs ONNX |
|---|---:|---:|---:|---:|---: |
| NS Mamba v1 | 4.61 / 9.46 | 3.51 / 5.22 | 1.00 / 1.99 | 4.61× | 3.51× |
| NS Mamba v2 | 5.03 / 7.62 | 2.71 / 4.65 | 1.11 / 1.93 | 4.54× | 2.44× |
| NS Mamba v3 | 5.58 / 9.11 | 3.42 / 5.57 | 1.51 / 2.78 | 3.70× | 2.27× |
| VI v8 | 4.61 / 7.30 | 2.50 / 4.28 | 1.41 / 2.78 | 3.26× | 1.77× |
| VI curriculum-v1 | 4.21 / 7.33 | 2.99 / 4.18 | 1.57 / 2.48 | 2.68× | 1.90× |
| VI curriculum-v2 | 5.24 / 8.99 | 3.00 / 4.78 | 1.20 / 2.80 | 4.36× | 2.50× |

All paths emitted their first hop at packet four and kept 480 samples of
look-ahead. Every native output matched ONNX within tolerance, with a maximum
absolute error of `2.98e-7`. The VI v8 PyTorch waveform differed from ONNX by
up to `1.03e-5`, with 154 of 96,480 output samples per round (including flush)
outside tolerance. The other five PyTorch outputs passed the tolerance check.

```bash
for dpcrn_task in noise_suppression voice_isolation; do
    uv run python model_zoo/benchmark_dpcrn_realtime.py --task "$dpcrn_task" \
        --library build/libpuresound_dpcrn.dylib --pytorch --repeats 3 --seconds 6
done
```

### INT8 live streaming comparison

This run compared the released Model Zoo `flash` dynamic INT8 ONNX graph with
standard FP32 ONNX and native FP32. It used an Apple M4 with ONNX Runtime 1.26.0,
releasing 160 samples every 10 ms. Each model used the same audio across three
six-second rounds with rotated backend order, yielding 1,680 timed hops per
backend after warm-up. Both ONNX graphs used one intra-op thread.

Latency columns show median / P99 in ms. Speedups use the median.

| Model | Standard FP32 ONNX | `flash` INT8 ONNX | Native FP32 | Native vs INT8 |
|---|---:|---:|---:|---:|
| NS Mamba v1 | 2.60 / 4.55 | 2.71 / 4.91 | 1.08 / 1.94 | 2.51× |
| NS Mamba v2 | 2.66 / 4.66 | 2.76 / 4.88 | 0.98 / 1.92 | 2.80× |
| NS Mamba v3 | 3.75 / 5.60 | 3.61 / 5.72 | 1.38 / 2.75 | 2.62× |
| VI v8 | 2.81 / 4.05 | 2.35 / 4.35 | 1.29 / 2.43 | 1.82× |
| VI curriculum-v1 | 2.12 / 3.88 | 2.35 / 4.47 | 1.42 / 2.43 | 1.66× |
| VI curriculum-v2 | 3.23 / 5.68 | 3.19 / 5.32 | 1.19 / 2.66 | 2.67× |

All paths emitted their first hop at packet four with 480 samples of
look-ahead. The maximum absolute waveform error of each INT8 model versus
standard FP32 ONNX ranged from `2.12e-3` to `1.28e-2`.

```bash
for dpcrn_task in noise_suppression voice_isolation; do
    uv run python model_zoo/benchmark_dpcrn_realtime.py --task "$dpcrn_task" \
        --library build/libpuresound_dpcrn.dylib --int8 --repeats 3 --seconds 6
done
```

### NS single-hop measurements

The Apple M4 run used ONNX Runtime 1.26.0 and three 12-second rounds, with 160
samples per 10 ms release and rotated backend order. After excluding startup
and the first 40 hops of each round, each model and backend had 3,480 timed
hops. The latency columns compare the original native SSM with native PCM.

| NS model | Median ms | Speedup vs native SSM | Speedup vs standard ONNX | P99 ms |
|---|---:|---:|---:|---: |
| Mamba v1 | 2.22 → 0.92 | 2.42× | 2.89× | 4.07 → 1.89 |
| Mamba v2 | 2.42 → 1.05 | 2.31× | 2.68× | 4.16 → 1.95 |
| Mamba v3 | 3.22 → 1.43 | 2.25× | 2.46× | 5.04 → 2.71 |

Per-round median speedups over native SSM ranged from 1.50–2.59× for v1,
2.23–2.63× for v2 and 1.94–2.39× for v3.
All paths emitted their first hop at packet four with 480 samples of look-ahead.
The maximum absolute waveform error versus either reference was `1.79e-7`.

A second v3 campaign rotated native SSM, native PCM, and an alternate worker
handoff across three more 12-second rounds. The selected PCM path ran 2.34×
faster than native SSM at the median, with per-round speedups of 2.20–2.40×.
P99 fell from 4.97 to 2.81 ms. The alternate handoff let the caller claim work
the helper had yet to start and recorded a P99 of 2.76 ms. The runtime retains
the original handoff.

### Prior VI measurements

At a 10 ms cadence, the selected curriculum-v2 pipeline measured 1.67–1.80×
median speedup versus portable ONNX across two Apple M4 campaigns. Compared with
its previous native PCM version, P99 moved from 3.01/3.15 ms to 3.06/3.21 ms
across 5,920 measured hops per path.
The later FP32 in-place recurrent GEMV trial stayed within waveform tolerance,
with a maximum absolute difference of `1.19e-7` against the selected runtime
across 9,840 measured hops per path. The runtime retains its original recurrent
GEMV implementation.

## CPU optimization for DPCRN and DPCRN-Mamba

`export --optimization portable` fixes batch size to one and keeps the recurrent
blocks in frequency-major layout, using standard ONNX operators. `cpu` also
exports a sibling `model.native.onnx` with a fused FP32 Mamba state-update/readout
operator. Both reuse the checkpoint and state ports and add no buffering delay.
The portable path supports an intra LSTM with either a one-layer inter LSTM,
Mamba, or Mamba-context. The inter LSTM advances all frequency positions together
with one combined input/hidden projection and standard ONNX gate operations;
the intra frequency LSTM retains its trained bidirectional recurrence.
The native companion option requires a Mamba inter path.

Build the optional library on Linux or macOS, then export:

```bash
uv run python -m puresound.streaming.native.build \
    --output /path/to/libpuresound_ssm.so
uv run python egs/voice_isolate/scripts/streaming_onnx.py export \
    egs/noise_suppression/config/infer_dpcrn_mamba_wide.yaml \
    egs/noise_suppression/pretrained_ckpt/dpcrn_mamba_v3.ckpt \
    /path/to/v3.onnx --dry-blend 1.0 --optimization cpu \
    --native-library /path/to/libpuresound_ssm.so
uv run python egs/voice_isolate/scripts/streaming_onnx.py benchmark \
    /path/to/v3.onnx --provider cpu --native-ssm required \
    --native-library /path/to/libpuresound_ssm.so \
    --input_audio puresound/web/static/samples/noisy-speech.wav \
    --warmup 2 --repeats 3
```

The build requires a C++17 compiler (`CXX`, else `g++` on Linux and `clang++`
on macOS) and performs no downloads. On x86-64 it is compiled for the baseline
ISA and picks its AVX2 or AVX-512 kernel when loaded, so one build runs on any
x86-64 Linux host with a compatible C library. On arm64 (Apple Silicon, or
aarch64 Linux) NEON is the baseline; on an Apple M4 the native companion took
7-11% less time end to end than the portable graph for NS v1-v3. Rebuilding replaces the file atomically, so running sessions keep the
copy they loaded.
Only the fused kernel uses reassociated FP32 arithmetic, so small numerical
differences are expected. The primary ONNX is portable and needs no compiler or
custom library. Browser/WASM deployments use that primary graph; use the normal
web asset builder to prepare its manifest.

```python
from puresound.streaming import StreamingOrt

runtime = StreamingOrt("/path/to/v3.onnx", provider="cpu",
                       native_library="/path/to/libpuresound_ssm.so",
                       native_ssm="required")
print(runtime.execution_path, runtime.native_ssm_enabled)
```

`native_ssm="auto"` (default) uses the companion for a CPU session with a
specified library. `off` skips this companion, and `required` raises if native
SSM cannot load. The standard ONNX handles fallback when the Apple Silicon
full-frame path is unavailable or disabled.
`PURESOUND_ORT_SSM_LIBRARY` supplies the library to Python facade/web-server
sessions as well. There is no compilation during inference. Deploy the primary
ONNX, its JSON, and its sibling native ONNX together; the manifest records no
machine-specific library path. Optimized CPU manifests recommend one intra-op
thread, overridable with `intra_op_num_threads` or CLI `--threads`.

The benchmark reports the actual selected graph, native status, thread count,
median RTF and repeat values. It measures STFT, model, overlap-add and flush,
excluding session load and warmup. Algorithmic latency remains 52–62 ms for v3.
All six DPCRN streaming model-zoo releases use the portable optimization by
default. The three NS Mamba releases also include native companions. `load_model`
uses the portable graph without a library, and selects native CPU execution when
`PURESOUND_ORT_SSM_LIBRARY` points to a compatible local build.

Re-export and validate the entire catalog, updating its SHA256 values in place:

```bash
uv run python model_zoo/reexport.py --native-library /path/to/libpuresound_ssm.so
uv run python sdk/web/tools/build_assets.py
```

### int8 quantization

`export --quantize int8` (with `--optimization portable` or `cpu`) stores the
LSTM and matrix-product weights as int8 and quantizes their activations at run
time, in both the primary graph and the native companion. Export still validates
the float graph strictly first. It then checks only that the int8 graph is finite
and within a sanity bound, and records the measured error in the manifest's
`quantization` section. That bound does not decide quality: int8 output shifts
with any change to the graph or kernel, so gate every int8 export again.
`--quantize int8-per-channel` gives each output channel of a weight its own scale:
the same operators and size, a finer fit; the wide voice-isolation graph needs
it to stay inside the bound. Every DPCRN model in the catalog ships its int8 graph
as the `flash` variant (`--variant flash`). INT8 speed depends on the CPU and
model. The [live streaming comparison](#int8-live-streaming-comparison) gives
the per-hop results for Apple M4.

## Supported configuration

`validate_streaming_dpcrn_config` checks the recipe before export and raises
`ValueError` on anything outside:

- `dataset.target_sample_rate: 16000`
- `ConvEncDec` encoder with a Hann window, `sr: 16000`, `fmax: 8000`,
  `trainable: False`, `win_length <= fft_length`, `hop_length > 0`
- `features.feats_type: complex`, `drop_stft_first_bin: True`,
  `trainable: False`, no `include_specaug`
- `DPCRN` backbone with `input_dim == fft_length // 2`, `norm_type` one of `cLN` /
  `iLN` / `bN2d`, `skip_conv: False`, and `stride_t: 1` and `dilation_t: 1` on
  every down layer. `bN2d` is allowed because `BatchNorm2d` in `eval()` applies
  fixed running statistics per (frequency, time) location, so it carries no
  cross-frame state.

The frame model also requires a complex mask. It supports the inter path as an
LSTM or as a Mamba block (`inter_type: mamba` or `mamba_context`), perceptual
banding of the bottleneck, attention intra paths, and the deep-filter residual
head. It refuses `inter_type: lstm+mamba`, whose parallel branch needs state
ports the manifest layout does not have, rather than export the LSTM branch
alone.

Two conditions only warn: a non-zero `delay` (look-ahead, supported -- see below)
and `transpose_delay: True`, which makes the decoder use future frames and breaks
streaming parity. Keep `transpose_delay: False`.

## Look-ahead: how future-buffering works

**Causal (`delay=[0,0,0]`)**: the per-frame graph matches the offline model with
**zero** added latency -- no state beyond the down/up conv caches and the inter
path's state.

**Look-ahead (`delay > 0` on some down layers, e.g. `[1,1,1]`)**: offline DPCRN
lets each down layer see `delay[i]` future frames through right-padding. A causal
per-frame model cannot look forward, so it **delays its own output** by the same
number of frames and keeps what the offline path saw "in the future" as extra
state. The streamed output is the offline result, delayed.

Three extra pieces of state realise this, on `DpcrnStreamingState`, beside the
causal `down_caches` / `up_caches` / `h_states` / `c_states`:

- **`skip_caches`** -- one FIFO per U-Net skip connection that needs it. Down
  layer `k`'s cumulative look-ahead is `cum[k] = sum(delay[:k+1])`, and the main
  path ends up delayed by `D = cum[-1]` frames. A skip from layer `k` is only
  delayed by `cum[k]` where it branches off, so it passes through an extra
  `D - cum[k]`-frame FIFO before it meets the main path; otherwise the two would
  refer to different offline frames. Layers where `D - cum[k] == 0` need none
  (`skip_delay_layers` lists the ones that do).
- **`noisy_cache`** -- a `D`-frame delay line for the noisy spectrum the mask is
  applied to, so the mask (which emerges `D` frames late) and the spectrum it
  multiplies refer to the same frame.
- **`counter`** -- a frame index that gates the inter-path state during the first
  `D` frames (`warmup_frames = D`). The causal down path's first `D` output frames
  are start-up transients with no offline equivalent, so the model zeros the next
  inter state until the pipeline has flushed them; without the gate the first real
  update would start from a contaminated state and corrupt the whole stream.

With the deep-filter residual head, a `df_cache` holds the most recent frames of
the aligned noisy low band the filter reads.

The algorithmic latency is `model.streaming_delay` (equal to
`model.bottleneck_delay`) frames, recorded in the manifest as
`streaming_delay_frames`: 3 frames, 30 ms at hop 160, for the released `[1,1,1]`
look-ahead. **Any offline-versus-streaming comparison must realign by that many
frames and trim both ends**, or the latency reads as error; `verify` does both.
`test/streaming/test_dpcrn_streaming.py` holds the parity tests for the causal,
look-ahead, Mamba, banded, attention and deep-filter variants.

That figure is the look-ahead the graph adds. A sample also waits for the
analysis window around it before its hop is emitted, so the frame runtime's
input-to-output delay runs from look-ahead + window − hop to look-ahead + window:
52–62 ms for the released geometry (30 ms look-ahead, 32 ms window, 10 ms hop).
Budget a device against the upper figure.

## The ORT runtime

`StreamingDpcrnOrt` is the shared `puresound.streaming.StreamingOrt`: the runtime
is manifest-driven (`processor: stft_frame_ort`, every state tensor read back by
name), so one class serves both backbones and every inter-path type.

```python
from puresound.streaming import StreamingOrt

runtime = StreamingOrt("model.onnx", provider="auto")   # manifest: model.json beside it
runtime.reset()
out = runtime.process_samples(chunk)      # any chunk size
tail = runtime.flush()
```

- **`reset(batch_size=1)`** zero-fills every state tensor from
  `manifest["state_shapes"]` and clears the input buffer and the overlap-add
  accumulators. Waveform streaming supports batch size 1 only.
- **`process_samples(samples)`** appends to the input buffer and, while a full
  window is available, takes an STFT frame, runs it with the state through the
  session, stores the new state, iSTFTs the frame and overlap-adds it, emitting
  one `hop_length` chunk per frame. Arbitrary chunk sizes give the same output as
  one call. A non-finite input sample is read as silence: the state is recurrent,
  so one NaN would otherwise corrupt every later sample until `reset`.
- **`flush()`** feeds zero frames until the graph's look-ahead has drained, so
  the stream ends with exactly `input length + streaming_delay_frames *
  hop_length` samples: the whole input, that many samples late. The partially
  covered overlap-add remainder past it maps to padding and is dropped.
- `provider` is `auto` (CUDA, then CPU), `cpu`, `cuda`, `coreml`, or `mps` (an
  alias for CoreML). `auto` skips CoreML: a frame graph runs one hop per call,
  and on an Apple M4 every catalog DPCRN ran 1.7-4.7x slower under CoreML than on
  one CPU thread. Ask for `coreml` explicitly to use it anyway.

## Post-graph stages the runtime applies

The traced graph contains the model and nothing after it. Two stages that shape
the deployed output are therefore **recorded in the manifest and applied by the
runtime**, so a deployment that runs the graph runs the system that was
evaluated. An absent key means the stage is off.

### `recommended_inference`: the dry blend

```json
"recommended_inference": {
  "dry_blend": 0.9,
  "suppression_ceiling_db": -20.0,
  "note": "out = 0.9*enhanced + 0.1*input, with the input latency-aligned ..."
}
```

`out = dry_blend * enhanced + (1 - dry_blend) * input`, with the input delayed by
`streaming_delay_frames` so both refer to the same frame. It adds no latency, and
it caps attenuation at `20*log10(1 - dry_blend)` -- -20 dB at 0.9 -- so a residual
reported near that figure is measuring the blend, not the model.
`StreamingOrt(..., postprocess_overrides={...})` changes it per request.

### `onset_guard`: protect the first second of a talker

```json
"onset_guard": {
  "t_arm_s": 1.0, "t_forget_s": 5.0, "tau_up_s": 0.05, "tau_dn_s": 2.0,
  "margin_db": 8.0, "floor_win_s": 2.0, "floor_rise_db_per_s": 3.0,
  "init_s": 0.2, "hangover_s": 0.2, "min_run_s": 0.1, "snap": 0.001,
  "note": "out = input, bit for bit, until a talker has been heard for 1 s ..."
}
```

Written by `export --onset-guard`. The streaming state treats whoever it heard
last as the foreground, so the first second of the first talker -- and of the next
near talker after a pause -- can be attenuated as a foreground change. Until a
talker has been heard for `t_arm_s` of sustained speech (`margin_db` above a
tracked noise floor), the output is `g*input + (1 - g)*enhanced` with `g = 1`,
the input bit for bit; then it releases toward the model with time constant
`tau_dn_s`, and `t_forget_s` of quiet re-arms it for the next onset. It trades
suppression depth in the first second for fewer deleted words; where to sit on
that trade is a product choice (`puresound/system/onset_guard.py`).

At runtime it costs, per hop, one frame energy, a running-minimum floor and one
first-order integrator step: no FFT, no model state, nothing learned.

**The one-hop lag rule.** Frame energy spans two hops, so the guard's frame `t` is
decided once input hop `t + 1` has arrived, and output hop `m` needs the gain of
input frame `m - streaming_delay_frames`. When output hop `m` is emitted the
runtime has received `m*hop_length + win_length` samples, so the gain applied is
the exact one the offline guard computes, with no added latency, whenever

```
streaming_delay_frames + win_length//hop_length - 2 >= 0
```

which the runtime exposes as `runtime.onset_guard_lookahead_hops`. At the 512/160
geometry this holds for both look-ahead and causal exports -- the analysis window
alone covers the lag. A window shorter than two hops on a zero-latency graph is
refused with `ValueError` rather than served a gain from the wrong frame.

The guard is applied **after** the dry blend, because it has to be able to
restore the whole input rather than `1 - dry_blend` of it -- the order
`SISO.forward` uses offline. A request can refuse a recorded guard
(`StreamingOrt(..., onset_guard_overrides={"enabled": False})`, or
`--no-onset-guard` on `infer` / `verify`) or replace individual knobs. `verify`
applies the same guard to its offline reference, so its parity figure stays the
graph's own.

## Auxiliary heads

A backbone with `vad_head` and/or `background_vad_head` exports them as side
outputs (`vad_logit`, `background_vad_logit`), listed in the manifest under
`extra_output_names`; each head adds its own state ports. Enabling them does not
change the audio. The logits describe the bottleneck frame they were computed
from, which **leads** the emitted audio by `streaming_delay_frames`; a consumer
aligning them to the output has to account for that. `StreamingOrt(...,
collect_extras=True)` keeps them, and `drain_extras()` returns and clears them so
a long stream stays bounded. The recipe
`egs/voice_isolate/config/infer_dpcrn_heads.yaml` loads a checkpoint with these
heads.

`dist_head` is deliberately not exported: it is utterance-pooled and has no
per-frame meaning. It stays a training-only auxiliary.

## Library API

```python
from puresound.streaming import (
    StreamingDpcrnOrt,              # the shared ORT runtime
    export_streaming_dpcrn_onnx,    # config + ckpt -> onnx + manifest
    load_streaming_dpcrn_model,     # torch per-frame model (StreamingDpcrnFrameModel)
    validate_streaming_dpcrn_config,
)
```

`export_streaming_dpcrn_onnx(config, ckpt, onnx, manifest=None, opset_version=17,
postprocess=IDENTITY, onset_guard=None)` traces the frame model with the
TorchScript exporter, checks the ONNX output (and each side output) against the
PyTorch frame model, and writes the manifest: sample rate, FFT/window/hop, input,
output and state names, state shapes, `streaming_delay_frames`,
`extra_output_names`, preferred providers, and the post-graph sections above.

## Portable SDK

A deployment that only needs inference uses the standalone SDK in
[`sdk/python`](../../../sdk/python/README.md), which depends only on NumPy and
ONNX Runtime and loads these exports directly (`processor: stft_frame_ort`):

```python
from puresound_streaming import PureSoundStreamingRuntime

runtime = PureSoundStreamingRuntime("model.onnx", "model.json", provider="auto")
enhanced = runtime.process_samples(audio_float32)
tail = runtime.flush()
```

It carries a NumPy transcription of the dry blend and the onset guard;
`test/streaming/test_sdk_runtime.py` pins it bit-identical to the library
runtime.

## Notes

- The ONNX model is feature-frame only; audio STFT and iSTFT are intentionally
  outside the graph.
- The runtime supports waveform streaming with batch size 1.
