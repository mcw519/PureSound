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

## Running faster on the CPU

Every released model works as it ships: one `.onnx` file that ONNX Runtime
runs one 10 ms hop at a time, on any platform. Four optional speed-ups sit on
top of that. None changes what the model hears or how late it answers:

| Speed-up | What it is | Helps | Where | How to use it |
|---|---|---|---|---|
| [Frame block](#frame-blocks-for-files-and-large-chunks) | a second graph that runs 16–32 hops in one call | whole files, large chunks | any CPU | automatic when the `.block.onnx` ships beside the model |
| [`flash`](#flash-int8-weights) | the same model with int8 weights | live streams on most x86 CPUs | any CPU | `--variant flash` |
| [Native SSM](#native-ssm-noise-suppression) | a compiled kernel for the Mamba layer | noise suppression | Linux, macOS | build a library, set `PURESOUND_ORT_SSM_LIBRARY` |
| [Native frame](#apple-silicon-single-hop-dpcrn) | a compiled library that runs a whole hop | live streams | Apple Silicon, macOS 14+ | build a library, set `PURESOUND_DPCRN_FRAME_LIBRARY` |

To find out what is fastest on a given machine, measure it. The `stream` rows
are live streaming; the `clip` rows are whole files:

```bash
uv run puresound models benchmark
```

### Frame blocks for files and large chunks

When the whole input is already there, as with a file, there is no need to wait
for each hop. The six default (float) DPCRN models ship a second graph,
`<model>.block.onnx`, that runs a block of hops in one call: 32 for voice
isolation, 16 for noise suppression. Its output is the same as running the hops
one by one, up to float rounding. The repository runtime and the Python SDK use it on the CPU as soon
as a full block of input is waiting. Startup, short chunks and the tail still
run hop by hop, so a live stream fed 10 ms at a time is unaffected. If the
companion is missing or does not match the model, the runtime falls back to
the frame graph.

On an Apple M4, one thread, a file ran 1.8–2.4× faster:

| Model | Hops per block | Speed-up |
|---|---:|---:|
| VI v8 / curriculum-v1 / curriculum-v2 | 32 | 2.32× / 2.42× / 2.42× |
| NS Mamba v1 / v2 / v3 | 16 | 2.03× / 2.10× / 1.83× |

- **Deploying:** ship the `.onnx`, its `.json` manifest and the `.block.onnx`
  together. The Web SDK uses the block only when you pass it in (`frameBlock`,
  see the [Web SDK](../../../sdk/web/README.md)).
- **Comparing:** set `PURESOUND_ORT_FRAME_BLOCK=off` before loading a model to
  run every hop separately. The result's metadata reports `frame_block_hops`,
  the number of hops the block ran.
- `flash` variants have no block graph.

### `flash`: int8 weights

Each DPCRN model also ships a `flash` variant: the same model with its LSTM and
matrix weights stored as 8-bit integers. Its output differs from the float
model by a few thousandths, with no measurable change in recognised words. Its
download is 40–50% smaller.

Whether it is faster depends on the CPU:

- **Most x86 CPUs:** faster on a live stream. On GitHub's runners it measured
  5–27% faster, depending on the CPU model.
- **Apple M4:** no faster. ONNX Runtime runs float matrix products on the M4's
  matrix unit, and int8 cannot use it.
- **Whole files:** often slower than the default model, because `flash` has no
  frame block.

### Native SSM (noise suppression)

The noise-suppression models use a Mamba layer. The `.native.onnx` file beside
each one replaces that layer with a single fused operator, supplied by a small
C++ library you build yourself. On an Apple M4 it cut the time by 7–11%. On a
Linux x86 runner a live stream ran about 11% faster. It needs a C++17 compiler
(`g++` on Linux, `clang++` on macOS) and downloads nothing:

```bash
uv run python -m puresound.streaming.native.build --output build/libpuresound_ssm.so
export PURESOUND_ORT_SSM_LIBRARY="$PWD/build/libpuresound_ssm.so"
```

One build runs on any x86-64 Linux host with a compatible C library. It picks
AVX2 or AVX-512 when it loads. On arm64 it uses NEON.

- **Effect on the output:** the fused kernel adds floating-point rounding in a
  different order, so expect tiny numerical differences.
- **Requiring it:** to fail instead of falling back when the library cannot
  load, ask for it explicitly:
  `StreamingOrt(onnx, provider="cpu", native_library=..., native_ssm="required")`.

### Apple Silicon single-hop DPCRN

On Apple Silicon, a live stream can skip ONNX Runtime altogether. This library
runs a whole 10 ms hop of the float VI and NS models in one call. It uses
kernels written for these models and Apple's Accelerate framework, and reads
the weights from the same `.onnx` file. It needs macOS 14 or newer and the
Xcode command line tools:

```bash
uv run python -m puresound.streaming.native.build --dpcrn-frame --output build/libpuresound_dpcrn.dylib
export PURESOUND_DPCRN_FRAME_LIBRARY="$PWD/build/libpuresound_dpcrn.dylib"
```

Then open a stream with `load_model(..., provider="cpu").open_stream()` and feed
it one hop at a time. The [README](../../../README.md#apple-silicon-m-series-macs)
has a full example. Its output matches ONNX Runtime within the parity
tolerance; the largest difference measured was 3×10⁻⁷. It splits each hop over
two cores.

Time per hop on an Apple M4, median in ms, with one thread for ONNX Runtime:

| Model | ONNX, float | ONNX, `flash` | Native frame |
|---|---:|---:|---:|
| NS Mamba v1 | 2.60 | 2.71 | 1.08 |
| NS Mamba v2 | 2.66 | 2.76 | 0.98 |
| NS Mamba v3 | 3.75 | 3.61 | 1.38 |
| VI v8 | 2.81 | 2.35 | 1.29 |
| VI curriculum-v1 | 2.12 | 2.35 | 1.42 |
| VI curriculum-v2 | 3.23 | 3.19 | 1.19 |

Reproduce it with:

```bash
uv run python model_zoo/benchmark_dpcrn_realtime.py --task noise_suppression \
    --library build/libpuresound_dpcrn.dylib --int8 --repeats 3 --seconds 6
```

Use `--task voice_isolation` for the VI rows. Things to know:

- The standalone Python and Web SDKs do not use this library.
- With PCS, the onset guard, or chunks over 160 samples, the library runs only
  the model and Python does the STFT around it.
- `--vi-frame` and `PURESOUND_VI_FRAME_LIBRARY` are older names for the same
  library.

### Which one runs

With several libraries set, a CPU session picks one path:

1. **Native SSM:** if `PURESOUND_ORT_SSM_LIBRARY` is set and the model has a
   `.native.onnx`, i.e. a noise-suppression model. Neither frame blocks nor
   native frame run then. Unset the variable to use native frame for noise
   suppression.
2. **Otherwise the frame graph,** in one of two forms:
   - when `PURESOUND_DPCRN_FRAME_LIBRARY` is set on Apple Silicon, native frame
     for single hops;
   - otherwise ONNX Runtime, one hop at a time.

   In both cases, frame blocks take over whole blocks of waiting input.

`load_model` with no library set always runs the plain `.onnx` (plus frame
blocks), so nothing has to be compiled to use the models.

### Exporting your own checkpoint with these options

The released files were made with these `export` flags. Use them for a
compatible custom checkpoint:

| Flag | Produces |
|---|---|
| `--optimization portable` | the CPU-friendly frame graph (fixed batch of one), standard ONNX operators only |
| `--optimization cpu --native-library <lib>` | the same, plus the `.native.onnx` companion (Mamba models only) |
| `--frame-block-hops 16` (or `32`) | the `.block.onnx` companion (float graphs with look-ahead, no auxiliary or deep-filter outputs) |
| `--quantize int8` / `int8-per-channel` | the `flash` int8 graph; per-channel gives each output channel its own scale, which the wide VI model needs |

```bash
uv run python egs/voice_isolate/scripts/streaming_onnx.py export \
    egs/noise_suppression/config/infer_dpcrn_mamba_wide.yaml \
    egs/noise_suppression/pretrained_ckpt/dpcrn_mamba_v3.ckpt \
    /path/to/v3.onnx --dry-blend 1.0 --optimization cpu \
    --native-library build/libpuresound_ssm.so --frame-block-hops 16
```

Export checks every companion against the frame graph before writing it. For
int8 it only checks that the output stays finite and within a loose bound, and
records the measured error in the manifest. That bound says nothing about
quality, so score an int8 export again before shipping it. To re-export and
re-validate the whole catalog, updating its SHA256 values:

```bash
uv run python model_zoo/reexport.py --native-library build/libpuresound_ssm.so
uv run python sdk/web/tools/build_assets.py
```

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
