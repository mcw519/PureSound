# PureSound Model Zoo

`catalog.yaml` is the version-controlled registry for the ONNX artifacts that
ship with this repository.  It contains eight logical models and fourteen artifacts;
weights stay in their existing `egs/` directories.  Every artifact has a
processor contract, sidecar (where required), and SHA256 digest.

Use a model from Python, or check the whole catalog against its hashes:

```python
from puresound.inference import ModelZoo, load_model

models = ModelZoo.default().list(task="voice_isolation")
runtime = load_model("voice-isolate-dpcrn-curriculum-v1", provider="auto")
result = runtime.infer({"audio": "input.wav"})
```

```bash
puresound models validate
```

## Files that ship with each model

Every streaming model (voice isolation v8, curriculum-v1, curriculum-v2; noise
suppression v1, v2, v3) comes as a set of files beside each other:

| File | What it is | Needed? |
|---|---|---|
| `<model>.onnx` + `<model>.json` | the model and its manifest (sample rate, state, post-processing) | always |
| `<model>_flash.onnx` + `.json` | the `flash` variant: the same model with int8 weights, 40–50% smaller | only with `--variant flash` |
| `<model>.block.onnx` | runs 16–32 hops per call, about 2× faster on whole files | optional, used automatically |
| `<model>.native.onnx` (noise suppression only) | uses a compiled Mamba kernel | optional, needs a local build |

The plain `.onnx` runs everywhere with no extra library; the rest are speed-ups.
The [runtime guide](../docs/usage/streaming/dpcrn_onnx.md#running-faster-on-the-cpu)
explains when each one helps and how to turn it on. Each companion's filename
and SHA256 are in the manifest's `cpu_optimization` section, and
`puresound models validate` checks them. The two speaker-embedding models are
single files that take any length of audio.

**Which variant is faster depends on the CPU.** `flash` lowered the CPU time on
x86 machines (5–27% on GitHub's runners, depending on the CPU model). It is not
faster on an Apple M4, where ONNX Runtime runs float math on the matrix unit.
Measure on the machine you deploy to:

```bash
puresound models benchmark
```

Each model card has the quality measurements of both variants: the change is a
few thousandths in quality scores and no measurable change in recognised words.
Browser and WASM builds use the float graphs.

NS v3 also takes a `pcs` request parameter (perceptual contrast stretching, off
by default). It gives a higher PESQ and sharper formants, at the cost of DNSMOS
signal quality and inserted words on hard noise. Both sides are on the
[model card](../egs/noise_suppression/pretrained_ckpt/README.md).

## Re-exporting the catalog

Rebuild every export from its checkpoint, rerun the parity checks and update
the SHA256 values in place:

```bash
uv run python -m puresound.streaming.native.build --output build/libpuresound_ssm.so
uv run python model_zoo/reexport.py --native-library build/libpuresound_ssm.so
uv run python sdk/web/tools/build_assets.py
```

The [re-export report](benchmarks/onnx_reexport_20261004.json) records the old
and new hashes and the parity and timing checks. `target_speaker_extraction`
is a valid task value for future artifacts but has no runnable model yet.

## License

The PureSound models published in this catalog, including their source checkpoints
and ONNX exports, are licensed under [Apache-2.0](../LICENSE). You may use, modify,
use commercially, and redistribute them under the license's terms. Include LICENSE
and [NOTICE](../NOTICE) when redistributing models, and mark modified files.
Third-party models and the datasets or recordings used for training retain their
own licensing terms.
