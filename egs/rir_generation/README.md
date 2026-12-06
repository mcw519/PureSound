# RIR generation

Traditional Chinese: [`README.zh-TW.md`](README.zh-TW.md)

Tools for generating, auditing, inspecting, and packaging room impulse responses
(RIRs) for near/far speech augmentation. For algorithm and architecture details,
see [`docs/algorithms/audio/rir_realism_algorithm.md`](../../docs/algorithms/audio/rir_realism_algorithm.md).

> **Environment note:** Run commands from the repository root with
> `PYTHONPATH=. .venv/bin/python` (or `uv run python`) so installed packages and
> native extensions match.

## What one bank item contains

Each item is a five-channel 32-bit float WAV plus a same-stem JSON sidecar:

| Channel | Label | Intended distance |
|---:|---|---|
| 0 | `near_0` | Near-field talker, default `0.35–0.95 m` |
| 1 | `near_1` | Near-field talker, default `0.35–0.95 m` |
| 2 | `far_0` | Far-field talker, default `2.05–5.5 m` |
| 3 | `far_1` | Far-field talker, default `2.05–5.5 m` |
| 4 | `far_2` | Far-field talker, default `2.05–5.5 m` |

The five channels are **independent source-to-microphone paths** in one room
(not a synchronized array; use `render_spatial_rir.py` for receiver arrays).
Always keep the JSON sidecar beside its WAV: it carries the channel map,
realized distances, level policy, sound speed, and provenance. Train,
validation, and test splits are assigned per room and acoustic space so rooms
never leak across splits.

## Entry points and options

| Task | Tool | Default high backend | Notes |
|---|---|---|---|
| Full bank (generate + QC + release) | `generate_m6_bank.py` | `path-events-m4` | Recommended for training banks (`--scene-version v1` default) |
| Individual items or custom manifests | `generate_hybrid_rir.py` | `pyroomacoustics` | Low-level generator (`--emit-m6-manifest` optional) |
| Receiver arrays, FOA, BRIR | `render_spatial_rir.py` | `path-events-m4` | Synchronized spatial outputs |

### Choosing `--rir-algorithm` (`v2` vs `legacy`)

- **`--rir-algorithm legacy`** (default): preserves bit-identical behavior for
  existing banks (`pytard*` requires an external pytARD checkout via
  `PURESOUND_PYTARD_ROOT`).
- **`--rir-algorithm v2`** (recommended for new banks): runs the self-contained
  continuous modal low band with `1/r` unit-monopole pressure calibration,
  shared coherent early pressure across the crossover, arrival-safe wideband
  fractional delays, per-path ISO 9613-1 air absorption, diffuse-fitted wall
  admittance priors, `speech_human` directivity (with PathEvent backends),
  per-scene duration budgeting (`--duration` becomes a minimum), and v2 QC.

## Generating a training bank

### Recommended CPU command (`v2`)

```bash
PYTHONPATH=. .venv/bin/python \
  egs/rir_generation/generate_m6_bank.py \
  --output-dir egs/rir_generation/exp/rir_realism/v2_bank \
  --rir-algorithm v2 \
  --backend path-events-m4 \
  --low-backend pytard-material \
  --n-rooms 1000 \
  --rir-per-room 4 \
  --num-workers 8 \
  --qc-workers 8 \
  --seed 1337 \
  --sample-rate 16000 \
  --duration 1.6 \
  --mic-placement table=0.5 free=0.35 wall=0.15
```

This creates two directories under `--output-dir` and never overwrites an
existing release:

```text
<output-dir>/
├── path-events-m4_bank/       # WAV/JSON items, manifest, split indexes, QC reports
└── path-events-m4_release/    # Audited calibrated/peak-normalized variants and recipes
```

Interrupted runs can be re-invoked with the same arguments (`--resume` is on by
default in `generate_m6_bank.py`): resume skips items whose task identity,
WAV/JSON hashes, scene hash, and `rir_algorithm`/`rir_v2_render_revision` match,
and refuses to mix outputs from a different renderer revision.

### Key scene and placement flags

| Flag | Default (`generate_m6_bank.py`) | Effect |
|---|---|---|
| `--scene-version` | `v1` | `v1` (`RoomSceneV2`, material-first) or `v0` (broadband RT60-driven) |
| `--room-type` | `mixed` | `mixed`, `office`, `meeting_room`, `classroom`, or `living_room` (`v1` only) |
| `--near-dist`, `--far-dist` | `0.35 0.95`, `2.05 5.5` | True 3-D distance ranges (m); e.g. `--far-dist 1.10 3.5` fills the intermediate boundary gap |
| `--mic-placement` | `free=1` | Weights across `free`, `table`, `wall`, `ceiling` (`table` requires `--rir-algorithm v2` + a PathEvent backend) |
| `--mic-surface-offset` | `0.01 0.25` | Log-uniform distance (m) above a table top or beside a wall/ceiling |
| `--mic-height`, `--source-height` | `0.65 1.35`, `1.1 1.8` | Vertical sampling bounds (m) |
| `--source-directivity` | `speech_human` (`v2` + PathEvents) / `speech_cardioid` | `omnidirectional`, `speech_cardioid`, or `speech_human` |
| `--source-facing` | `0.35 90` (`v2`) / none | Constrains mouth axis within `MAX_DEG` of mic when closer than `WITHIN_M` |
| `--duration` | `1.6` | Fixed length in `legacy`; per-scene minimum in `v2` (extended automatically so T30 + 10 dB headroom fit) |

### GPU acceleration for the low band

Only the low-frequency modal solver runs on CUDA; the high band stays on CPU.
Use one worker per GPU:

```bash
uv pip install cupy-cuda12x

PYTHONPATH=. .venv/bin/python egs/rir_generation/generate_m6_bank.py \
  --output-dir <out> \
  --rir-algorithm v2 \
  --n-rooms 1000 --rir-per-room 4 \
  --num-workers 2 --gpu-devices 0,1 \
  --low-backend pytard-cupy-material \
  --qc-workers 8 --seed 1337 --sample-rate 16000 --duration 1.6
```

### Quick smoke check

Three splits (`train`, `validation`, `test`) must all be non-empty, so use at
least ~12 rooms:

```bash
PYTHONPATH=. .venv/bin/python \
  egs/rir_generation/generate_m6_bank.py \
  --output-dir /tmp/rir_smoke \
  --rir-algorithm v2 --n-rooms 12 --rir-per-room 1 --num-workers 1 --duration 1.6
```

### Matched A/B comparison (`path-events-m4` vs `pyroomacoustics`)

```bash
for backend in path-events-m4 pyroomacoustics; do
  PURESOUND_M6_PILOT_ROOMS=100 \
  bash egs/rir_generation/phases/m6_bank/scripts/generate_m6_training_pilot.sh \
    "$backend" <pilot-root>
done
```

## Measured RIRs and release variants

Raw measured RIRs typically place `t = 0` at the direct arrival instead of
emission. `ingest_measured_m6_variant.py` aligns each channel's ISO 3382-1 onset
onto `floor(d / c · fs)`, quarantines invalid channels, and builds a pruned
bank suitable for `build_m6_variant_release.py`:

```bash
PYTHONPATH=. .venv/bin/python \
  egs/rir_generation/phases/m6_bank/scripts/ingest_measured_m6_variant.py \
  --source <corpus-view>/items \
  --bank <out>/measured_bank \
  --pruned-bank <out>/measured_pruned \
  --workers 8 --code-revision "$(git rev-parse --short HEAD)" \
  --report <out>/measured_ingest.json

PYTHONPATH=. .venv/bin/python \
  egs/rir_generation/phases/m6_bank/scripts/build_m6_variant_release.py \
  --source-bank <synthetic-qc-bank> \
  --output-dir <out>/release \
  --measured-bank <out>/measured_pruned \
  --qc-workers 8
```

This unlocks the `real_native` and `mixed_calibrated_real` recipes alongside
`synthetic_calibrated` and `synthetic_peak_normalized`.

## Evaluating a release and production promotion

Evaluate a release against throughput, listening results, downstream metrics,
and a held-out measured acceptance bank (whose rooms appear in none of the
release's variants):

```bash
PYTHONPATH=. .venv/bin/python \
  egs/rir_generation/phases/m6_bank/scripts/evaluate_m6_release.py \
  --release <release> \
  --throughput-report <ev>/throughput.json \
  --acceptance-reference-bank <heldout-measured-pruned> \
  --output-report <ev>/evaluation.json
```

To stamp renderer approvals before QC and produce a production decision bundle
(3 passes: `evaluate`, `approve`, `attest`):

```bash
PYTHONPATH=. .venv/bin/python \
  egs/rir_generation/phases/m6_bank/scripts/build_m6_evidence.py \
  --release <release_1> --evidence-root <ev> \
  --generation-audit <bank>/rir_bank_generation_audit.json --pass evaluate

PYTHONPATH=. .venv/bin/python \
  egs/rir_generation/phases/m6_bank/scripts/build_m6_evidence.py \
  --release <release_1> --evidence-root <ev> --pass approve \
  --synthetic-bank <bank> --measured-bank <measured_pruned> \
  --rebuild-release <release_2> --approver-id "<approver>" --qc-workers 8

PYTHONPATH=. .venv/bin/python \
  egs/rir_generation/phases/m6_bank/scripts/build_m6_evidence.py \
  --release <release_2> --evidence-root <ev> --pass attest \
  --generation-audit <bank>/rir_bank_generation_audit.json \
  --reviewer-id "<reviewer>" --participants 24 --report <ev>/summary.json
```

Exit code `0` means production-ready; `3` means blocked (all checks printed).
Omitting `--listening-responses` emits a `contract_fixture` dry run that does
not satisfy the empirical listening gate.

## Consuming a bank in training

In a training recipe YAML, enable `rir_algorithm: v2` under
`augmentation_reverb` when training with direct-arrival-anchored windowing and
point `pregenerated` at a released split (never at an unsplit root):

```yaml
augmentation_reverb:
  used: true
  rir_algorithm: v2
  simulator:
    used: true
    source_level: true
    pregenerated:
      used: true
      bank_type: release
      folder: <output-dir>/path-events-m4_release
      recipe_id: synthetic_calibrated
      split: train
      usage_role: train
      require_production: false
```

For symlink-only curriculum views (`core` / `expand` / `wide` / `stress` /
`all`) or merging multiple banks (`build_bank_view.py`), and for converting
public measured corpora (`real_rir_to_bank.py` for ACE, BRUDEX, dEchorate,
DiffRIR, openSLR-28, and BUT ReverbDB), see
[`egs/voice_isolate/DATA_SETUP.md`](../voice_isolate/DATA_SETUP.md) §3–4.

## Inspect and visualize

| Script | Purpose |
|---|---|
| `render_spatial_rir.py` | Receiver arrays, first-order Ambisonics (FOA), and optional BRIRs |
| `plot_rir.py` | Waveforms, Schroeder EDCs, image-source paths, low-band pressure-field animations |
| `inspect_bank.py` | Per-folder metadata distributions |
| `compare_bank_acoustics.py` | DRR, C50, RT60, and spectral comparisons across banks |
| `compare_modal_acoustics.py` | Low-frequency modal peaks, spacing, and Q comparisons |
| `compare_analytic_acoustics.py` | Moving-source renderer (`legacy` vs `v2`) against analytic direct sound |

Low-band pressure-field animation example:

```bash
PYTHONPATH=. .venv/bin/python egs/rir_generation/plot_rir.py low-field \
  --rir <bank>/room_000349/room_000349_000000.wav \
  --backend pytard --channel 0 --t-ms 80 --gif
```

### Analytic direct-sound check (`legacy` vs `v2`)

A comparison basis that needs no measured RIRs. `compare_analytic_acoustics.py`
renders a multitone through `render_dynamic_scene` with direct sound only
(`max_order=0`, no late reverb) for each `rir_algorithm`, and
`puresound.audio.rir.validation` scores it against the closed form: each tone
keeps its phase at the emission time τ solving `|s(τ) − m| = c (t − τ)` and is
scaled by `1/r` and ISO 9613-1 air absorption.

- **Moving source:** 1, 4, 5.5 and 7 kHz on a source walking from 4 m to
  0.5 m towards the microphone at 1 m/s; checks the fractional delay and
  Doppler. It is scored against the reference with the renderer's own air
  absorption (none for `legacy`). `lag` is the latency in samples, `overall`
  and the per-tone columns are SNR in dB, and `ripple` is the largest
  peak-to-peak of the rendered/reference envelope ratio in dB, which exposes
  interpolation that modulates the level. Both envelopes go through the same
  band-pass and Hilbert transform, so the reference itself scores below
  0.002 dB; the ≈0.01 dB of both renderers is the residual of their 32-tap
  windowed-sinc read.
- **Static source:** 1, 4, 6 and 7 kHz at 3.37, 4.00 and 4.01 m, whose delays
  end in 0.73, 0.02 and 0.49 samples; the level error per tone in dB against
  `1/r` × ISO 9613-1 checks high-frequency loss from the fractional delay and
  the air absorption.

```bash
PYTHONPATH=. .venv/bin/python egs/rir_generation/compare_analytic_acoustics.py \
  --output egs/rir_generation/exp/analytic_acoustics.json
```

Current results (a few seconds on CPU):

| `rir_algorithm` | Moving SNR (dB) | Moving ripple (dB) | Worst static error (dB) |
|---|---:|---:|---:|
| `legacy` | 69.2 | 0.009 | +0.33 (7 kHz, 4 m) |
| `v2` | 49.7 | 0.010 | 0.00 |

Both share the transport and the 32-tap windowed-sinc read: with air
absorption off, `v2` matches `legacy` bit for bit (the script prints the
difference). `legacy`'s SNR is the limit of that read; its static error is the
missing per-path air absorption and grows with distance. `v2`'s moving SNR is
bounded by its air-absorption FIR, designed at whole metres and interpolated
in between, while its static level matches ISO 9613-1. A regression shows up
as a lower SNR, a nonzero lag, or a ripple clearly above 0.01 dB.

### Example scene comparison (`pyroomacoustics` vs `path-events-m4`)

Regenerate the figures below on the same scene (`16 kHz / 1.6 s` calibrated):

```bash
for backend in pyroomacoustics path-events-m4; do
  PYTHONPATH=. .venv/bin/python egs/rir_generation/generate_hybrid_rir.py \
    --output-dir /tmp/readme_assets/$backend --n-rooms 1 --rir-per-room 1 \
    --sample-rate 16000 --duration 1.6 --scene-version v1 --room-type mixed \
    --output-mode calibrated --low-backend pytard-material \
    --high-backend $backend --seed 1423 --record-realized-metrics
done
```

![Matched Pyroomacoustics versus M4 overview](assets/overview.png)

![Matched scene reflection paths](assets/paths_ch2.png)

![Low-frequency modal pressure-field animation](assets/field_ch2.gif)

### Sample audio

Near and far channels from the same `path-events-m4` room convolved with one dry
utterance (the two wet files share one gain so distance attenuation is audible):

| File | Content |
|---|---|
| [`m4_sample_dry.wav`](assets/m4_sample_dry.wav) | Dry source |
| [`m4_sample_near_near_0.wav`](assets/m4_sample_near_near_0.wav) | Through `near_0` (`0.45 m`) |
| [`m4_sample_far_far_2.wav`](assets/m4_sample_far_far_2.wav) | Through `far_2` (`3.89 m`) |
| [`m4_sample_rir.wav`](assets/m4_sample_rir.wav) | 5-channel RIR |

```bash
PYTHONPATH=. .venv/bin/python \
  egs/rir_generation/tools/audition/build_readme_sample.py \
  --rir /tmp/readme_assets/path-events-m4/room_000000/room_000000_000000.wav
```

## Directory layout

```text
egs/rir_generation/
├── generate_hybrid_rir.py       # Single-item / custom hybrid RIR generator
├── generate_m6_bank.py          # One-command bank generation, QC, and release
├── render_spatial_rir.py        # Array / FOA / BRIR rendering
├── plot_rir.py                  # Diagnostic plots and modal field animations
├── inspect_bank.py              # Metadata summary tool
├── compare_*_acoustics.py       # Cross-bank and analytic comparison tools
├── assets/                      # Figures and audition clips linked above
├── examples/                    # Reproducible bank recipes
├── tools/                       # Helper utilities (audition, symlink views, measured corpora)
└── phases/                      # Phase scripts, configs, and validation runners
    └── m6_bank/scripts/         # QC, release, ingest, evidence, and pilot CLIs
```

## Dependencies

- **Self-contained (`--rir-algorithm v2`, `analytic*`, `path-events-m3`, `path-events-m4`):**
  work directly from the standard PureSound environment with no external solver
  checkout.
- **Optional dependencies:**
  - `pyroomacoustics`: only needed for `--backend pyroomacoustics` / `--high-backend pyroomacoustics`.
  - [pytARD](../../puresound/third_party/README.md) checkout (`PURESOUND_PYTARD_ROOT`):
    only needed for `legacy` `pytard*` low backends.
  - `h5py`: only needed for `real_rir_to_bank.py scan dechorate|brudex`.
  - `cupy-cuda12x`: optional CUDA acceleration for `pytard-cupy*`.

```bash
pip install pyroomacoustics                    # pyroomacoustics backend only
pip install h5py                               # dechorate / brudex ingest only
uv pip install cupy-cuda12x                    # GPU low band, optional
git clone https://github.com/gpuard/pytARD.git /path/to/pytARD
export PURESOUND_PYTARD_ROOT=/path/to/pytARD   # legacy pytard* only
```

## Further reading

- [`docs/algorithms/audio/rir_realism_algorithm.md`](../../docs/algorithms/audio/rir_realism_algorithm.md) — module map and physics overview.
- [`docs/algorithms/audio/hybrid_rir.md`](../../docs/algorithms/audio/hybrid_rir.md) — hybrid low/high rendering and crossover.
- [`docs/algorithms/audio/rir_bank_v2.md`](../../docs/algorithms/audio/rir_bank_v2.md) — bank manifest, QC, acceptance, and release contract.
- [`docs/algorithms/audio/rir_bank.md`](../../docs/algorithms/audio/rir_bank.md) — training-side loaders.
