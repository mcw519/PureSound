# RIR bank format — `puresound.audio.rir.bank`

繁體中文版本：[rir_bank_v2.zh-TW.md](rir_bank_v2.zh-TW.md)

Authoritative specification for the RIR bank format (manifest schema
`puresound.rir_bank.v2`): directory layout, room-disjoint splitting,
deterministic generation, per-item quality control (QC), release packaging,
measured-RIR ingestion, and production promotion. For training-side reading, see
[RIR bank loaders](rir_bank.md); for CLI invocations, see the
[RIR generation guide](../../../egs/rir_generation/README.md).

Every invariant—that train and test rooms never mix, that an item matches its
rendered bytes, and that failed items never enter training—is hash-verified and
fail-closed inside the manifest and release files.

## Directory layout

```text
<bank>/
├── rir_bank_manifest.json              # Canonical manifest and SHA-256 index
├── rir_bank_generation_audit.json      # Generation run summary
├── rir_bank_qc_summary.json            # Policy and pass/quarantine counts
├── indexes/{train,validation,test}.jsonl
├── qc/items/<item_id>.json             # Per-item QC report
├── qc/candidate_indexes/{split}.jsonl  # QC-passing items per split
├── qc/quarantine/index.jsonl           # Quarantined items and failure reasons
└── room_000000/room_000000_000000.{wav,json}
```

Each item is a 32-bit float WAV plus a same-stem JSON sidecar. Hashes use
canonical JSON (sorted keys, `allow_nan=False`) and
`canonicalize_float_wav_header` so identical payloads yield identical digests.

## Manifest

`RIRBankManifest` records:

| Field | Content |
|---|---|
| `bank_id`, `release_status` | Bank identifier and status (`"draft"`, `"candidate"`, or `"production"`) |
| `split_policy` | `BankSplitPolicy`: policy ID, seed, split fractions |
| `generator` | `BankGeneratorProvenance`: generator ID/version, `code_revision`, `config_sha256`, `task_plan_sha256`, seed |
| `renderer_profiles` | `BankRendererProfile`: low/high backends, scene schema, renderer config hash, `evidence_tier` (`"development"`, `"empirical_candidate"`, `"production_approved"`), optional approval/calibration hashes |
| `items` | One `RIRBankItem` per item (`item_id`, `room_id`, `acoustic_space_id`, `scene_id`, `split`, `generation_seed`, `origin`, `renderer_profile_id`, `signal_variant`, `level_policy`, WAV/JSON paths and SHA-256, `scene_sha256`, audio header, `qc_status`, report path/SHA-256) |
| `split_indexes` | Path, SHA-256, and item count per split JSONL |
| `manifest_sha256` | SHA-256 over the canonical JSON of all fields above |

## Room-disjoint splits

Splits are assigned deterministically per **acoustic space** rather than per
item (`puresound.m6_split.sha256_acoustic_space.v1`):

```text
u = int(SHA-256(policy_id ‖ seed ‖ acoustic_space_id)[:8]) / 2^64
split = train if u < f_train; validation if u < f_train + f_val; else test
```

Default fractions are `0.8 / 0.1 / 0.1`. For synthetic rooms, `acoustic_space_id`
hashes room-level properties (dimensions, surfaces, materials, environment,
objects) while excluding source/receiver positions, guaranteeing that all RIRs
from one room land in the same split regardless of bank size or item ordering.
Manifest creation refuses any plan that leaves a split empty.

`audit_rir_bank_manifest` verifies the manifest digest, non-empty splits, split
assignment consistency, room/acoustic-space disjointness across splits, asset
existence/hashes/headers, sidecar scene hashes, task-plan digests, and
(for `"production"`) approved renderer profiles, passing QC, and a clean code
revision.

## Generation and duration planning

- `generate_hybrid_rir.py --emit-m6-manifest` emits and audits the manifest,
  split indexes, and generation audit; `generate_m6_bank.py` runs generation,
  QC, and release packaging in one step. Every content-affecting flag enters
  `config_sha256`, so identical arguments reproduce identical manifests.
- **Per-scene duration planning (`--rir-algorithm v2`).** When generating `v2`
  banks, `--duration` acts as a per-scene **minimum**. Each task budgets:
  `latest_direct_s + (50 / 60) × longest_predicted_rt60_s + tail_fade_ms`,
  where `longest_predicted_rt60_s` takes the maximum over valid octave bands
  (and, for `*-material` low backends, the longest finite modal RT60). The
  `50 dB` budget covers the `-35 dB` endpoint of T30, `10 dB` of post-fit
  recorded-tail headroom required by `v2` QC, and `5 dB` of decay-curvature
  headroom.
- **Resume safety.** `--resume` skips an existing item only when its task
  identity, WAV/JSON hashes, scene hash, and audio header match the current plan,
  and raises an error if the directory contains items rendered under a different
  `rir_algorithm` or `rir_v2_render_revision`.

## Item quality control (QC)

`run_rir_bank_qc` evaluates every item under `RIRBankQCPolicy`
(`puresound.rir_bank_qc.physical.v1` for `legacy`, `puresound.rir_bank_qc.physical.v2`
for `v2`) and classifies each gate as `pass`, `fail` (quarantined),
`not_evaluable`, or `not_applicable`:

- **Structural checks:** asset existence and SHA-256 match; JSON readability,
  identity, and `scene_sha256`; audio readability, shape, finiteness, and
  minimum energy; level-policy peak bound (`|peak| ≤ 1` for `peak_normalized`
  and `native_measured`; finite peak for `calibrated`); complete unique
  `channel_map`; physical sound speed.
- **Per-channel physical checks:**
  - `prearrival_energy`: no energy above `maximum_prearrival_relative_peak`
    (`1e-7`) before `floor(d / c · fs)`;
  - `direct_arrival_timing`: detected onset within `1 ms` of `d / c`;
  - `insufficient_tail_energy`: sufficient energy after `50 ms`;
  - `implausible_spectral_tilt`: slope within `±18 dB/octave`;
  - `implausible_t20`: extrapolated RT60 inside `[0.02, 20]` s, decay fit
    `R² ≥ 0.70`, and required channel/octave coverage (`v2` also enforces
    `10 dB` of recorded tail headroom beyond the T20/T30 fit endpoint);
  - `insufficient_late_echo_density`: Abel normalized echo density `≥ 0.40`.
- **Informational:** near/far DRR gap; `spatial_pair_metrics` is marked
  `not_applicable` because bank channels are independent source positions rather
  than synchronized receiver arrays.

Peak-normalized release variants automatically reuse the source bank's recorded
QC policy.

## Release packaging

`build_m6_variant_release(source_bank, output, measured_bank_root=None, ...)`
writes an immutable release (`rir_bank_release.json`, schema
`puresound.rir_bank_release.v1`) into a fresh directory:

| Variant | Content |
|---|---|
| `synthetic_calibrated` | Copy of the QC'd synthetic bank (`variants/calibrated/`) |
| `synthetic_peak_normalized` | Same items scaled per item by one common factor so `max |h| = 0.98` (`variants/peak_normalized/`) |
| `measured_native` | QC-passed measured bank when provided (`variants/measured_native/`) |

| Recipe | Variants | Default origin weights |
|---|---|---|
| `synthetic_calibrated` | `synthetic_calibrated` | `synthetic: 1.0` |
| `synthetic_peak_normalized` | `synthetic_peak_normalized` | `synthetic: 1.0` |
| `real_native` | `measured_native` | `real: 1.0` |
| `mixed_calibrated_real` | `synthetic_calibrated` + `measured_native` | `synthetic: 0.5`, `real: 0.5` |

Without `measured_bank_root`, `real_native` and `mixed_calibrated_real` are
recorded as `blocked`. `audit_m6_variant_release` re-derives child variants from
their parents and caches its result beside the release
(`.m6_release_audit_cache.json`).

## Measured RIR ingestion

`bank/measured_ingest.py` (`build_measured_m6_bank`) ingests published measured
RIRs whose raw time origin sits at the direct arrival (`t = 0` at onset rather
than emission). Under `puresound.measured_time_origin.iso3382_onset_to_geometric_arrival.v1`:

1. Locate the ISO 3382-1 onset (first sample within `20 dB` of peak and `20 dB`
   above the noise floor).
2. Shift the waveform so onset lands at `floor(d / c · fs)` (plus a short fade
   margin) and mute samples before the geometric arrival.
3. Reject channels with distinct `earlier_arrival` above noise, `removed_energy`
   exceeding 1%, `weak_direct_path`, or `implausible_shift`. Any rejected
   channel rejects the item.

Corpora without published temperature/humidity receive `20 °C / 50 % RH`
(`sound_speed_m_s` recorded in `scene.environment`) and go through the same QC
gates as synthetic banks.

## Measured acceptance and production promotion

A technically valid bank is a `candidate`. Promotion to `production`
(`evaluate_m6_release` + `build_m6_production_decision`) requires:

1. **Controlled listening** at the `empirical` tier (`≥ 20` human participants,
   hidden references and degraded anchors; runs without human responses stay
   `contract_fixture` and do not qualify).
2. **Room-disjoint downstream training and evaluation.**
3. **Held-out measured-room acceptance (`compare_bank_to_measured_reference`).**
   Passed via `--acceptance-reference-bank` (whose acoustic spaces must not
   appear in any release variant). Comparisons operate on **per-room medians**
   (so multiple channels in one room are not double-counted) over synthetic rooms
   overlapping the measured range (`volume_m3` within `1.5×`, mid-band T20
   within `1.25×`). Four gates are evaluated across the `250, 500, 1000, 2000 Hz`
   octave bands (and distance bins normalized by Sabine critical distance
   $r_c = \sqrt{24\ln(10)\,V / (16\pi \cdot 343 \cdot T_{20})}$):
   - *Band reverberation time:* T20 ratios `250/1000`, `500/1000`, `2000/1000`
     (±15% tolerance).
   - *Direct and clarity vs distance:* per-octave diffuse-field residuals
     `DRR + 20 log10(d / r_c)` (±3 dB) and Barron–Lee clarity residual
     `C50 − 10 log10(((d / r_c)^(-2) + 1 − e^(-6 ln(10)·0.05/T20)) / e^(-6 ln(10)·0.05/T20))`
     (±2 dB).
   - *Decay curve shape:* `T30 / T20 − 1` (±0.05) and `EDT / T20` (±15%).
   - *Early reflection structure:* `mixing_time_ms / sqrt(volume_m3)` and
     `late_normalized_echo_density` (±25%).

   Each observable cell passes when the 95% bootstrap confidence interval of the
   room-median difference lies inside tolerance and fails if the interval lies
   outside or significantly more measured rooms fall outside the synthetic 95%
   range (beyond tolerance) than chance allows. Cells with fewer than 3 measured
   or 5 synthetic rooms are `not_evaluable`. All four gates must pass.
4. **Approved renderer profiles (`production_approved`)** stamped before QC,
   all four recipes ready, pinned code revisions, and signed acoustics/ML/release
   evidence bundle.

`PreGeneratedReleaseBank(..., require_production=True)` refuses any release
without a valid, approved certificate.

## Release workflow

1. Generate (or resume) a bank from a pinned recipe on a clean git revision.
2. Audit the manifest and run item QC.
3. Build the release from the QC'd synthetic bank (and pruned measured bank).
4. Verify third-party licenses and provenance for any measured corpora.
5. Collect empirical listening, downstream, and held-out measured acceptance
   evidence.
6. Always load training, validation, and test splits from the published
   release or split views—never from an unsplit directory.

Commands for each step live in the
[RIR generation guide](../../../egs/rir_generation/README.md).
