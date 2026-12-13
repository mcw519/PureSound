# Acoustic World failure search and training data

[繁體中文](world_regression.zh-TW.md) · [Scene editor](world.md) · [Roadmap](../architecture/acoustic_world_roadmap.md)

## Review suspected failures

Render with an enhancement model in Playground. Choose the target, all speech or near-field reference. Select an event to switch to the model track and play from its start. Changing the reference updates the events.

Analysis uses one-second windows with a half-second hop and skips tails shorter than 250 ms. At reference levels of at least −55 dBFS, it projects the input and output onto the centered reference. A reduction of at least 12 dB in projection magnitude flags possible speech loss if the initial magnitude was at least 0.1. Residual levels of at least −45 dBFS before and after processing with less than 6 dB attenuation flag possible residual noise. For weaker references only the overall residual is checked.

Consecutive windows of the same kind merge into events. Each reference report includes `failure_thresholds`, `windows` and `failure_intervals`. Review flags by ear. Other speakers outside the reference, reverberation and timing errors can also trigger them.

SI-SDR and its change are unavailable if either signal has no energy after DC removal. Active windows with audible reference speech in the input and a constant or silent output flag `speech_loss` and set `speech_collapse`. The merged event counts these windows in `speech_collapse_windows`.

## Search and replay

Run from the repository root with installed 16 kHz enhancement models. This example uses the CPU and a five-second preset. Choose a new output directory.

```sh
python -m tools.search_world run-01 --preset approach --policy target --seed 42 \
  --budget 15 --threshold 3 --models noise-suppression-dpcrn-mamba-v2 noise-suppression-dpcrn-mamba-v3
```

- Compare versions in `room/map.svg`. Each position is rendered once and each model receives a separate copy of the same input. Streaming latency is compensated. See `room/map.json` for output SNR, minima, boundary widths and geometry errors.
- The search translates the entire receiver trajectory over a 3×3 grid. It bisects neighboring segments that cross the threshold first, then segments differing by at least 2 dB, down to 0.25 m by default or until the budget runs out. Brackets describe sampled endpoints. Small pockets may go undetected. Invalid geometry and unscorable references do not count as failures.
- `stress/extremes.json` compares the original orientation and a 180° turn at 0, 6 and 12 dB of stress. The three worst sampled cases are saved by default. The `target` policy turns and attenuates target talkers, and `speech` does so for all talkers. Other sources gain the same number of dB.
- With `near`, each talker's weight `w` is the mean of the renderer's near weights over time, weighted by emitted speech energy. It accounts for both talker and microphone motion. Each source has one gain for the entire scene, so the change is `pressure × (1 − 2w)` dB. Nearby speech gets quieter, distant speech and noise get louder, and only talkers with `w > 0.5` turn. Silent talkers stay unchanged. Duplicate candidates caused by gain limits or unchanged orientations are evaluated only once per scene.
- Stored `.npz` cases contain dry recordings, the scene, the rendered input and references that were scored, model names, scores and hashes. Check audio rights before sharing. Use a `case` path from the room report or replay the first stress case as follows.

```sh
python -m tools.search_world replay.json --replay run-01/stress/stress-000.npz \
  --models noise-suppression-dpcrn-mamba-v2 noise-suppression-dpcrn-mamba-v3
```

For v2 cases, replay scores models against the saved input and three references. Keep the original weights and use distinct model names when comparing `baseline` and `current`. Select a reconstruction check with `--replay-mode` or Python's `replay(path, models, mode=...)`.

| Mode | Reconstruction and result |
| --- | --- |
| `stored` | Skip scene parsing and rendering. Report `skipped`. |
| `compare` (default) | Rebuild after scoring. Report `identical` or `changed`. If parsing or rendering fails, keep scores and report `failed` with the error. |
| `strict` | Require matching sample counts and SHA256 for all four tracks. On drift or reconstruction failure the CLI writes the report and exits with code 1. Python raises `RendererDriftError` with the result in `.report`. |

All modes verify the v2 bundle and propagate asset, recording and model errors. `baseline` and `current` retain the stored audio's version tags. `renderer_drift` describes the fresh render. Older bundles may lack `modal_model`, `device_policy` or `reference_policy`. A version change alone does not fail strict replay.

Check `renderer_drift.status` and `tracks` for exact equality. Each track lists `stored_samples`, `current_samples`, `length_delta_samples` (current minus stored), both SHA256 digests of little-endian float32 samples and `sha256_match`. The separate `error_db` map compares signal energy after zero padding, relative to stored energy floored at 1e-12. A zero difference gives `null` even if silent samples were appended.

Reconstruction runs without a cache. For cases scored with `DynamicRenderCache`, gain may have been applied in a different order. Even a rounding difference can change a hash and fail `strict`. Use `stored` when comparing models alone.

Pass the result of `evaluate_versions` directly to `save_case` to save the scored audio without rendering again. JSON serialization omits the audio. If using a detached JSON report, pass its original `render=` as well. To score a fresh reconstruction, call `evaluate_versions(case, models)` again.

For custom scenes, load a Playground ZIP with `tools.build_world_dataset.exported_case`. Pass a mapping of model names to functions to `puresound.evaluation.world_search.search_room` or `search_extremes`. Each function takes a mono array and sample rate and returns aligned audio of equal length.

New reports identify the scoring stage in `reference_domain` (`acoustic` or
`device`). Both use `acoustic` for `reference_window_domain`. Regression
bundles store only the three scored references. Use a complete scene ZIP or
dataset to compare the signals before and after microphone processing.

### Replay or upgrade a v1 case

The regression case version is independent of the scene version. A v1 case
contains dry clips, historical scores and the input SHA256. It lacks an input
recording and reference hashes. `load_case(path)` returns
`(case, historical_report, None)` after validating the scene and dry clips.

Use the default `compare` mode to reconstruct once and verify the input
before inference. The report marks `renderer_drift.status` as `input_verified`.
The original references cannot be verified, so scores can differ even with
identical model output. Both `stored` and `strict` require v2 audio.

```sh
python -m tools.search_world replay-v1.json --replay old/stress-000.npz \
  --models noise-suppression-dpcrn-mamba-v2
python -m tools.search_world upgraded.npz --upgrade old/stress-000.npz \
  --models noise-suppression-dpcrn-mamba-v2
```

`upgrade_case(source, destination, models)` and `--upgrade` create a new v2
file with the verified input, current references and fresh scores from the
selected models. `baseline.migration.original_baseline` preserves the original
report. Existing files are never overwritten. A mismatched input stops replay
or upgrade before scoring. Check the original renderer, settings and gains.

Failure mining can use v1 and v2 files together. It selects by historical
scores. The builder checks each selected v1 input hash during rendering,
before publishing the dataset. Augmented variants have intentionally different
inputs and do not inherit the original checksum.

## Build isolated splits

Save this as `plan.json`. Paths resolve relative to the plan. Use independent recordings for validation and test. Assign the same `group` to related speakers, sessions and derivatives. Built-in samples share `playground-samples`. The builder checks groups, scenes, dry audio and mixtures across splits. It cannot recognize a speaker across different recordings.

```json
{
  "version": "puresound.world-plan.v1",
  "seed": 42,
  "policy": "target",
  "entries": [
    {"split": "train", "package": "design.zip", "group": "session-a", "variants": 2},
    {"split": "train", "failures": "run-01/stress", "model": "noise-suppression-dpcrn-mamba-v2"},
    {"split": "validation", "package": "validation.zip", "group": "session-b"},
    {"split": "test", "package": "test.zip", "group": "session-c"}
  ]
}
```

```sh
python -m tools.build_world_dataset plan.json dataset-01 --workers 2
```

Mining is restricted to training. The selected model must score below `threshold_db` (default 3 dB output SNR) or have a flagged event. Variants change materials, seeds, gains and orientation within the same group. Serial and parallel runs use the same pregenerated parameters. Publication waits for all cases to succeed.

`manifest.json` lists versions, splits, groups, tracks, hashes and sample counts. Each case contains `metadata.json` and float WAVs for mixture, dry signals, stems and references. The `reference` field selects `reference-{policy}` for training. Device scenes also export `acoustic-reference-*` for acoustic checks. Scenes use `DynamicSceneSpec` v1 migration and v2 validation. Cases and datasets have independent versions. Paths without spaces also support Kaldi `wav2scp.txt` and `wav2ref.txt`. Their absolute paths depend on the original location.

### Check reconstruction when mining failures

Each mined row in `manifest.json` includes `regression` with the source filename,
version, baseline fingerprint, recorded renderer information, selection criteria
and available audio hashes. `renderer_drift` describes the actual training render.
For v2 originals the comparison is the same as Replay, covering the input and
all three scored references, even if only one is used for training.

By default a mismatch emits a warning, records `changed`, and keeps the new
render. Compare sample counts, SHA-256 and `error_db` to assess its size.
Use `build_dataset(..., strict=True)` or the command below to reject even
rounding differences before publishing the dataset.

```sh
python -m tools.build_world_dataset plan.json dataset-01 --workers 2 --strict
```

Matching v2 originals report `identical`. Both modes require a matching input
for v1 originals (`input_verified`), whose original references cannot be checked.
Variants retain their parent's provenance and report `augmented` without testing
for equality with the parent.

## Compare after retraining

Use the caller's existing SISO training arguments and recipe.

```python
from puresound.system.runner import run_training
from puresound.system.world_regression import world_loaders

train, valid = world_loaders("dataset-01", seed=42)
run_training(args, recipe, train, valid)
```

Each batch contains a complete recording. Models should accept a 16 kHz mixture and clean reference for training and produce aligned output of equal length. Supply additional labels separately if required. The shared runner evaluates the same held-out test cases at training start and end. See `world-regression.json` in the Lightning log directory for individual scores, valid counts and mean changes. Reserve test results for final comparisons and tune on validation.

During a World training run, `EncDecMaskBase` with `ConvEncDec` zero-pads the right edge to the next complete analysis frame and trims the reconstruction to the original sample count. This also covers clips shorter than one analysis window. The callback restores the previous setting after fitting. Other models must return aligned waveforms of the input length.

For each metric, `count` includes only pairs with both scores available. Check `before_unscored` and `after_unscored` alongside `mean_change` to detect newly unscorable output.
