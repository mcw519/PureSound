# Repository tools

These are standalone development and evaluation tools. They are kept in the
repository because they support reproducible maintenance, but they are not
imported by `puresound` and are not part of the runtime package.

| Tool | Use |
|---|---|
| [`evaluate_world_rir.py`](evaluate_world_rir.py) | Compare simulated responses with measured classroom RIRs |
| [`search_world.py`](search_world.py) | [Search and replay model failures](../docs/usage/world_regression.md) |
| [`build_world_dataset.py`](build_world_dataset.py) | [Generate isolated audio splits](../docs/usage/world_regression.md) |
| [`check_world_visuals.py`](check_world_visuals.py) | [Check Acoustic World layouts and compare Chromium screenshots](../docs/usage/world_visual_regression.md) |
| [`benchmark_world.py`](benchmark_world.py) | Profile Acoustic World and check rendered audio against a baseline |
| [`rng_fingerprint.py`](rng_fingerprint.py) | Check that a synthesis refactor preserves seeded outputs |
| [`build_web_samples.py`](build_web_samples.py) | Rebuild the web playground's sample clips from `test/test_case/` |
| [`build_pipeline_samples.py`](build_pipeline_samples.py) | Rebuild the pipeline inspector's sample noise and rooms (`--bank` copies rooms from a synthetic RIR bank once) |
| [`website/build_site.py`](website/build_site.py) | Build the project site that CI publishes to GitHub Pages: home, guide, models, model cards, an in-browser try-out and the benchmark trend |

## Acoustic World benchmark

From the repository root on macOS or Linux, run each scene in a fresh process.
Keep the baseline outside the repository and rerun the comparison after editing
the renderer. Use the same machine, dependency versions and thread settings.

```bash
baseline=$(mktemp -d)
for scene in static approach turn occlusion busy; do
    python -m tools.benchmark_world "$scene" --save "$baseline/$scene.npz"
done
python -m tools.benchmark_world busy --compare "$baseline/busy.npz"
```

Each fixture uses four seconds of seeded broadband noise (seed 42) to exercise
the propagation paths. The static fixture freezes the first talker in the turn
preset. Use `--algorithm v2` on both runs to test v2 instead of legacy.

The JSON report includes all elapsed times (default three renders), median
seconds, RTF (median divided by four seconds, including the cost of rendering
the tail) and process peak RSS in bytes, including imports. A separate cProfile
pass measures cumulative seconds for event generation, PathEvent rendering,
FDN coupling, FFT convolution and segment filtering. These calls can nest,
so their times cannot be added. Model inference and scoring are excluded.

Comparison reports candidate minus baseline for time, RTF and memory. It checks
the scene and asset hashes, then reports maximum absolute error and RMSE for
each mix, stem and reference. A sample passes when its absolute error is at
most `1e-6 + 1e-5 * abs(reference)` in normalized amplitude units. Mismatched
inputs, missing tracks, shape changes, nonfinite audio or a failed sample give
a nonzero exit status. Timing differences alone do not fail a comparison.

## Project site

`website/build_site.py` builds the site from the READMEs, the model catalog,
the model cards and the playground's on-device payload; CI publishes it to the
`gh-pages` branch and folds each run's benchmark records into its history. To
preview it locally, build the payload and the site, then serve the folder:

```bash
(cd sdk/web && npm ci && npm run build)
python3 sdk/web/tools/build_assets.py --dest /tmp/puresound-device
uv run python tools/website/build_site.py --out /tmp/puresound-site --device /tmp/puresound-device
python3 -m http.server --directory /tmp/puresound-site 8000
```

## Audio annotator

The span annotator is now the **Annotate** screen of `puresound web`
(`#/annotate`): mark keep / suppress ranges on a waveform or spectrogram and
export JSON, CSV, `windows.json` or Audacity labels. The formats are the same
byte for byte as the standalone `audio_annotator.html` that used to live here.
See [the web usage guide](../docs/usage/web.md#annotate).

## RNG fingerprint

`rng_fingerprint.py` compares dataset synthesis before and after a refactor.
It is intended for changes that must preserve generated samples exactly, such
as moving augmentation code, changing defaults, or splitting a processing
stage.

Unit tests verify that the current implementation is deterministic. A
before/after fingerprint adds a different guarantee: the refactor did not move
all deterministic outputs to a new result.

### Capture and compare

Capture a baseline from the original tree:

```bash
uv run python tools/rng_fingerprint.py path/to/config.yaml before.json
```

Apply the refactor and capture the same recipe again:

```bash
uv run python tools/rng_fingerprint.py path/to/config.yaml after.json
```

Compare the files:

```bash
uv run python tools/rng_fingerprint.py --compare before.json after.json
```

The command exits with status 0 when all recorded hashes match and status 1
when any output changed.

Use `--n-items` to change the default sample count of 32:

```bash
uv run python tools/rng_fingerprint.py \
  path/to/config.yaml fingerprint.json \
  --n-items 64
```

### Scope and limitations

- Use a real recipe that enables every block whose behavior must be preserved.
- The recipe's train metafile and referenced audio must be available.
- A fingerprint only covers the sampled items and enabled pipeline.
- Store temporary before/after JSON outside version control.
- An intentional behavior change should update tests or release notes instead
  of forcing the old fingerprint to pass.

### Measured classroom comparison

Use the original classroom omni ZIP from the [Centre for Digital Music, Queen Mary,
University of London](https://isophonics.net/content/room-impulse-response-data-set.html)
(CC BY-NC-SA). Cite Rebecca Stewart and Mark Sandler, “Database of Omnidirectional
and B-Format Impulse Responses”, IEEE ICASSP 2010. Keep recordings outside the repo.

```sh
python -m tools.evaluate_world_rir /path/to/classroomOmni.zip --all > classroom.json
```

The CLI checks the archive hash and reads 130 positions in memory one at a time.
Omit `--all` for a nine-position check. Both V2 runs use a 16 kHz impulse.
The advanced run enables order four, scattering and the modal crossover together.
The [diagram](https://isophonics.net/sites/isophonics.net/files/classroom_diag.jpg)
is approximated by a 9 × 7.5 × 3.5 m box with plasterboard and linoleum.
Assumptions include equal 1.5 m heights, an omni source at (4.5, 0.5),
grid origin (1.5, 1.85) and no furniture, recess or transducer response.

Broadband arrival is the largest magnitude within 1 ms of crossing 10% of peak.
Relative timing subtracts the offset at 30x00y to cancel recording latency.
Octave metrics use each band's own peak. Bias is simulated minus measured.
Inspect missing counts before interpreting MAE. Noise-compensated decay fits
can be unavailable when a recording lacks enough usable decay range.
