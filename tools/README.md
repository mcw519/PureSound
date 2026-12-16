# Repository tools

These are standalone development and evaluation tools. They are kept in the
repository because they support reproducible maintenance, but they are not
imported by `puresound` and are not part of the runtime package.

| Tool | Use |
|---|---|
| [`evaluate_cavora.py`](evaluate_cavora.py) | [Compare spatial RIRs with Cavora simulations](#cavora-rir-450) |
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
The advanced run enables order four and the modal crossover together.
The [diagram](https://isophonics.net/sites/isophonics.net/files/classroom_diag.jpg)
is approximated by a 9 × 7.5 × 3.5 m box with plasterboard and linoleum.
Assumptions include equal 1.5 m heights, an omni source at (4.5, 0.5),
grid origin (1.5, 1.85) and no furniture, recess or transducer response.

Broadband arrival is the largest magnitude within 1 ms of crossing 10% of peak.
Relative timing subtracts the offset at 30x00y to cancel recording latency.
Octave metrics use each band's own peak. Bias is simulated minus measured.
Inspect missing counts before interpreting MAE. Noise-compensated decay fits
can be unavailable when a recording lacks enough usable decay range.

## Cavora RIR-450

Download the [test Parquet](https://huggingface.co/datasets/KEJIACT/Cavora-RIR/resolve/d3d33ddf9961f98dafa820068fa774f1fcd6dc84/releases/rir-450/parquet/test-00000-of-00001.parquet)
from [KEJIACT/Cavora-RIR](https://huggingface.co/datasets/KEJIACT/Cavora-RIR)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). This comparison
derives new metrics from simulated WAVs. It does not redistribute audio.

```sh
python -m tools.evaluate_cavora /tmp/test-00000-of-00001.parquet /tmp/cavora-report.json
```

For the test split the tool checks the release SHA-256 and remeasures all 30 WAVs.
Only nine omni channel-zero sources are paired. Fifteen horn presets and
six other source channels are excluded to avoid substituting a different
radiation pattern. Each of the three empty shoeboxes has one omni and
two cardioid receivers across its three paired examples. The asset ZIP
was checked separately for geometry. The pinned Parquet supplies the
dimensions, wall absorption and scattering, positions, receiver axes,
temperature, humidity, sound speed and seeds.

PureSound uses `render_room_scene_spatial_rir` at 48 kHz for 3 seconds
with order 3 early reflections and a selectable spatial FDN lower center. Both signals
use the nearest geometric arrival sample, a 2.5 ms DRR window, v2 fits
and no noise compensation. The published Cavora metrics use a separate
protocol. Bias is PureSound minus Cavora. Missing fits are excluded per
metric. This small simulator comparison cannot establish physical accuracy.

### Initial test results (500 Hz lower center)

| Metric | Pairs | Bias | MAE |
|---|---:|---:|---:|
| drr_db | 9 | +3.2131 | 3.2542 |
| c50_db | 9 | +5.0045 | 5.0045 |
| c80_db | 9 | +5.2265 | 5.2265 |
| edt_s | 8 | -0.0905 | 0.1062 |
| t20_s | 9 | -0.1793 | 0.1793 |
| t30_s | 9 | -0.2170 | 0.2170 |
| t20_125hz_s | 9 | -0.7568 | 0.7568 |
| t20_250hz_s | 9 | -0.5327 | 0.5327 |
| t20_500hz_s | 9 | -0.1860 | 0.1920 |
| t20_1000hz_s | 9 | -0.1973 | 0.2152 |
| t20_2000hz_s | 9 | -0.1943 | 0.1943 |
| t20_4000hz_s | 9 | -0.1314 | 0.1314 |
| t20_8000hz_s | 9 | -0.0534 | 0.1008 |

The corridor has the largest mean C50 difference (+10.25 dB). The
largest T20 gaps occur at 125 and 250 Hz, below the original spatial
FDN target centers of 500–4000 Hz. This comparison does not isolate a cause.
Use validation rooms for tuning and reserve new rooms for confirmation.

### Low-frequency spatial FDN comparison

The new spatial default includes 125 and 250 Hz. Pass
`minimum_fdn_center_hz=500` to the Python renderer for the original bands.
The standalone hybrid high-frequency backend is unchanged.

The [validation Parquet](https://huggingface.co/datasets/KEJIACT/Cavora-RIR/resolve/d3d33ddf9961f98dafa820068fa774f1fcd6dc84/releases/rir-450/parquet/validation-00000-of-00001.parquet)
contains 50 responses. We require six material entries and a volume
matching the bounding box, excluding the L-shaped and furnished office
geometries. Nine source-compatible pairs remain in the living room,
rectangular room and meeting room. Repeat for the test split above.
The test results are a recheck of previously inspected rooms.

```sh
for hz in 500 125; do
    python -m tools.evaluate_cavora /tmp/validation-00000-of-00001.parquet "/tmp/cavora-$hz.json" --minimum-fdn-center-hz "$hz" --tail-energy-policy terminal
done
```

Mean absolute T20 differences in milliseconds, nine pairs per split.
Each run uses the same input seeds. Changing the number of bands also
changes the assignment of random carriers and shared gain.

| Octave (Hz) | Validation old | Validation new | Test old | Test new |
|---|---:|---:|---:|---:|
| 125 | 797.8 | 79.3 | 756.8 | 163.4 |
| 250 | 451.6 | 56.9 | 532.7 | 213.7 |
| 500 | 109.5 | 63.0 | 192.0 | 178.9 |
| 1000 | 75.2 | 68.1 | 215.2 | 221.8 |
| 2000 | 98.0 | 98.1 | 194.3 | 181.3 |
| 4000 | 84.3 | 89.8 | 131.4 | 135.6 |
| 8000 | 37.1 | 37.2 | 100.8 | 104.9 |

### Spatial early and late energy

With the 125 Hz lower center fixed, compare the previous terminal-window
extrapolation and the new transition estimator on either split.

```sh
for policy in terminal transition; do
    python -m tools.evaluate_cavora /tmp/validation-00000-of-00001.parquet "/tmp/$policy.json" --tail-energy-policy "$policy"
done
```

The transition policy measures coherent energy under the squared cosine
taper. It divides by the fraction of an exponential energy envelope retained
under that taper, using the median material RT60 and the actual record length.
The finite rendered tail sets a lower bound. Silent windows and windows
shorter than one cycle of the lowest target band use the terminal policy.
A single gain per array still accounts for coherent/diffuse interference.
Use `tail_energy_policy="terminal"` to reproduce the previous renderer.

Mean absolute differences against Cavora for nine pairs per split
(eight test pairs for EDT), terminal → transition. Validation informed
the estimator choice. The test rooms were previously inspected.

| Metric | Validation | Test |
|---|---:|---:|
| DRR (dB) | 1.62 → 1.37 | 3.23 → 2.98 |
| C50 (dB) | 2.57 → 1.59 | 4.61 → 3.33 |
| C80 (dB) | 2.23 → 1.40 | 4.57 → 3.51 |
| EDT (ms) | 104 → 76 | 91 → 89 |
| T20 (ms) | 56 → 48 | 174 → 150 |
| T30 (ms) | 92 → 82 | 200 → 179 |
| T20 at 125 Hz (ms) | 79 → 89 | 163 → 168 |
| T20 at 250 Hz (ms) | 57 → 57 | 214 → 235 |

A few strong reflections can dominate the estimated power. Meeting-room
C50 MAE rose from 3.11 to 3.44 dB on validation. Corridor C50 MAE fell
from 10.06 to 7.12 dB on test and remains the largest discrepancy.

### Corridor reflection order

The original Cavora benchmark fixes order 3 to match the dataset's image
order. The spatial renderer previously defaulted to order 4. Explicit
orders still take precedence. Automatic order uses the geometry of
object-free shoeboxes with a horizontal long-to-short ratio of at least
3. For every receiver and the FOA centroid, the first omitted image must
be farther away than the direct distance plus sound speed times mixing
time, unless the shared order reaches 10. This covers image centers up to
the nominal mixing time, subject to the generator's edge exclusions.
Metadata reports the selected order and whether the cap limited coverage.
The aspect threshold and cap are engineering choices. Additional image
paths cost CPU time. This change leaves directional late decay unchanged.

Use the four original [training shards](https://huggingface.co/datasets/KEJIACT/Cavora-RIR/tree/d3d33ddf9961f98dafa820068fa774f1fcd6dc84/releases/rir-450/parquet)
in one directory with their original names. The tool verifies all four
hashes. Validation contains no corridors. Compare the four training
corridors (12 pairs) and the previously inspected test corridor (3 pairs)
separately. Keep the 125 Hz lower center and transition estimator fixed.

```sh
for order in 3 4 auto; do
    python -m tools.evaluate_cavora /tmp/train "/tmp/train-$order.json" --corridors --order "$order"
    python -m tools.evaluate_cavora /tmp/test-00000-of-00001.parquet "/tmp/test-$order.json" --corridors --order "$order"
done
```

| Split | Order | C50 MAE (dB) | C80 MAE (dB) | DRR MAE (dB) | T20 MAE (ms) |
|---|---|---:|---:|---:|---:|
| Train | 3 | 4.24 | 5.05 | 4.21 | 88 |
| Train | 4 | 3.10 | 4.16 | 3.59 | 76 |
| Train | Auto | 1.82 | 2.80 | 2.99 | 71 |
| Test | 3 | 7.12 | 7.26 | 6.25 | 217 |
| Test | 4 | 5.15 | 5.30 | 4.72 | 151 |
| Test | Auto | 1.73 | 1.60 | 2.56 | 128 |

The test orders were 5, 6 and 9. At 13 m the signed C50 difference changed
from +9.95 dB at order 4 to −0.78 dB. At 1 m it changed from −2.91 to
−3.17 dB. These simulation comparisons do not establish real-room accuracy.
