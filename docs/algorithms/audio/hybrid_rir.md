# Hybrid RIR rendering — `puresound.audio.rir.render.hybrid`

繁體中文版本：[hybrid_rir.zh-TW.md](hybrid_rir.zh-TW.md)

`generate_hybrid_rir` renders one room impulse response per source by solving
the low band with a wave/modal solver and the high band with a geometric
solver, then joining the two through a causal crossover. A map of the surrounding
modules is in the [RIR implementation guide](rir_realism_algorithm.md).

## Why split into two bands

At low frequencies a room behaves as discrete standing-wave modes that geometric
acoustics (image sources and rays) cannot represent, whereas a wave or modal
solver models them directly. Above the Schroeder frequency the modal density is
high enough for geometric acoustics to be accurate, while wave grids become
prohibitively expensive (cost scales roughly with the cube of the upper
frequency). Splitting the band applies each solver only where it is accurate and
practical.

## Usage

```python
from puresound.audio.rir.contracts import HybridRIRConfig
from puresound.audio.rir.render.high_frequency import PathEventFDNHighFrequencyBackend
from puresound.audio.rir.render.hybrid import generate_hybrid_rir
from puresound.audio.rir.render.low_frequency import GpuARDPytARDBackend
from puresound.audio.rir.scene.sampling import sample_material_first_rir_scene

config = HybridRIRConfig(
    sample_rate=16000,
    duration=1.6,
    output_mode="calibrated",
    rir_algorithm="v2",
)
scene = sample_material_first_rir_scene(config, seed=1337)
rir, metadata = generate_hybrid_rir(
    config,
    scene=scene,
    low_backend=GpuARDPytARDBackend(material_modal_damping=True),
    high_backend=PathEventFDNHighFrequencyBackend(),
)
# rir: torch.float32 [num_sources, num_samples]; metadata: JSON-safe dict
```

Any object implementing `simulate(scene, config) -> np.ndarray [num_sources, samples]`
satisfies `RIRBackend` (`render/backend.py`). When `scene` is a `RoomSceneV2`,
it must have `config.num_sources` sources and exactly one receiver;
multi-receiver arrays use the [spatial renderer](spatial_rir.md). For a
`RoomSceneV2`, the physical sound speed comes from `scene.environment.sound_speed_m_s`
rather than `HybridRIRConfig.sound_speed`.

## Configuration

`HybridRIRConfig` (`puresound.audio.rir.contracts`) holds both scene-sampling
ranges and rendering parameters:

| Field | Default | Meaning |
|---|---|---|
| `rir_algorithm` | `"legacy"` | `"v2"` for the physical rendering pipeline; `"legacy"` to preserve existing bank reproduction |
| `sample_rate` | 48000 | Output sample rate, Hz |
| `duration` | 1.5 | Output length, s |
| `low_fmin_hz`, `low_fmax_hz` | 20, 1000 | Target frequency span of the low backend, Hz |
| `crossover_hz` | 1000 | Linkwitz–Riley crossover frequency, Hz |
| `match_crossover_energy` | `True` | Scale the low band to the high band around the crossover when source conventions differ |
| `crossover_match_band_hz` | `None` | Match measurement band; `None` uses `[0.7, 1.3] × crossover_hz` |
| `crossover_match_target_db` | 0.0 | Target low-to-high RMS ratio in the match band, dB |
| `crossover_match_gain_range` | `(1e-4, 8.0)` | Clamp on the low-band match gain |
| `preserve_source_convention_at_crossover` | `True` | Skip RMS rescaling when the low backend already matches the high band's `1/r` pressure scale |
| `tail_fade_ms` | 20 | Raised-cosine-squared fade-out at the end of the RIR, ms |
| `output_mode` | `"peak_normalized"` | `"peak_normalized"` or `"calibrated"` |
| `normalize_peak` | 0.98 | Peak target when `output_mode="peak_normalized"` |
| `calibrated_reference_source_spl_db` | 94 | Reference source SPL at 1 m for `RoomSceneV2` transducer gains, dB |
| `record_realized_metrics` | `False` | Compute and store `analyze_rir` metrics per channel |
| `num_near_sources`, `num_far_sources` | 2, 3 | Channel count is their sum |

## Rendering algorithm (`rir_algorithm="v2"`)

### 1. Low band and unit-monopole calibration

The low backend renders each source channel and `clip_rir_before_physical_arrival`
zeroes all samples strictly before `floor(d / c · fs)` so finite modal truncation
cannot leave a pre-arrival precursor.

With `GpuARDPytARDBackend` (CPU or CuPy):

- **Continuous modal evaluation.** Cosine eigenfunctions of the shoebox room are
  evaluated directly at the continuous source and receiver coordinates (clipped
  strictly inside the room walls) rather than quantized to voxel centers. The
  retained axis limits target `max(low_fmax_hz, 2 × crossover_hz)` capped by the
  internal Nyquist frequency (`low_sample_rate / 2 − 1`), using `div_axis =
  min(wanted, nyquist) + 1` modes per axis with no spatial CFL restriction. Modes
  whose 3-D frequency meets or exceeds internal Nyquist (`ω Δt ≥ π`) and the
  spatially uniform `(0, 0, 0)` mode are excluded (for a velocity impulse in a
  closed Neumann cavity, the uniform mode produces a non-physical linear pressure
  ramp `4πc²n / (fs²V)`).
- **Excitation and projection.** The solver injects a single causal unit velocity
  sample at `t = 0` (`PYTARD_EXCITATION_POLICY = "puresound.pytard.green_delta.v1"`),
  scaling each mode by `dt · r · sinc(ω_d dt / π)` and modal norm `8 · Π div / V`.
  On CPU for unit-sample impulses without pressure-field capture, `_project_modal_impulse_fft`
  evaluates the damped modal sinusoids in time blocks on a 4× padded IFFT grid
  with a 16-term Taylor expansion around the nearest FFT bin (keeping truncation
  error per unit modal weight below `2 × 10⁻¹⁵`). General excitations, nearly
  degenerate poles, pressure-field captures, and CuPy runs execute the exact
  time-domain modal recurrence instead.
- **Physical pressure calibration.** When `calibrate_output=True`, the response is
  resampled to `config.sample_rate` (`resample_poly`) and multiplied by
  `4πc² / fs_output`, matching the `1/r` unit-monopole direct-path convention used
  by geometric acoustics (`direct_path_source_convention_matched: True`). Without
  material damping, an optional RT60 envelope decays exponentially from the
  geometric arrival `round(d / c · fs)`.

### 2. High band

The high backend renders each source channel over the full RIR length:

- **PathEvent backends (`path-events-m3`, `path-events-m4`).**
  - *Fractional delays:* `arrival_safe_sinc` renders the direct arrival and any
    reflection starting within 15 samples of the direct-arrival bin using a causal
    40-tap moment-constrained FIR (`causal_wideband_kernel`), and uses a 32-tap
    Kaiser-windowed sinc (`β = 6.0`) for all later arrivals so no pre-ringing
    crosses `floor(d / c · fs)`.
  - *Boundary phase prior:* `material_absorption_relaxation_models` combines wall
    absorption and outward transmission as diffuse reflection loss and fits a
    passive one-pole admittance (`FirstOrderRelaxationAdmittance`) across octave
    centers via the Paris relation.
  - *Air absorption:* `make_path_air_absorption_filter` interpolates causal
    minimum-phase ISO 9613-1 FIRs between 1 m grid points at each path's exact
    travel distance. With `path-events-m4`, the FDN late decay incorporates both
    material loss and atmospheric attenuation per second of propagation.
- **Pyroomacoustics backend (`pyroomacoustics`).** Removes its published constant
  fractional-delay latency `frac_delay_length // 2` before trimming and applies
  `clip_rir_before_physical_arrival`, followed by post-hoc obstacle attenuation
  and scatter (`obstacles.py`).

### 3. Transducer gains (`RoomSceneV2`)

Both bands are multiplied per channel by:

```text
g_ch = 10^((L_src − L_ref + G_rx) / 20)
```

where `L_src` is the source `power_db_spl_at_1m`, `L_ref` is
`calibrated_reference_source_spl_db`, and `G_rx` is the receiver `calibration_gain_db`.

### 4. Source-convention preservation vs energy matching

When the low backend reports `direct_path_source_convention_matched=True` and
`preserve_source_convention_at_crossover=True`, the calibrated `1/r` low-band
level is preserved as-is; if `match_crossover_energy=True`, metadata still logs
`unapplied_low_band_rms_gain_by_channel` as a diagnostic. Otherwise,
`match_low_band_to_high_band` computes a per-channel RMS gain over
`effective_crossover_match_band` (`[0.7, 1.3] × crossover_hz` by default) using
the same bandpass filter on both unfiltered inputs, clamps it to
`crossover_match_gain_range`, and scales the low input before the crossover.

### 5. Coherent early sharing and Linkwitz–Riley crossover

- **Coherent early field sharing.** When `GpuARDPytARDBackend` (`amplitude=1.0`,
  convention matched, no RMS rescaling) is paired with a `PathEventHighFrequencyBackend`
  on a `RoomSceneV2` without energy matching, `_share_coherent_early_field` shares
  the exact broadband early PathEvent pressure across both crossover inputs—up to
  the FDN transition start (or 16 ms after direct arrival for static `path-events-m3`),
  provided `max_order` covers all image sources whose windowed-sinc support reaches
  that window (`shoebox_order_within_radius`). For empty rooms with omnidirectional
  transducers and complete reflection orders (and no excluded edge/corner images)
  through the FDN crossfade, both branches share the weighted PathEvent pressure
  `gP` across the entire transition: the low input carries `gP + (1 − g)M` and
  the high input carries `gP + D` (with `M` the modal pressure and `D` the FDN
  diffuse component). Otherwise, the shared prefix blends back to `M` over a
  4 ms raised-cosine taper. `bands.low.coherent_early` records the method and
  any fallback reason per channel.
- **Linkwitz–Riley 4th-order crossover.** Both bands are filtered causally
  (`sosfilt`) by a cascaded 2nd-order Butterworth low-pass and high-pass pair at
  `crossover_hz` and summed. Because a causal LR4 pair sums to an all-pass for
  identical inputs, the shared coherent early pressure passes through without
  magnitude distortion or phase mismatch. Physical backend timing is kept
  directly without heuristic phase-shift fitting (which can mistake finite
  modal bandwidth in short windows for latency). Metadata records
  `interference_db_at_crossover_by_channel` before the tail fade.

### 6. Tail fade and output calibration

The final `tail_fade_ms` samples are multiplied by a raised-cosine-squared window
reaching zero at the last sample. Under `output_mode="peak_normalized"`, the
entire multi-channel RIR is scaled uniformly so `max |h| = normalize_peak`; under
`"calibrated"`, no normalization is applied so amplitudes preserve SPL, distance,
and cross-room level differences.

## Backends

| CLI name | Class | Notes |
|---|---|---|
| `pytard` | `GpuARDPytARDBackend` | CPU modal solver with broadband RT60 envelope |
| `pytard-material` | Same, `material_modal_damping=True` | Per-mode surface material damping ([modal damping](modal_damping.md)); requires `RoomSceneV2` |
| `pytard-cupy`, `pytard-cupy-material` | `GpuARDPytARDCuPyBackend` | GPU variant via CuPy |
| `analytic`, `analytic-material` | `AnalyticModalLowFrequencyBackend` | Fast rectangular-mode probe for tests and smoke runs |
| `analytic-impedance` | `ImpedanceModalLowFrequencyBackend` | Complex-impedance modes from an explicit boundary JSON ([impedance measurements](impedance_measurements.md)) |
| `pyroomacoustics` | `PyroomacousticsHighFrequencyBackend` | Image sources + ray tracing (20,000 rays); requires `set_rng_seed` for bit reproducibility |
| `path-events-m3` | `PathEventHighFrequencyBackend` | Coherent PathEvents with boundary filters, directivity, air absorption, and object visibility |
| `path-events-m4` | `PathEventFDNHighFrequencyBackend` | PathEvent early field + multiband FDN late field ([late coupling](rir_late_coupling.md)) |

Self-contained `v2` `pytard*`, `analytic*`, and `path-events-*` backends require
no external solver checkout; `legacy` `pytard*` reads grid parameters from a
local [pytARD](../../../puresound/third_party/README.md) checkout pointed to by
`PURESOUND_PYTARD_ROOT`.

## Causality and metadata

Every rendered RIR enforces zero energy strictly before `floor(d / c · fs)` on
each channel while keeping the arrival sample itself: the low band is clipped
before the causal low-pass, PathEvent kernels are arrival-safe, the FDN leaves
pre-transition samples untouched, and `RIRArray.violates_causality` verifies the
same boundary from the consumer side. Use `resolve_sound_speed(metadata)` to get
the authoritative sound speed (`scene.environment.sound_speed_m_s`, falling back
to `config.sound_speed`). Reference checks against exact rigid-wall image sources
and full-room wave solutions live in `test/rir/test_rir_modal_reference.py`,
`test/rir/test_rir_crossover_phase.py`, and
`test/rir/test_rir_directional_early_field.py`.

## Legacy compatibility (`rir_algorithm="legacy"`)

The default `rir_algorithm="legacy"` preserves bit-reproducible behavior for
existing banks:

| Aspect | `v2` | `legacy` |
|---|---|---|
| Low-band modal solver | Continuous cosine eigenfunctions, `4πc² / fs` monopole calibration, no spatial CFL cap | Voxel DCT-II grid (requires `PURESOUND_PYTARD_ROOT`), spatial CFL limit, peak-calibrated (`calibration_peak`) |
| Crossover energy match | Skipped when source conventions match; otherwise measured on unfiltered inputs | Always applied when `match_crossover_energy=True`, measured on post-LR-filter signals |
| Coherent early sharing | Shares PathEvent early pressure across both branches when conventions match | Independent low/high inputs |
| PathEvent fractional delay | `arrival_safe_sinc` (40-tap causal FIR + 32-tap Kaiser sinc) | 3rd-order causal forward Lagrange |
| Pyroomacoustics alignment | Removes known `frac_delay_length // 2` latency then clips at `floor(d / c · fs)` | Estimates median peak crossing shift then clips |
