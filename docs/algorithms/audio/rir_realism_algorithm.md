# RIR implementation guide

繁體中文版本：[rir_realism_algorithm.zh-TW.md](rir_realism_algorithm.zh-TW.md)

This page maps the room impulse response (RIR) generation stack to the modules
that implement it and links the detailed page for each stage. CLI commands and
recipes live in the [RIR generation guide](../../../egs/rir_generation/README.md);
package layering and import boundaries live in
[RIR package layout](rir_package_layout.md).

## Pipeline

```text
RoomSceneV2 (dimensions, surface materials, environment, transducers, objects)
  ├─ Low-frequency backend   (modal / wave)                    ─┐
  ├─ High-frequency backend  (PathEvents [+ FDN] | image/ray)  ─┤
  └─ Causality clip, convention/energy check, LR4 crossover     ◄┘
       ├─ Optional: receiver array, FOA, BRIR (spatial renderer)
       └─ 32-bit float WAV + JSON sidecar → manifest → QC → release → loader
```

| Stage | Module | Reference |
|---|---|---|
| Data contracts, `HybridRIRConfig`, array layout | `puresound.audio.rir.contracts` | [Hybrid RIR](hybrid_rir.md) |
| Scene schema, material catalog, sampling | `puresound.audio.rir.scene` | [Scene schema](rir_scene_v2.md) |
| Air absorption, impedance, wave reference | `puresound.audio.rir.physics` | Below; [impedance priors](impedance_priors.md), [modal validation](modal_validation.md) |
| Coherent reflection paths | `puresound.audio.rir.path_events` | Below; [PathEvent choices & limits](path_event_audit.md) |
| Backends, crossover, coupling, spatial assembly | `puresound.audio.rir.render` | [Hybrid RIR](hybrid_rir.md), [late coupling](rir_late_coupling.md), [multiband FDN](multiband_fdn.md), [spatial RIR](spatial_rir.md) |
| Acoustic metrics and attribution | `puresound.audio.rir.metrics` | [RIR metrics](rir_metrics.md), [attribution](rir_attribution.md) |
| Measured-room calibration | `puresound.audio.rir.calibration` | [Measurement campaign](rir_measurement_campaign.md) |
| Bank format, QC, release, training loaders | `puresound.audio.rir.bank` | [Bank format](rir_bank_v2.md), [bank loaders](rir_bank.md) |

Training imports only `puresound.audio.rir.bank.loader`; generation, QC, and
packaging run offline.

## Scene representation

`RoomSceneV2` defines a room by its physical causes rather than a requested
RT60: seven-octave surface spectra (125 Hz – 8 kHz), area-weighted wall
patches (windows, doors), environment conditions (temperature, humidity,
pressure, derived sound speed), transducer poses/directivities/SPL, and interior
vertical-prism objects. Sabine octave RT60 predictions are derived from the
effective boundary losses. See [Scene schema](rir_scene_v2.md).

## Physics primitives

- **Atmospheric propagation (`physics/propagation.py`).** Computes ISO 9613-1
  attenuation in dB/m from temperature, relative humidity, and pressure.
  `minimum_phase_air_absorption_filter` designs a causal minimum-phase FIR (default
  65 taps from a 129-tap linear-phase prototype). `make_path_air_absorption_filter`
  interpolates adjacent 1 m FIRs per path distance (used by `v2` PathEvent
  rendering), while `apply_air_absorption` filters a channel at its direct-path
  distance. `air_adjusted_rt60_s` combines boundary decay with propagation loss:
  `60 / (60 / RT60 + a(f) · c)`.
- **Boundary impedance (`physics/impedance/`).** Passive rational admittance
  models (`FirstOrderRelaxationAdmittance`), phase-aware priors, impedance-tube
  reduction, measurement ingestion, and separable 3-D Robin eigenproblems. See
  [impedance priors](impedance_priors.md) and
  [impedance measurements](impedance_measurements.md).
- **Wave reference (`physics/wave/`).** A 3-D staggered-grid FDTD reference
  solver used to validate modal backends and calibrate the shared `1/r`
  free-field source convention (`source_convention.py`). See
  [modal validation](modal_validation.md).

## Path events

`puresound.audio.rir.path_events` keeps every geometric path explicit—travel
distance, fractional delay, ordered surface reflections, incidence cosines,
complex pressure gain spectrum, and optional frequency-dependent band gains—so
propagation delay and boundary phase are never double-counted:

| Step | Module | Behaviour |
|---|---|---|
| Image-source lattice | `generator.py` | Enumerates ordered shoebox images through `max_order` with angle-aware complex boundary gains; in `v2`, mirrors receivers within 0.30 m above an object top (`receiver_support_reflector`) |
| Boundary phase prior | `schema.py` | `material_absorption_relaxation_models` fits a passive one-pole `FirstOrderRelaxationAdmittance` to diffuse octave losses via the Paris relation (`v2`) or normal-incidence endpoints (`legacy`) |
| Object visibility & occlusion | `geometry.py`, `occlusion.py` | Hard segment-prism visibility (`puresound.closed_vertical_prism_segment_visibility.v1`) or continuous Fresnel–Kirchhoff third-octave screen attenuation (`occlusion_model="fresnel_kirchhoff"`) |
| Interactions | `interactions.py` | Object transmission and bounded knife-edge diffraction; `legacy` splits first-order wall reflections into `(1 − s)` specular and `s / N` scatter branches, while `v2` keeps wall reflections specular and delegates diffuse transport to the FDN |
| Directivity | `directivity.py` | First-order pressure patterns (`cardioid`, `hypercardioid`, `figure_eight`) and the Monson et al. (2012) measured octave-band talker pattern (`speech_human`) |
| Band filters | `band_filter.py` | Converts `PathEvent.band_gain` into a causal 128-tap minimum-phase FIR |
| Path rendering | `renderer.py`, `fractional_delay.py` | Renders events using `arrival_safe_sinc` in `v2` (40-tap causal FIR near direct arrival, 32-tap Kaiser sinc thereafter) or causal forward Lagrange (`legacy`), passive digital boundary filters, and per-path air absorption |

See [PathEvent choices and limits](path_event_audit.md) for trade-offs and
opt-in models, and [Moving-source rendering](dynamic_scene.md) for keyframed
trajectories (`render/dynamic.py`).

## Low-frequency backends

`puresound.audio.rir.render.low_frequency`:

| Backend | Class | Model |
|---|---|---|
| `pytard`, `pytard-cupy` | `GpuARDPytARDBackend`, `GpuARDPytARDCuPyBackend` | Integrates retained shoebox cosine modes (with continuous point evaluation and `4πc² / fs` unit-monopole scaling in `v2`, or voxel DCT + peak calibration in `legacy`) plus an optional global RT60 envelope |
| `pytard-material`, `pytard-cupy-material` | Same, `material_modal_damping=True` | Replaces the global RT60 envelope with per-mode damping derived from the room's surface materials ([Modal damping](modal_damping.md)) |
| `analytic`, `analytic-material` | `AnalyticModalLowFrequencyBackend` | Lightweight reciprocal rectangular-eigenfunction modal probe for tests and smoke checks |
| `analytic-impedance` | `ImpedanceModalLowFrequencyBackend` | Complex-impedance Robin modes from an explicit six-wall admittance configuration |

## High-frequency backends

`puresound.audio.rir.render.high_frequency`:

| Backend | Class | Model |
|---|---|---|
| `pyroomacoustics` | `PyroomacousticsHighFrequencyBackend` | Shoebox image sources + stochastic ray tracing from effective boundary spectra; removes constant filter latency (`v2`) or median direct offset (`legacy`) and applies post-hoc furniture attenuation/scatter (`obstacles.py`). Reproducible only when `set_rng_seed` pins both NumPy and libroom |
| `path-events-m3` | `PathEventHighFrequencyBackend` | Deterministic PathEvent rendering up to `max_order` with causal boundary filters, directivity, interactions, and air absorption |
| `path-events-m4` | `PathEventFDNHighFrequencyBackend` | PathEvent early field coupled to a deterministic multiband FDN late field ([Late coupling](rir_late_coupling.md), [Multiband FDN](multiband_fdn.md)) |

## Hybrid assembly

`render/hybrid.py::generate_hybrid_rir` orchestrates low and high rendering,
clips numerical precursors before `floor(d / c · fs)` (`render/crossover.py`),
applies `RoomSceneV2` transducer gains, optionally shares the coherent early
PathEvent field across the crossover when `v2` source conventions match, joins
both bands through a causal 4th-order Linkwitz–Riley crossover, applies a
raised-cosine-squared tail fade, and writes either `calibrated` or
`peak_normalized` float32 output. See [Hybrid RIR](hybrid_rir.md).

Synchronized receiver arrays, first-order Ambisonics (FOA), and binaural room
impulse responses (BRIRs) are rendered separately via
`render/spatial.py` ([Spatial RIR](spatial_rir.md)).

## Policy strings

Versioned policy strings are stamped into item metadata so every rendered RIR
records the exact physical model behind it:

| Policy | Scope |
|---|---|
| `rir_scene.v2`, `puresound-materials.v1` | Scene schema and material catalog |
| `puresound.iso9613_1.minimum_phase_direct.v2`, `puresound.iso9613_1.minimum_phase_path.v1` | Direct-distance and per-path air absorption FIRs |
| `puresound.causal_forward_lagrange.v1`, `puresound.causal_wideband_least_squares.v1`, `puresound.path_event_arrival_safe_sinc.v1` | PathEvent fractional-delay kernels |
| `puresound.material_absorption_relaxation_prior.v1`, `puresound.diffuse_absorption_relaxation_prior.v3` | Passive one-pole boundary priors |
| `puresound.closed_vertical_prism_segment_visibility.v1`, `puresound.fresnel_kirchhoff_screen.v1` | Object visibility and continuous occlusion |
| `puresound.dynamic_geometric_fdn.v2.1` | Moving-source renderer |
| `puresound.pytard.green_delta.v1` | Modal solver impulse excitation |
| `puresound.multiband_fdn.v2`, `puresound.path_event_fdn_coupling.v1` | Multiband FDN and early/late coupling |
| `puresound.spatial_room_rir.v1`, `puresound.spatial_late_field.v1`, `puresound.ambisonic_binaural_decoder.v1` | Spatial array, FOA, and BRIR rendering |
| `puresound.rir_bank.v2`, `puresound.m6_split.sha256_acoustic_space.v1`, `puresound.rir_bank_qc.physical.v1`, `puresound.rir_bank_qc.physical.v2`, `puresound.rir_bank_release.v1` | Bank manifest, room-disjoint splitting, QC, and release |
| `puresound.measured_time_origin.iso3382_onset_to_geometric_arrival.v1` | Measured-RIR time-origin alignment |
