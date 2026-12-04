# RIR scene schema — `puresound.audio.rir.scene`

繁體中文版本：[rir_scene_v2.zh-TW.md](rir_scene_v2.zh-TW.md)

`RoomSceneV2` (schema string `rir_scene.v2`) describes a shoebox room by its
physical causes — geometry, surface materials, environment, transducers, and
furniture — rather than a requested RT60. Decay, propagation speed, and
transducer levels are derived from those causes, keeping every rendered RIR
traceable to a serializable physical scene.

## Scene types

| Type | Fields (units) |
|---|---|
| `MaterialSpectrum` | `center_frequencies_hz` (increasing), `values`, optional `uncertainty_std`; `at(f)` interpolates linearly in `log2(f)` and holds edge values |
| `SurfaceMaterial` | `absorption`, `scattering`, `transmission` spectra in `[0, 1]`; `provenance`; optional `impedance_real`, `impedance_imag` (Pa·s/m) |
| `SceneSurface` | One of the six boundaries (`west`, `east`, `south`, `north`, `floor`, `ceiling`); vertices (m); base `material_id`; `patches` |
| `SurfacePatch` | Area-weighted window, door, or finish patch: `role`, `area_fraction` in `[0, 1)`, `material_id` |
| `EnvironmentConfig` | `temperature_c` (−50..60), `relative_humidity_percent` (0..100), `pressure_pa`, `sound_speed_m_s` |
| `Pose` | `position_m` `[x, y, z]`, `orientation_ypr_deg` `[yaw, pitch, roll]` |
| `TransducerConfig` | `kind` (`"source"` / `"receiver"`), `pose`, `directivity_id`, `calibration_gain_db`, `power_db_spl_at_1m` (required for sources), `array_id`, `channel_index` |
| `SceneObject` | Vertical prism: `footprint` polygon (m), `z_min`, `z_max`, `material_id`, broadband `absorption`, `scattering`, `transmission` |
| `RoomSceneV2` | `scene_id`, `room_type`, `dimensions_m`, `surfaces`, `materials`, `environment`, `sources`, `receivers`, `objects`, `catalog_version` |

Construction validates six named boundaries, patch fractions summing strictly
below 1, all material references present, all objects inside the room, and no
transducer inside an object.

## Derived physical quantities

- **Sound speed.** When `sound_speed_m_s` is omitted,
  `c = 331.3 + 0.606 · T + 0.0124 · RH` m/s (`T` in °C, `RH` in %).
- **Effective boundary material (`effective_boundary_materials`).** Each wall
  and its patches collapse to one effective material by area weighting:
  absorption, scattering, and transmission use area-weighted means (and RSS
  uncertainties), while complex impedances mix via parallel surface admittance:

  ```text
  Y_eff = Σ_i  a_i / Z_i          (a_i = area fraction)
  Z_eff = 1 / Y_eff               (real part clamped to ≥ 0)
  ```

  If any patch or base material lacks impedance, effective impedance stays `None`.
- **Predicted octave RT60 (`predicted_octave_rt60_s`).** Sabine estimate per
  octave band, clipped to `[0.02, 20]` s:

  ```text
  RT60(f) = 24 ln(10) · V / (c · Σ_b S_b · loss_b(f))
  ```

  where `V` is room volume, `S_b` is boundary area, and `loss_b(f)` is
  `min(1, α_b(f) + τ_b(f))` when `include_transmission=True` (used by `v2`
  modal damping and FDN late targets) or `α_b(f)` otherwise. Sabine assumes a
  diffuse field and excludes furniture absorption, so it serves as metadata and
  a late-field target rather than an exact prediction in highly non-uniform rooms.
- **Compatibility `rt60`.** Median of the 500 Hz and 1 kHz absorption-only
  predictions, exposed so interfaces built for `HybridRIRScene` can read a
  `RoomSceneV2`.
- **Transducer gains (`transducer_channel_gains`).** Per source:
  `10^((power_db_spl_at_1m − reference_spl_db + receiver_calibration_gain_db) / 20)`,
  applied during `calibrated` hybrid rendering.

## Material catalog and correlated variation

`puresound.audio.rir.scene.materials` (`MATERIAL_CATALOG_VERSION = "puresound-materials.v1"`)
defines seven-octave spectra (`125 Hz – 8 kHz`) for common room finishes
(brickwork, plasterboard, wood lining, glass, doors, linoleum, carpets,
curtains, ceiling tiles, furniture). Absorption spectra are adapted from the
Pyroomacoustics database; scattering, transmission, and uncertainties are
engineering priors. No complex impedance is invented from absorption.

`ROOM_TYPE_RECIPES` defines weighted finish mixtures for `office`, `meeting_room`,
`classroom`, and `living_room`. `sample_materialized_shoebox` draws base
finishes, adds a window patch (6–22% of one wall) and door patch (2.5–7.5% of
another), and applies correlated logit perturbations:

```text
logit(α') = logit(α) + s · (0.22 · z_room + ε_level + ε_slope · u(f))
```

where `z_room ~ N(0, 1)` is shared across all room finishes, `ε_level ~ N(0, 0.18)`
and `ε_slope ~ N(0, 0.12)` vary per material, `u(f)` spans `[-1, 1]` across
bands, and `s` is `material_variation_scale` (scattering uses half the `z_room`
term).

## Sampling a scene

`sample_material_first_rir_scene(config, seed=...)` samples room geometry,
transducer coordinates, and furniture via `sample_hybrid_rir_scene(config)` and
attaches materials, environment (`18–25 °C`, `30–70 % RH`, `98–103 kPa`), and
source levels (`N(70, 2)` dB SPL per room plus `N(0, 1.5)` dB per source) via
`upgrade_hybrid_scene_to_v2`.

- **Source 3-D distance shells.** `sample_source_in_horizontal_shell` constrains
  the true **3-D Euclidean distance** between source and microphone to lie in
  `near_distance_range` (`0.35–0.95 m`) or `far_distance_range` (`2.05–5.5 m`),
  matching `channel_map["distance_m"]`. If the allowed source heights cannot
  reach within `max_dist` of the microphone (for example, a ceiling microphone in
  a tall room with a short near-distance cap), `sample_source_in_horizontal_shell`
  raises a `ValueError`.
- **Microphone placement (`mic_placement_weights`, `mic_surface_offset_range`).**
  Controls where the microphone sits: `free` (default, suspended inside
  `mic_height_range`), `table` (places a table underneath and positions the mic
  above it), `wall`, or `ceiling`. Distances from a table top or boundary are
  drawn log-uniformly from `mic_surface_offset_range` (`[0.01, 0.25]` m). When
  `mic_placement_weights` is `(("free", 1.0),)`, no extra RNG draws occur.
  In `generate_hybrid_rir.py`, all `table` placements in a room share one table
  and allow talkers to lean up to `0.3 m` over its edge. Table placement
  requires `--rir-algorithm v2` with a PathEvent high backend (`path-events-m3`
  or `path-events-m4`) so the tabletop reflection is rendered.
- **Close-talker orientation (`source_facing`).** When set to
  `(within_m, max_deg)` (default `0.35 90` in `generate_hybrid_rir.py --rir-algorithm v2`),
  any talker closer than `within_m` aims within a `max_deg` cone toward the
  microphone without altering the RNG stream of the rest of the scene.

In `generate_hybrid_rir.py`, `--scene-version v0` generates broadband
RT60-driven `HybridRIRScene`s, whereas `--scene-version v1` (the `generate_m6_bank.py`
default) generates `RoomSceneV2`s.

## How backends consume `RoomSceneV2`

| Backend | Consumed scene properties |
|---|---|
| `pyroomacoustics` | Effective boundary absorption/scattering, environment, first-order source directivity; interior furniture applied post-hoc via `obstacles.py` |
| `path-events-m3` | Explicit image-source paths with passive boundary priors, source/receiver directivity (including `speech_human`), table support bounce (`v2`), object visibility/transmission/diffraction, and per-path air absorption |
| `path-events-m4` | All PathEvent early features above plus a multiband FDN late field driven by `predicted_octave_rt60_s` + air absorption (and directional ray-energy transport for empty omnidirectional rooms in `v2`) |

Note: surface patches are area-weighted onto each wall face rather than placed
as sub-polygons, and receiver patterns are honored by PathEvent and spatial
backends.

## Serialization

`to_json()` / `from_json()` round-trip canonical `RoomSceneV2` scenes.
`to_metadata()` adds compatibility fields (`room_dim`, `rt60`, `mic_pos`,
`source_pos`, `source_labels`, `source_distances`, and `channel_map`) consumed
by QC and bank loaders. `load_room_scene(mapping)` parses `rir_scene.v2`
mappings and returns legacy mappings unchanged.
