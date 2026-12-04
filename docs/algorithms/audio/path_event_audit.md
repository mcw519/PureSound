# PathEvent design choices and modeling limits

Traditional Chinese: [path_event_audit.zh-TW.md](path_event_audit.zh-TW.md)

Design details, physical assumptions, and selectable options for
`puresound.audio.rir.path_events`, shared by the static PathEvent backends
(`path-events-m3`, `path-events-m4`), the [spatial renderer](spatial_rir.md),
and the [moving-source renderer](dynamic_scene.md).

## 1. Fractional-delay kernels

`path_events/renderer.py`, `path_events/fractional_delay.py`.

Evaluating a path arriving at continuous delay `τ · fs = N + μ` requires
choosing between strict pre-arrival support (zero samples before `N`) and flat
high-frequency magnitude/phase up to Nyquist:

| Method | Support start | Properties | Where used |
|---|---|---|---|
| `"lagrange"` (order 3) | `N` | Causal forward support; high-frequency roll-off/ripple varies with `μ` above `~0.4 × Nyquist` | `legacy` static PathEvents |
| `"causal_wideband"` (40 taps) | `N` | Causal constrained least-squares FIR matching the first four moments and transitioning smoothly to an all-pass target near Nyquist; controls phase and magnitude across the crossover | Near-direct paths in `"arrival_safe_sinc"` |
| `"windowed_sinc"` (32 taps, Kaiser `β = 6.0`) | `N − 15` | Flat within ±0.01 dB up to `0.875 × Nyquist` for every `μ`; symmetric kernel rings for 15 samples before `N` | Moving-source renderer and later paths in `"arrival_safe_sinc"` |
| `"arrival_safe_sinc"` | `≥ N_direct` | Uses `"causal_wideband"` for the direct path and reflections with `N − N_direct < 16`, and switches to `"windowed_sinc"` for all later reflections | `v2` static PathEvents (`PathEventHighFrequencyBackend`, `PathEventFDNHighFrequencyBackend`) |

Because `arrival_safe_sinc` switches based on `N − N_direct ≥ 16`, the full
RIR remains strictly zero before the geometric direct arrival bin `N_direct`
while giving all reflections ≥ 16 samples after direct arrival the flat
response of the windowed sinc. Pinned by `test/rir/test_rir_path_band_effects.py`.

## 2. Source and receiver directivity

`path_events/directivity.py`.

- **First-order patterns** (`cardioid`, `speech_cardioid`, `hypercardioid`,
  `figure_eight`): frequency-independent real gain
  `α + (1 − α) · (forward · direction)`. Note that `speech_cardioid` (`α = 0.5`)
  places an idealized `-∞ dB` null directly behind the talker at every frequency.
- **Measured speech directivity** (`speech_human`): horizontal-plane octave-band
  measurements from Monson, Hunter & Story (JASA 2012, Table I) across 125 Hz –
  8 kHz (interpolated in 15° steps and treated as axisymmetric around the mouth
  axis). Attached as a `PathBandGain` and realized as a 128-tap causal
  minimum-phase FIR (`path_events/band_filter.py`).

Supported by all PathEvent backends; `PyroomacousticsHighFrequencyBackend`
accepts only the first-order patterns and rejects `speech_human`. In
`generate_hybrid_rir.py --rir-algorithm v2` with a PathEvent high backend,
`speech_human` is the default `--source-directivity`.

## 3. Object occlusion, diffraction, and support reflection

`path_events/geometry.py`, `path_events/interactions.py`,
`path_events/occlusion.py`.

Two mutually exclusive models handle interior objects (`SceneObject` vertical
prisms):

| Option | Behaviour | Limits |
|---|---|---|
| `include_scene_interactions=True` (static default) | Hard visibility blocks intersecting reflections (`visible=False`). Blocked direct paths spawn a straight-through transmission path (`√Πτ`) and up to two shortest vertical-edge diffraction paths (`0.5 √(1 − α − τ) / √(1 + v²)` evaluated at 1 kHz) | Step discontinuity at shadow boundaries; ignores top-edge diffraction and frequency dependence of `v` |
| `occlusion_model="fresnel_kirchhoff"` (dynamic renderer, opt-in static) | Evaluates Babinet's rectangular-screen Fresnel–Kirchhoff diffraction on every leg of every path, octave-averaged over each third-octave center and realized as a continuous `PathBandGain` | Models each object as a thin rectangular screen; omits reflections off object side faces and overstates attenuation well below ~250 Hz |

**Receiver support reflection (`receiver_support_reflector`).** In `v2` static
PathEvents, when a receiver sits within `0.30 m` vertically above an object's
footprint, every arrival whose preceding leg comes from above `z_max` and hits
inside the footprint also generates one bounce off that top surface (via a
mirrored receiver). Because the top is treated as a locally reacting plane of
admittance derived from `min(1, α + τ)`, low frequencies whose first Fresnel
zone `√(λ · h / sin θ)` exceeds the tabletop are overstated relative to a
finite-plate wave solution.

## 4. Boundary admittance priors and wall scattering

`path_events/schema.py`, `path_events/interactions.py`.

- **Boundary phase prior.** Room materials supply scalar absorption and
  transmission spectra, which leave reflection phase undetermined.
  `material_absorption_relaxation_models` constructs a passive, causal one-pole
  admittance prior (`FirstOrderRelaxationAdmittance`):
  - `v2` interprets `min(1, α + τ)` as diffuse-incidence reflection loss,
    initializes via the Paris relation (bounded at the theoretical local-reaction
    maximum `≈ 0.9512` at `y ≈ 0.6382`), and fits the angle-integrated octave
    losses using 48-point Gauss–Legendre quadrature.
  - `legacy` sets real endpoints from normal-incidence `1 − α − τ` with
    relaxation at `reference_frequency_hz`.
- **Wall scattering.** In `v2`, `generate_scene_shoebox_path_events` disables
  PathEvent wall scattering (`include_scattering=False`) so specular early
  reflections keep full energy, while `PathEventFDNHighFrequencyBackend` models
  diffuse scattering in the late ray-transport / FDN stage. In `legacy`,
  `include_scattering=True` splits first-order wall reflections into `(1 − s)`
  specular and `N` deterministic `(s / N)` scatter branches, and applies
  `Π(1 − s_i)` retention to higher-order reflections without rendering their
  diffuse share.

## 5. Reflection order and FDN target completeness

`path_events/geometry.py`, `render/coupling.py`.

A finite `max_order` enumerates all shoebox images completely only up to the
closest omitted image on the `max_order + 1` shell
(`shoebox_first_image_above_order_distance`). Calling
`couple_path_event_rir_with_fdn` with too low a `max_order` (for example `0` or
`1`) leaves few or no events after the mixing transition; in `v2`, pass
`complete_until_sample` (as `PathEventFDNHighFrequencyBackend` does) so target
energies integrate only over the guaranteed-complete interval and extrapolate
analytically thereafter. The moving-source renderer derives its late field from a
second-order path field (`LATE_FIELD_ORDER = 2`) regardless of `max_order`.

Pinned by `test/rir/test_rir_path_band_effects.py` and
`test/rir/test_rir_path_events.py`.
