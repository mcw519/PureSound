# Moving-source rendering — `puresound.audio.rir.render.dynamic`

Traditional Chinese: [dynamic_scene.zh-TW.md](dynamic_scene.zh-TW.md)

Renders a `DynamicSceneSpec` (`puresound.audio.rir.scene.dynamic`): a static
`RoomSceneV2` room, one mono microphone (fixed in Legacy, optionally moving in V2) and up to eight sources — target
talkers, other talkers and noise — each standing still or moving along
keyframed trajectories. It produces the microphone mixture, per-source stems
and three evaluation references. The web workbench's
[Acoustic world](../../usage/world.md) screen is built on it.

Legacy uses `puresound.dynamic_geometric_fdn.v2.1`. V2 uses `puresound.dynamic_geometric_fdn.v2.4` for the updated specular and diffraction paths. When enabled, `hybrid_modal.model` identifies the rigid-room amplitude scaling as `moving_analytic_modal.v2`. The independent `reference_policy` records `puresound.acoustic_reference.v1` for ideal capture or `puresound.device_linear_reference.v2` for device filtering with the mixture’s gain. The microphone input retains its own `device_policy`.

```python
from puresound.audio.rir.scene.world_presets import world_preset
from puresound.audio.rir.render.dynamic import render_dynamic_scene

scene = world_preset("approach", seed=4)
render = render_dynamic_scene(scene, assets)  # asset_id -> 16 kHz mono array
render.mixture, render.stems, render.references["target"], render.references["near"]
```

## Scenes and roles

A `DynamicSceneSpec` (schema `puresound.dynamic_scene.v2`) holds 1 to 8 sources
(`MAX_SOURCES`), each a `DynamicSource` with a role:

| Role | Meaning | Directivity of its room transducer |
| --- | --- | --- |
| `target` | a talker the model should keep | `speech_human` |
| `interferer` | another talker | `speech_human` |
| `noise` | a noise source | `omnidirectional` |

The microphone pattern may be omnidirectional, cardioid, supercardioid,
hypercardioid or figure-eight. `supercardioid` uses the real first-order
pressure pattern with coefficient 0.37. The speech-human source pattern uses
frequency-dependent horizontal measurements with an axisymmetric elevation
approximation.

The renderer reads directivity from the room transducer; presets and the web
editor set it from the role. Every source follows its keyframes, and a single
keyframe means it stands still — noise included. The speed, wall, obstacle
and microphone-distance checks apply to every source. `reference_rir` chooses
what the references keep (below).

Speech plays complete clips only. With `repeat`, a talker plays as many whole
clips as fit and is then quiet, while propagation and reverberation still render
over the remaining time; a clip that cannot fit once is rejected. Noise may fill
a partial final cycle.

A source trajectory can be `linear` (the default), `cubic_hermite` or
`minimum_jerk`. The latter two ease each keyframe segment along its straight
line with zero velocity at both ends; minimum jerk also has zero endpoint
acceleration. They therefore stop at every keyframe. The peak speed factor
relative to linear motion is 1.5 and 1.875 respectively, and scene validation
uses this peak when enforcing the 2 m/s limit. Older scenes without this field
retain linear motion.

A V2 scene may add receiver keyframes. The receiver starts at its room pose,
then follows linear position and orientation interpolation. Receiver points
must remain inside the room, avoid obstacles, and stay within 2 m/s. Source to
receiver separation is checked over the shared trajectory intervals. The
renderer iteratively solves propagation time using receiver position at the
arrival time. Path-filter gains and obstacle insertion loss still use the
receiver pose at direct-path arrival as an approximation for reflected paths.

A scene in the older `puresound.dynamic_scene.v1` schema (`fixed_source_id` and
the roles `speech` / `noise`) converts on read: the fixed talker becomes
`target`, the other talkers `interferer`, and the reference type is `early`.

## Signal model

Every coherent path `p` — the direct sound and each image reflection up to
`max_order` (≤ 2) — is a short **path filter** `h_p` followed by a **travel
time** `τ_p`. A sample emitted at time `e` arrives at `e + τ_p(e)`:

```
y(t) = Σ_p  (h_p,e ∗ s)(e)   at   t = e + τ_p(e)
```

`h_p,e` is evaluated at the source's pose at the *emission* time `e`: spherical
spreading, source directivity, the receiver pattern, wall reflection filters
and obstacle insertion loss. Keeping the filter free of delay and moving the
delay into a continuous time map is what lets a path change length without
the comb filtering and double arrivals that cross-fading delayed impulse
responses produces; Doppler shift follows from the time map itself.

| Grid | Step | What is evaluated |
| --- | --- | --- |
| Geometry | 10 ms (plus every keyframe instant) | Pose, distance, near weight, travel time of every path |
| Path filter | 40 ms (plus keyframes and the last frame) | Path events, wall filters, directivity, occlusion |

Filter taps interpolate linearly in time. A shoebox image is an affine
function of source position, so eased trajectories interpolate image positions
by the fraction of distance travelled along each segment.

Optional V2 adaptive sampling starts with a 5 ms grid during motion and the
configured geometry step during holds. Travel-time curvature, displacement,
turning and screen visibility can trigger subdivision. Filter frames retain
keyframes and detected screen crossings. Testing endpoints and midpoints can
miss a narrow shadow between probes.

Extra direct-ray screen samples leave the reflection grid unchanged. For
Fresnel filters the renderer compares each intermediate FIR with the linear
estimate from neighbouring anchors. It uses the estimate only if all those
responses are nonzero and each relative L2 error is at most 0.0001.
Keyframes remain exact.

Shoebox paths use type and image order to stay continuous when the order of
two wall hits swaps. Object and support reflections without an image order
use their event IDs so distinct reflections cannot overwrite each other.

For moving receivers, each path's travel time is solved iteratively from the
source emission pose and receiver arrival pose. The receiver pose used for path
filter directivity and occlusion is the direct-path arrival pose, an
approximation for reflected paths whose arrival times differ.

## Time-varying filtering

Segment `j` between two update frames cross-fades the outputs of the filters
at its ends. Filtering is linear in the taps, so this equals filtering with
linearly interpolated taps. All segments are processed with one batched
overlap-save FFT per input signal (`_SegmentFilter`); a source that never
moves is a plain FFT convolution.

### Fractional travel time

Output sample `r` reads the emission instant `e` solving `e + τ(e) = r`. That
read is a fractional delay. A Kaiser-windowed sinc (32 taps, β = 6;
`path_events/fractional_delay.py`) keeps the magnitude within 0.01 dB up to
7 kHz for every fraction (Laakso et al., "Splitting the unit delay", IEEE
Signal Processing Magazine, 1996). Low-order interpolators lose high
frequencies by an amount that depends on the fractional part:

| Interpolator | 4 kHz | 6 kHz | 7 kHz |
| --- | --- | --- | --- |
| Linear | 0 … −3.0 dB | 0 … −8.3 dB | 0 … −14.2 dB |
| Causal 3rd-order Lagrange (static renderer default) | −0.1 … +0.7 dB | −3.2 … +1.3 dB | −8.4 … +1.4 dB |
| Windowed sinc, 32 taps | ±0.01 dB | ±0.01 dB | ±0.01 dB |

For a moving source the fraction cycles at `v / c · fs` Hz (47 Hz at 1 m/s), so
the spread in the table becomes amplitude modulation of the high band; with
the sinc it is gone (measured 0.00 dB peak to peak at 6 kHz). The symmetric
kernel rings for 15 samples (< 1 ms) before an arrival. No Doppler amplitude
factor is applied; at Mach < 0.006 it is below 0.05 dB.

## Source directivity

Talkers in the presets use `speech_human`: horizontal-plane octave-band
levels of normal-level speech, 0–180° in 15° steps, from Monson, Hunter &
Story, "Horizontal directivity of low- and high-frequency energy in speech and
singing", JASA 132(1), 433–441 (2012), Table I. Relative to the mouth axis:

| Angle | 125 Hz | 500 Hz | 1 kHz | 2 kHz | 4 kHz | 8 kHz |
| --- | --- | --- | --- | --- | --- | --- |
| 90° | −1.6 | −1.6 | −1.6 | −7.0 | −6.3 | −8.7 |
| 180° | −3.6 | −5.9 | −6.3 | −13.1 | −18.9 | −26.3 |

The pattern is treated as symmetric about the mouth axis (elevation reuses the
horizontal data). It travels with each path as a `PathBandGain` and is applied
as a minimum-phase FIR (`path_events/band_filter.py`).
`speech_cardioid` is an ideal frequency-independent cardioid with a null
directly behind; scenes that name it still render it.

## Obstacles

Objects attenuate paths continuously instead of switching them off
(`occlusion_model="fresnel_kirchhoff"`, `path_events/occlusion.py`). Each
object is an opaque rectangular screen seen from each path leg; by Babinet's
principle the field behind it is

```
U / U0 = 1 − (1 − t) · [F(a2) − F(a1)] · [F(b2) − F(b1)] / (2j),   F(v) = C(v) + j S(v)
```

with the screen's extent `[a1, a2] × [b1, b2]` in Fresnel units
`v = h · sqrt(2 (d1 + d2) / (λ d1 d2))` and `t = sqrt(SceneObject.transmission)`
(Born & Wolf, *Principles of Optics*, §8.7–8.9; Pierce, *Acoustics*, ch. 9). It
gives −6 dB on the shadow boundary, more loss at higher frequency and deeper in
the shadow, and is continuous across the boundary. An object standing on the
floor or reaching the ceiling cannot be passed below or above it. The gain at
each third-octave centre is the octave-averaged energy, so interference nulls
between the three edges do not become notches sliding through the spectrum.

In the "occlusion" preset (0.4 × 0.8 m screen, 2 m high) the direct sound
behind the screen loses 2.4–7.3 dB at 250 Hz (more near the shadow's edges
than behind its middle), 6–16 dB at 1 kHz, 6–19 dB at 4 kHz and 6–24 dB at
8 kHz (less near the edges). While the talker walks behind it the loss changes
by at most 0.1 dB per 50 ms at 250 Hz and 5 dB at 8 kHz, where the shadow's
edge is sharpest. Limits: the object is a thin screen (thick objects attenuate somewhat
more), reflections from the object's faces are not modelled, and Kirchhoff
theory overstates the effect of objects much smaller than the wavelength, so
the loss below about 250 Hz is an upper bound.

### Spectral obstacle materials

Set `use_material_spectrum: true` on a V2 obstacle to use its assigned
`material_id` instead of its broadband coefficients. At each frequency let
A be absorption, T transmission and s scattering. The unit incident energy
splits into A, T, specular (1 − A − T)(1 − s), and diffuse (1 − A − T)s.
The absorption and transmission grids may differ. Their sum is affine in
log frequency between adjacent knots of the combined grids, so checking
A + T ≤ 1 at all knots also bounds the intervals. Older overfull surface
records retain saturated reflection loss. New spectral obstacles reject them.

The Fresnel screen uses t(f) = √T(f). Discrete transmission multiplies the
intersected objects' **energy** transmissions before taking a square root.
The event stores peak energy and a relative band pressure gain, so a null
at one reference frequency cannot suppress the whole path. The edge model
uses the reflected budget, and a supporting tabletop retains the 1 kHz
admittance approximation. This balance applies locally at a material. It
does not imply that pressure at a receiver sums incoherently or that all
diffuse energy is delivered to that receiver.

### Optional V2 path models

V2 wall reflections are specular at every order. Splitting a reflection into
a specular path and nearby diffuse branches is not offered: the branches
arrive within about a millisecond and add as pressure, so the band energy of
one wall moved by +3.8 to −4.0 dB with the preset materials, and the share
removed from higher orders reached no path. Scattering coefficients still act
on the directional decay of the late field.

`occlusion="prism"` uses a 3-D visibility graph of free prism edges and keeps
up to two shortest distinct detours around a blocked direct ray. Contacts can
span multiple objects. Each detour is one equivalent knife edge: the Fresnel
half-plane field at the excess length of the whole detour, scaled by the share
the objects do not transmit. Two detours around a thin screen add to its
Fresnel-Kirchhoff field. Delays use the entire polyline. A
candidate point per edge approximates the shortest path at skew incidence.
This model omits wedge phase and higher-order diffraction of reflected paths.

`speech_body_3d` applies an analytic torso shadow to the octave-band mouth
pattern. An upright ellipsoid follows yaw. Pitch tilts the mouth independently.
The assumed centre relative to the mouth is (−0.10, 0, −0.40) m and the radii
are (0.17, 0.23, 0.25) m. The shadow grows with squared ray coverage and
f²/(f² + f₀²), where f₀ = 343/(2π × 0.1) Hz. Maximum loss approaches 12 dB.
These parameters are illustrative. The horizontal plane retains the original
measurements. There is no model of torso reflection or personalized anatomy.

## Late field

The diffuse field is the project's energy-matched PathEvent–FDN coupling
([early/late coupling](rir_late_coupling.md)), so a moving scene and a static
render of the same room agree. For a pose the static PathEvent RIR
(second order, windowed-sinc delays) is coupled to a multiband FDN whose tail
energy follows the octave RT60 of the materials plus air absorption (the
target of the static FDN backends), and its diffuse component, re-timed to start
at the direct arrival, becomes that pose's late response `L_k`. Coherent paths
fade out with the coupling's equal-power weight between 16 and 32 ms after the
direct sound, evaluated per tap from each tap's arrival time.

Responses are computed at every keyframe and at evenly spaced poses between
two keyframes, so neighbours are at most 1 m and 45° apart. An emitted sample
drives the two responses around its emission time:

```
late(t) = Σ_k  (g(u) · w_k(u) · s(e)) ∗ L_k,   w = (1 − u, u)
g(u)² = ((1 − u) E_a + u E_b) / ((1 − u)² E_a + u² E_b + 2 u (1 − u) C_ab)
```

with `E` the responses' energies and `C` their inner product. Neighbouring
responses are only partly correlated (correlation 0.35–0.66), so plain linear
weights would lose up to 3 dB half-way; `g` keeps the blend's energy linear
between them. Half-way along a 3.6 m walk the late level is within 1 dB of a
source standing there.

The late energy comes from a second-order path field even when the scene
renders fewer reflections coherently (`LATE_FIELD_ORDER`), because the diffuse
level belongs to the room.
Each source has its own FDN seed (`SeedSequence([scene.seed, index])`), so two
talkers' tails are not one filter.

## References for evaluation

Each source gets a reference stem of the scene's `reference_rir` type, on the
microphone's time axis. The types and windows are training's `target_rir_type`
in `wav_apply_rir`, measured from each emission's direct sound
(`REFERENCE_WINDOWS_S`):

| `reference_rir` | What it keeps of each emission |
| --- | --- |
| `early` (default) | Direct sound and room response within 50 ms of its arrival, including any late field inside the window |
| `direct` | Direct sound and room response within 6 ms of its arrival, including sufficiently early reflections |
| `full` | The entire response. Each acoustic reference stem equals the corresponding source stem |
| `anechoic` | Dry emission aligned to the direct arrival. Bypasses path loss, directivity, air and walls. Source and scene gains still apply |

At 16 kHz the acoustic windows cover 96 or 800 samples starting at the direct
arrival, excluding the end sample. Each emission has its own window. The
window limits the room response before microphone electronics. It never
truncates the recording. Fractional-delay interpolation can spread the edge.

The renderer combines the acoustic reference stems into three references
(`render.acoustic_references`).

- **`target`**: the target talkers. Silent when the scene has none.
- **`speech`**: every talker, target or not.
- **`near`**: every talker weighted at emission time by a raised cosine across
  a 0.2 m band around `near_radius_m` (`near_weights`), then propagated like
  the source. Silent while nobody is inside.

The scene gain limits the pre-device mixture peak to 0.95. With electronics
enabled, the following tracks are available in `render.audio()`, the scene ZIP
and the training dataset. Here `{role}` is `target`, `speech` or `near`.

| Signal | Python attribute | Track |
| --- | --- | --- |
| Complete pre-device mixture and stems | `ideal_mixture`, `stems` | `ideal`, `source-{id}` |
| Acoustic references for window checks | `acoustic_references`, `acoustic_reference_stems` | `acoustic-reference-{role}`, `acoustic-reference-source-{id}` |
| Device references for scoring | `references`, `reference_stems` (also `device_references`, `device_reference_stems`) | `reference-{role}`, `reference-source-{id}` |
| Model input after electronics | `mixture` | `input` |

With ideal capture, `references` shares the acoustic arrays, `mixture` is the
ideal input and the device-specific attributes are `None`. No duplicate
`ideal` or `acoustic-*` tracks are exported. Regression v2 bundles retain only
the model input and three scored references in addition to the dry clips.
Unavailable acoustic references remain `None` when loading a device case.

`puresound.evaluation.world.world_metrics` scores an output against each
reference; against a silent one it reports the output's residual level per
window instead of SI-SDR. The web workbench scores noise-suppression models
against `speech` and voice-isolation models against `near` unless the user
picks another (`puresound.web.world.POLICY_DEFAULTS`); without either, `target`
when the scene has a target, else `speech`.

## Verification

`test/rir/test_dynamic_scene.py` and `test/rir/test_rir_path_band_effects.py`:

| Property | Check |
| --- | --- |
| A stationary source renders as the static pipeline | Error below −120 dB without a late field (−149 dB measured), below −40 dB with it (−44 dB measured) against windowed-sinc PathEvent RIR + coupling |
| Late field follows the room | Energy after 50 ms within 0.6 dB of the static coupling in three materials and two room sizes |
| No high-frequency modulation | 6 kHz envelope of a moving source flat within 0.2 dB |
| Doppler | 1 kHz tone receding at 1 m/s measures `f · c / (c + 1)` |
| Occlusion is continuous | Direct-path loss at 250 Hz, 1 kHz and 4 kHz changes < 1 dB per 20 ms along the preset path; low frequencies bend around the screen |
| Late field follows motion | Half-way along a walk the late level is within 1 dB of a source standing there |
| Directivity | Band gains equal the measured table; min-phase FIR within 0.15 dB |
| Separate tails | Two talkers' late tails correlate below 0.3 |
| Acoustic references | Integer-delay impulses stop at 50 ms or 6 ms. Full matches the source stem. Anechoic aligns dry audio to the direct arrival |
| Device references | Compare the complete signal, including the filter tail, against independent causal filtering of the acoustic reference |
| References sum their roles | With two targets and an interferer, `target` is the targets' sum, `speech` adds the interferer and `near` weights every talker |
| Many sources | Two targets, two interferers and two noise sources, one noise moving, validate; a ninth source is refused |

## Optional rendering and receiver processing

V2 offers two opt-in late-field settings. Band-energy compensation splits
responses with a causal complementary filterbank and compensates interpolation
energy independently in each band. Spatial late correlation uses a shared,
deterministic 128-direction isotropic plane-wave field, sampled at each source
pose and shaped by the corresponding coupled FDN energy envelope. Its spatial
coherence approximates a diffuse field and is not an exact Green function for
the room. Both settings are disabled by default; legacy scenes ignore them.

The optional V2 `device` stage is applied after common scene peak normalization
and before model inference. It supports causal low/high cut filters, seeded
self-noise, relative sensitivity, preamp gain, optional RMS AGC, saturation,
clipping and quantization. The render includes the pre-device `ideal` track for
comparison. For every reference type, the device reference is
`r_device[n] = gain_mix[n] × filter(r_acoustic)[n]`. The causal IIR filters
start at rest and run continuously. Their tails can extend beyond 6 or 50 ms.
Reapplying the window would alter the filter response. The gain includes
sensitivity, preamp gain and the AGC envelope computed once from the whole
mixture, including self-noise. The reference itself excludes added noise,
saturation, clipping and quantization. Built-in presets are illustrative.

Metadata records the scoring stage in `reference_domain` (`acoustic` or
`device`). `reference_window_domain` always identifies the acoustic stage.
`reference_window_s` is 0.006 or 0.05 for finite windows, `null` for full and
0 for the anechoic bypass.

## V2 higher orders and low frequencies

With a late field above order two, `prune_early_paths` skips images arriving
after the early fade, allowing for maximum receiver travel and one sample of
margin. Late calibration stays unpruned. Disable pruning for exhaustive checks.

`hybrid_modal` requires the late field. Rigid rectangular modes are excited
at emission and sampled at reception with material-dependent damping. An LR4
crossover combines modal lows and FDN highs with shared early sound. Modes
extend to 1.3 times the crossover (default 150 Hz). The default cap of 96
keeps or drops equal-frequency groups together. Check truncation in metadata.
Each mode has the level of the rigid-room Green's function, relative to a path
of unit amplitude at 1 m. Absolute SPL is uncalibrated. Use the [measured comparison](../../../tools/README.md#measured-classroom-comparison)
to quantify error.

In V2.3, first-order receivers mix modal pressure and the directional gradient
in quadrature, using the receiver axis at reception. The pressure weights
are 1 for omni, 0.5 for cardioid, 0.37 for supercardioid and 0 for figure-eight.
The gradient takes the remaining weight.

For `direct` and `early`, the renderer applies the causal LR4 filters to each
response before limiting it to 6 or 50 ms from that emission's direct arrival.
Shared early paths use both branches, modes use low-pass and FDN tails use
high-pass. Fractional-delay interpolation can still spread the cutoff by up
to 16 samples. The full mixture and `full` references retain the crossover
on the complete signal. With moving receivers the time-varying projection
and crossover do not generally commute, so a windowed reference can differ
slightly from the full waveform even inside the window.

## Sliding doors, windows and panels

With V2 occlusion enabled, `opening_keyframes` accepts up to 64 entries of
`object_id`, `time_s` and `openness`. Each panel starts closed unless keyed at
zero, interpolates linearly at emission time and holds its last value. Its
bottom edge rises to the top, disappearing at one. Early kernels update at
filter frames and aperture keys. Late coupling follows pose and aperture keys.
Room boundaries and decay targets stay fixed. Collision checks reserve the
closed volume. Hinges, traversal and inter-room exchange are outside this model.

## Synchronous monitoring and spatial diagnostics

`render.dynamic_spatial.render_spatial_monitor` accepts receivers in channel
order with world-fixed offsets and attitudes during translation. Monitoring
uses ideal channels with per-pass limiting undone before one common gain.
The model retains its own mono render. Coincident omni and dipoles encode
ACN/SN3D W,Y,Z,X. Listener rotation uses reception-time yaw and pitch plus
initial roll. Modal dipoles use spatial gradients and quadrature kernels.
Omni pressure determines late band gains and interpolation weights. Moving
receivers blend adjacent plane-wave projections on the output clock while
source drives interpolate on the emission clock.

`decoder_from_hrirs` fits aligned two-ear HRIRs by equal-weight least squares.
Front/left/up unit vectors towards the sources must span the four first-order
components. Pass the result as `decoder`. Head-relative projection followed
by causal FIR decoding updates the effective directional HRTF and BRIR as the
listener turns. The FIR tail is retained. First order loses finer spatial detail.

`POST /api/world/analysis` freezes geometry at the given time and renders an
impulse before limiting. Paths are transported early components before hybrid
filtering. ETC uses squared pressure and EDC reverse cumulative energy, each
normalized before display. D50 uses the first 50 ms from the first arrival.
RT60 extrapolates T30 then falls back to T20. Maps use a 9×9 receiver grid,
incoherent path power through order two and an optional diffuse approximation.
Mode search stops at 250 Hz. Empty cells have no estimate.

## Limits

The room remains static and supports one mono receiver; V2 can move that
receiver along keyframes, but binaural rendering requires a separate monitoring path. There are at most eight sources. Several target talkers are scored
as one sum. Legacy supports two reflection orders and V2 supports six. The default path-filter interval is 40 ms, while the
optional adaptive mode refines it according to motion and detected occlusion.
Directivity uses horizontal data with an axisymmetric elevation approximation.
By default, obstacles use thin Kirchhoff screens. For moving receivers,
reflected-path filter gains use the direct-arrival receiver pose approximation
described above.
