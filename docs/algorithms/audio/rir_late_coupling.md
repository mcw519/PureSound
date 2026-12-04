# PathEvent–FDN late-field coupling — `puresound.audio.rir.render.coupling`

繁體中文版本：[rir_late_coupling.zh-TW.md](rir_late_coupling.zh-TW.md)

Joins a coherent PathEvent early field to a [multiband FDN](multiband_fdn.md)
late tail for one channel. It powers `PathEventFDNHighFrequencyBackend`
(`path-events-m4`) and is shared by the [spatial renderer](spatial_rir.md) for
synchronized arrays. Policy string:
`PATH_EVENT_FDN_COUPLING_POLICY = "puresound.path_event_fdn_coupling.v1"`.

## Why couple early paths to an FDN

An image-source enumeration gives exact, inspectable direct and early
reflections, but path density thins out at high orders and stops at `max_order`.
Conversely, an FDN produces a dense, exponentially decaying diffuse tail at fixed
cost without encoding specific early reflection geometry. Coupling preserves the
coherent PathEvent response through the mixing time and smoothly replaces the
remaining tail with an energy-matched FDN response.

## API contract

```python
from puresound.audio.rir.render.coupling import couple_path_event_rir_with_fdn

result = couple_path_event_rir_with_fdn(
    path_event_rir,
    sample_rate,
    direct_sample,
    target_rt60_s_by_hz,
    *,
    mixing_time_s=0.024,
    transition_duration_s=0.016,
    delay_line_count=16,
    seed=0,
    filter_order=4,
    directional_decay=None,
    rir_algorithm="legacy",
    complete_until_sample=None,
)
# result: PathEventFDNCouplingResult(
#   rir, coherent_component, diffuse_component,
#   early_weight, late_weight, design, metadata
# )
```

`direct_sample` is the geometric direct arrival index; `target_rt60_s_by_hz`
maps octave centers (Hz) to target RT60s (s).

## Coupling algorithm (`rir_algorithm="v2"`)

1. **Transition window (`transition_samples`).** Centered at
   `n_c = n_d + round(t_mix · fs)` with width `W = max(2, round(t_trans · fs))`
   and start `n_s = max(n_d + 1, n_c − W // 2)` (shifted left only if it would
   exceed the RIR length; raises if the RIR is too short after `n_d`).
2. **Equal-power crossfade (`equal_power_transition_weights`).** Across
   `[n_s, n_e]`, `w_e = cos φ` and `w_l = sin φ` with `φ ∈ [0, π/2]`, satisfying
   `w_e² + w_l² = 1`. Before `n_s`, `w_e = 1, w_l = 0`; after `n_e`, `w_e = 0, w_l = 1`.
3. **FDN excitation.** A deterministic [multiband FDN](multiband_fdn.md) is
   designed from `target_rt60_s_by_hz`, `mixing_time_s`, and `seed`, and excited
   with `h_pe · w_e`. Early arrivals therefore seed the FDN state while sparse
   late image reflections cannot keep injecting coherent comb artifacts.
4. **Per-band target energy (`complete_path_tail_energy_target` / fallback).**
   Because image-source tails build up energy below the lowest FDN octave (which
   the hybrid crossover removes anyway), `v2` computes target energy and diffuse
   gains separately per FDN octave band above `f₁ / √2`:
   - `H` is a Butterworth high-pass of order `filter_order` at `f₁ / √2`, and
     `P_b` is the FDN's power-complementary partition filter (`Σ_b |P_b|² = 1`).
   - When the caller provides `complete_until_sample` (`n_k ≥ n_e`), every path
     omitted by `max_order` begins at or after `n_k`, so `P_b H h_pe` over
     `[n_s, n_k)` is the complete image sum. The target integrates `[n_s, n_k)`
     directly and analytically continues the final `50 ms` terminal window energy
     `E_w` before `n_k` over the remaining `R` samples at band decay rate
     `α_b = 6 ln(10) / (RT60_b · fs)`:

     ```text
     E_continuation = E_w · (1 − e^{−α_b R}) / (e^{α_b W} − 1)
     ```

   - Without a valid `n_k ≥ n_e` (for instance when `max_order` runs out before
     the crossfade finishes), `extrapolated_path_tail_energy_target` integrates
     the rendered `P_b H h_pe` tail through its last active event (located on
     the unfiltered `h_pe` so filter ringing does not shift the window) and
     extrapolates to the end at `RT60_b`, recording `path_tail_fallback` in
     metadata.
5. **Per-band positive-root gain (`_band_energy_preserving_gains`).** With
   high-passed coherent tail `c = H (h_pe · w_e)`, band-filtered coherent part
   `c_b = P_b c`, and high-passed band FDN tail `f_b = H (FDN_b · w_l)`, each
   band solves for the positive quadratic root `g_b` satisfying:

   ```text
   ‖c_b‖² + 2 g_b ⟨c, f_b⟩ + g_b² ‖f_b‖² = E_b
   ```

   Metadata records each band's energy terms and the aggregate
   `relative_energy_error`.
6. **Coupled output.** `h = h_pe · w_e + Σ_b g_b (FDN_b · w_l)`. Every sample
   through `n_s` equals `h_pe` identically (`pre_transition_max_abs_error`).

## Directional ray-energy transport (`render/directional_decay.py`)

A Sabine RT60 target assumes uniform mixing and exponential decay across the
whole room. When wall absorption is unevenly distributed (such as an absorptive
floor/ceiling with reflective walls), grazing rays decay much more slowly than
oblique rays, producing a multi-slope (curved) late tail.

In `v2`, for empty rectangular rooms with omnidirectional sources and receivers
and wall scattering active (`include_scene_interactions=True`),
`PathEventFDNHighFrequencyBackend` estimates the room-averaged energy envelope
by launching 2,048 scrambled Sobol rays per frequency sample from each source
(`estimate_directional_decay`):

- **Wall reflection and reciprocal diffuse kernel.** At each wall hit with
  incidence cosine `μ`, normalized wall admittance `Y(f)`, and scattering
  coefficient `s(f)`, reflected power is `R = |(μ − Y) / (μ + Y)|²`. A fraction
  `1 − s` reflects specularly and `s` scatters diffusely with outgoing lobe
  `s R(μ_i) R(μ_o) / (π R̄)`, where `R̄ = 2 ∫₀¹ μ R(μ) dμ` (sampled by
  rejection without complex division). The kernel integrates to `s R(μ_i)` and
  is reciprocal under source/receiver exchange. Each ray retains power `R`, with
  ISO 9613-1 atmospheric attenuation applied over travelled distance when
  enabled.
- **Resampling and band integration.** Whenever effective ray count drops below
  half the initial population, systematic resampling redistributes rays while
  conserving total band power. The isotropic unit-monopole power density
  `4πc / (V · fs)` is weighted by `fdn_band_power_weights` for FDN bands at or
  above `crossover_hz`.
- **Envelope shaping (`apply_directional_decay`).** For active bands above the
  crossover, the FDN carrier's local RMS envelope is reshaped in dB across a
  smooth `sin²` ramp after `n_s` to track the ray-transported target power, and
  the correction signal is high-passed at `first_center / √2` so sub-crossover
  energy stays untouched.

## Use in `PathEventFDNHighFrequencyBackend`

`PathEventFDNHighFrequencyBackend` subclasses `PathEventHighFrequencyBackend`
and configures the coupling automatically:

- **Target RT60s.** Computed via `scene.predicted_octave_rt60_s(include_transmission=True)`
  in `v2`, adjusted for atmospheric loss via `air_adjusted_rt60_s`, keeping
  octave centers below Nyquist and at or above `max(minimum_fdn_center_hz, 0.5 × crossover_hz)`
  (500 Hz by default).
- **Complete-image boundary.** `complete_until_sample = ⌊r / c · fs⌋ − 15`,
  where `r` is the distance of the closest image above `max_order`
  (`shoebox_first_image_above_order_distance`, taking the minimum over the
  receiver and any table mirror image), accounting for the 16-sample half-width
  of the windowed-sinc fractional delay.
- **Deterministic per-channel seeds.** Derived from a BLAKE2b hash of
  `(fdn_seed, scene_id, source_index)`, so channels in the same room get
  uncorrelated tails while staying deterministic.

CLI options on `generate_hybrid_rir.py`: `--fdn-mixing-time-ms` (default 24),
`--fdn-transition-ms` (default 16), `--fdn-delay-lines` (default 16), and
`--fdn-seed` (default 20260731).

## Legacy profile (`rir_algorithm="legacy"`)

With `rir_algorithm="legacy"`:

- `predicted_octave_rt60_s` counts wall absorption only (excluding transmission).
- Coupling solves a single broadband scalar gain `g` over the unfiltered
  post-transition tail using `extrapolated_path_tail_energy_target` (from the
  last rendered PathEvent), without `complete_until_sample` or directional ray
  shaping.

## Verification

- `test/rir/test_rir_late_coupling.py`: pre-transition exactness, per-band vs
  broadband energy matching, complete-interval vs crossfade fallback behavior,
  long-RT60 extrapolation, ray-transport energy conservation and multi-slope
  decay, and seed determinism.
- `test/rir/test_hybrid_rir.py`: end-to-end backend coupling and metadata
  serialization.
