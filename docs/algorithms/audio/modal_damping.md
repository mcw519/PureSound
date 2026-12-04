# Material-derived low-frequency modal damping

繁體中文版本：[modal_damping.zh-TW.md](modal_damping.zh-TW.md)

`puresound.audio.rir.render.low_frequency.modal_damping` computes the decay
rate of every rectangular room mode directly from the six boundaries'
frequency-dependent losses rather than imposing one broadband RT60 envelope.
Both the pytARD and analytic low-frequency backends use it when material damping
is enabled.

## Usage

Select a `*-material` low-frequency backend alongside a material-first scene
(`--scene-version v1`, `RoomSceneV2`):

```bash
PYTHONPATH=. .venv/bin/python egs/rir_generation/generate_hybrid_rir.py \
  --output-dir <out> --scene-version v1 --rir-algorithm v2 \
  --low-backend pytard-material --high-backend path-events-m4
```

In Python, pass `material_modal_damping=True` on `GpuARDPytARDBackend`,
`GpuARDPytARDCuPyBackend`, or `AnalyticModalLowFrequencyBackend`. Without that
flag (`pytard`, `pytard-cupy`, `analytic`), the solver renders lossless modes
and applies a single broadband RT60 envelope starting at the direct arrival.

`--material-modal-loss-scale` (`material_modal_loss_scale`, default `1.0`)
scales all modal decay rates uniformly for sensitivity diagnostics; the CLI
rejects non-default values unless a `*-material` backend is selected.

## Physical model (`diffuse_sabine`)

The rigid-wall pressure eigenfunctions of an $L_x \times L_y \times L_z$ room
are

$$\phi_n(x,y,z) = \cos\frac{n_x\pi x}{L_x}\cos\frac{n_y\pi y}{L_y}\cos\frac{n_z\pi z}{L_z}, \qquad \omega_n = \pi c \sqrt{\left(\frac{n_x}{L_x}\right)^2 + \left(\frac{n_y}{L_y}\right)^2 + \left(\frac{n_z}{L_z}\right)^2}.$$

`material_modal_decay_rates(scene, nx, ny, nz, omega_rad_s, sound_speed,
loss_scale=1.0, rir_algorithm="v2")` interpolates each boundary's effective
absorption and outward transmission spectra linearly in $\log_2 f$ (clamped at
the end bands) at $f_n = \omega_n / (2\pi)$, giving the boundary loss fraction
$l_i = \min(1, \alpha_i + \tau_i)$.

In `rir_algorithm="v2"` (`diffuse_sabine`), every mode receives the diffuse
Sabine amplitude decay rate evaluated at its own modal frequency:

$$A(f_n) = \sum_{i=1}^{6} S_i\,l_i(f_n), \qquad P_n = \sum_{\text{axis}} \frac{l_- + l_+}{L_{\text{axis}}/2} = \frac{2 A(f_n)}{V}$$

$$\gamma_n = \frac{s_\text{loss}\,c\,P_n}{16} = \frac{s_\text{loss}\,c\,A(f_n)}{8V}, \qquad \mathrm{RT60}_n = \frac{\ln 1000}{\gamma_n}, \qquad Q_n = \frac{\omega_n}{2\gamma_n}.$$

Here $V = L_x L_y L_z$ is room volume, $c A / (4V)$ is the diffuse Sabine
energy-loss rate, and pressure amplitude decays at half the energy rate.
Using the diffuse participation $L_{\text{axis}}/2$ for all modes—rather than
halving the loss on axes with $n_{\text{axis}} = 0$—assumes furnished, patched
enclosures mix energy across directions and keeps low-band decay continuous with
the Sabine rate used by the late FDN above the crossover.

To ensure every recurrence remains strictly underdamped, $\gamma_n$ is capped at
$0.95\,\omega_n$; near-DC modes ($\omega_n \le 10^{-7}\text{ rad/s}$) receive
zero damping. Damping begins at emission ($t = 0$).

## Exact damped recurrence in pytARD

When material damping is active, `solve_modal_ard` integrates each uncoupled
modal coordinate

$$\ddot q_n + 2\gamma_n\dot q_n + \omega_n^2 q_n = f_n$$

using exact discrete-time poles at time step $\Delta t$:

$$r_n = e^{-\gamma_n\Delta t}, \qquad \omega_{d,n} = \sqrt{\max(\omega_n^2 - \gamma_n^2, 0)},$$

$$a_{1,n} = 2 r_n \cos(\omega_{d,n}\Delta t), \qquad a_{2,n} = -r_n^2.$$

In `v2`, a unit velocity impulse produces the exact sampled impulse response
$r_n^{k} \sin(k \omega_{d,n} \Delta t) / \omega_{d,n}$ (scaled by $\Delta t$
via `impulse_gain = dt * r_n * sinc(omega_d * dt / pi)`), while `legacy` uses
the forward-forced step input $b_n = (1 - a_{1,n} - a_{2,n}) / \omega_n^2$.
Because damping is applied inside the modal recurrence, the broadband RT60
envelope (`apply_rt60_decay_envelope`) is skipped and metadata sets
`global_rt60_envelope_applied: false`.

## Analytic modal probe

`AnalyticModalLowFrequencyBackend` (`num_modes_per_axis=5`, `max_modes=256`,
`physical_mode_coupling=True`) enumerates non-DC index triplets up to
`num_modes_per_axis` inside `[low_fmin_hz, low_fmax_hz]` and weights each mode
reciprocally at the source and receiver coordinates:

$$A_n \propto (2-\delta_{n_x0})(2-\delta_{n_y0})(2-\delta_{n_z0})\;\phi_n(\text{source})\,\phi_n(\text{receiver})\;\frac{f_1}{f_n}.$$

The parenthesized factors are the inverse cosine volume norms. Each mode starts
with zero phase at the geometric arrival time (eliminating pre-arrival ringing)
alongside a $1/\max(d, 0.1)$ direct impulse.

## Metadata and legacy profile

`material_modal_damping_metadata` records the active model (`diffuse_sabine`
for `v2`, `surface_participation_sabine` for `legacy`), `material_modal_loss_scale`,
the min/median/max RT60 and $Q$ across retained modes, and per-mode entries. In
`v2`, `generate_hybrid_rir` also records `direct_travel_decay_db_at_max_modal_rt60`
(`60 · (d / c) / RT60_max`), indicating the decay of the slowest mode across the
direct-path travel time.

With `rir_algorithm="legacy"` (`surface_participation_sabine`):

- The wall loss counts absorption only ($l_i = \alpha_i$, excluding transmission).
- Each axis norm is $I = L$ when $n_{\text{axis}} = 0$ and $L/2$ otherwise, and
  $\gamma_n = s_\text{loss}\,c\,P_n / 8$. Axial/tangential modes therefore
  halve the loss of their zero-index wall pairs, while oblique modes decay at
  twice the diffuse Sabine amplitude rate.

## Verification and scope limits

- **Tests:** `test/rir/test_rir_modal_reference.py` checks `v2` Sabine decay
  and transmission inclusion against `legacy` surface participation;
  `test/rir/test_rir_scene_v2.py` checks surface selectivity and loss scaling;
  `test/rir/test_hybrid_rir.py` checks analytic modal nodes, causality, and
  source/receiver reciprocity; `test/rir/test_fdtd_reference.py` validates
  low-frequency resonance against an independent 3-D FDTD solver.
- **Limits:** Scalar absorption/transmission omits reflection phase, angle
  dependence, and inter-mode scattering from furniture. Complex boundary phase is
  handled separately by `ImpedanceModalLowFrequencyBackend`
  ([impedance measurements](impedance_measurements.md)).
