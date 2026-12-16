# RIR mathematical verification roadmap

Scope includes the mathematical contracts of the RIR generators and metrics.
A result applies only to the stated model. See [proof notes](README.md) for
existing hypotheses. Paths below are relative to puresound/audio/rir/.

| Track | Status | Source | Completion criterion and assumptions |
|---|---|---|---|
| A. Full grid stability | Proved under model assumptions | physics/wave/fdtd.py | Derive a uniform source-free bound from mirrored XYZ stencils, centered wall updates, passive histories and strict CFL. Verify finite indexing and implicit solve. |
| B. FDN | Proved for internal energy | render/multiband_fdn.py | Derive mixer norm and FIFO coverage from construction, then bound decay and quantify RT60 error for legal delays. |
| C. Image sources | Proved for exact lattice enumeration | path_events/geometry.py, generator.py | Show a bijection between admissible shoebox paths and enumerated images through each order. Specify edge ties. |
| D. Digital impedance | Proved under transform assumptions | physics/impedance/admittance.py | Derive pole bounds and history equivalence for validated Tustin sections below Nyquist, including initialization. |
| E. Modes | Finite real modes, conditional | render/low_frequency/ | Prove rigid-box eigenpairs, normalization, coupling and truncation bounds. Treat damped modes separately. |
| F. Sampling | Finite model, sampled passband | path_events/fractional_delay.py, path_events/renderer.py, render/dynamic.py | Bound finite-kernel delay, amplitude and inversion errors for a specified passband and speed limit. |
| G. Occlusion | Conditional on exact hit selection | path_events/occlusion.py, interactions.py | Extend passive material budgets to ordered intersections and layered transmission without double counting. |
| H. Diffraction | Per route, conditional on Fresnel bounds | path_events/prism_diffraction.py | Specify approximation domain and prove path, gain and transition bounds there. |
| I. Hybrid | Finite record, conditional on backend support and LTI filters | render/hybrid.py, crossover.py | Derive timing and gain bounds through clipping, finite filtering, fading and normalization under declared backend contracts. |
| J. Reciprocity | Proved for stationary symmetric pressure kernels | physics/wave/fdtd.py | Prove source/receiver exchange for stationary reciprocal boundaries with matched injection and observation. |
| K. Spatial | Plane waves, first-order patterns and analytic ears | render/spatial_late_field.py, dynamic_spatial.py, binaural.py, path_events/directivity.py | Verify coordinate transforms, delays and directional gains for specified array and ear models. |
| L. Metrics | Exact energy and affine dB model | metrics/temporal.py, core.py | Prove decay monotonicity, ideal exponential recovery, energy ratios and degenerate-input handling. |

Partial means a related lemma exists with outstanding obligations. Open
means no dedicated proof yet. Close each track with checked Lean statements,
documented exclusions and implementation tests against independent examples.
Keep separate records for Float64 error, convergence to the continuous
model and correspondence with Python or third-party backends. In particular
the default hybrid backends do not inherit the reference FDTD proof.

## A. Current result

[FullGrid.lean](FullGrid.lean) checks finite line sums, three-axis scaling,
weighted local wall budgets and the all-time bound. It proves uniqueness
given the homogeneous implicit energy identity. See the [build and scope
notes](README.md#full-grid-stability).

- A1 complete for the indexed model. [GridIndex.lean](GridIndex.lean)
  constructs all three partitions, proves the gradient norm identity and
  derives weak interior updates from cell and velocity updates. The dense
  transpose specification is tested against the Python scatter stencil.

- A2 complete for the centered model. [BoundaryAssembly.lean](BoundaryAssembly.lean)
  constructs all six face maps and combines local branch steps into the
  weighted work and storage identities used by indexedStable.

- A3 conditional result in [ImplicitSolver.lean](ImplicitSolver.lean).
  The six-wall Gram operator is symmetric positive definite. Given the
  exact one-dimensional load and eigenbasis contracts, the XYZ solver
  returns the unique solution for every RHS. See [A3 notes](README.md#a3-implicit-pressure-solve).

- A3.1 complete for uniform nonnegative gains per wall.
  [Eigenbasis.lean](Eigenbasis.lean) constructs both padded blocks, derives
  the line contracts and applies sixWallSolve without external basis inputs.
  See [A3.1 notes](README.md#a31-analytic-wall-eigenbasis).

- A3.2 complete for normalized direct-form recurrences.
  [StateEquivalence.lean](StateEquivalence.lean) derives passive storage
  trajectories from zero histories, combines branch feedthrough and
  recovers the centered work balance from the implicit equation.
  See [A3.2 notes](README.md#a32-filter-state-equivalence).

Track A covers the source-free centered mirrored model under strict CFL,
passive sections, and uniform effective gains on each wall for the XYZ
solve. Physical parameter conversion, array-level implementation equivalence,
Float64 errors, explicit predictors and convergence to a continuous wave
solution remain outside this result.

## B. Multiband FDN

[FDNNetwork.lean](FDNNetwork.lean) extends the earlier conditional window
bound with the [source-free network model](README.md#fdn-network-and-rt60).

| Step | Checked result |
|---|---|
| B1 | Normalized Sylvester recursion, sign changes and permutations preserve energy. |
| B2 | Split slices address unique slots. A full traversal visits every slot. Scalar FIFO updates and legal read-before-write blocks agree. |
| B3 | Per-line weighted accounting plus the signed mixer gives exact geometric decay at every sample for delay-proportional gains. |
| B4 | At an integral target sample the weighted energy reaches −60 dB. Ordinary internal energy is bracketed within the longest delay minus one sample on either side when the target is at least that long. |

Unverified beyond these contracts are the real exponential conversion,
Float64 error accumulation, Python equivalence for all inputs, and RT60
estimated from filtered or summed receiver signals.

## C. Shoebox image enumeration

[ImageLattice.lean](ImageLattice.lean) complements ImageSource.lean.
See [scope and tests](README.md#shoebox-lattice-completeness).

| Step | Checked result |
|---|---|
| C1 | The parity formula places an interior source strictly inside its signed tile. Neighboring and physical-wall mirrors give the expected coordinates. |
| C2 | Exactly the intervening integer planes cross the open ray. Their total count equals the Manhattan degree. |
| C3 | Every non-origin tile reachable within the reflection budget occurs once. Per-axis wall words recover the tile. |
| C4 | The exact exclusion model retains precisely reachable non-origin tiles with distinct crossing times. A sorted adjacent-gap check suffices for a nonnegative tolerance. |

Scope is an empty rectangular room, strictly interior endpoints, exact
common-unit coordinates and no distance cutoff. The direct path is separate.
The numerical tolerance, diagnostic face products and conversion from a
continuous physical path to an unfolded ray are not certified by this result.

## D. Digital impedance

[DigitalImpedance.lean](DigitalImpedance.lean) covers the transform algebra.
[StateEquivalence.lean](StateEquivalence.lean) covers zero histories and the
normalized recurrences. See [scope and tests](README.md#digital-impedance).

| Step | Checked result |
|---|---|
| D1 | Cross-multiplied ordinary Tustin and prewarped resonant coefficients and frequency substitutions. |
| D2 | Every complex root of either branch denominator lies strictly inside the unit disk for positive frequency and damping parameters. |
| D3 | Positive real part or zero on and outside the unit circle, preserved by finite parallel sums. The reflection denominator cannot vanish there for positive incidence cosine. |
| D4 | Half-angle identities and exact per-branch resonance alignment under the prewarp relation. Nyquist is evaluated separately. |

The physical-to-trigonometric parameter mapping, polynomial array operations,
Float64 conditioning and fitted material accuracy remain outside Lean.

## E. Rectangular room modes

[Modal.lean](Modal.lean) covers [finite real modes](README.md#rectangular-room-modes).

| Step | Checked result |
|---|---|
| E1 | Rigid-box frequency and separated Helmholtz algebra, including the per-axis cutoff bound. |
| E2 | Cell-centered cosine orthogonality, DC and non-DC mass, and tensor product sums under trigonometric identities. |
| E3 | Reciprocal source/receiver weights and cancellation of the v2 grid-size factors. |
| E4 | Underdamping under the rate cap, exact modal impulse recurrence and geometric decay of its quadratic form. |
| E5 | Pointwise finite-prefix error bound and discrete spatial squared error for omitted orthogonal modes. |

Continuous derivatives, wall conditions, integral completeness, convergence
of the infinite series and complex impedance modes are outside this track's
current proof. The finite bounds require the omitted modes or a bound on
their coefficients. No universal error for a fixed mode count is claimed.

## F. Fractional delay and sampling

[FractionalDelay.lean](FractionalDelay.lean) and
[LagrangeOrders.lean](LagrangeOrders.lean) cover the
[finite interpolation model](README.md#fractional-delay-and-transport).

| Step | Checked result |
|---|---|
| F1 | Exact scaled Lagrange polynomial moments for orders 1–8. Phase interpolation preserves constant and linear moments under the table constraints. |
| F2 | Complex gain upper bound between adjacent phase rows. Default sinc ripple checked on a finite grid. |
| F3 | Finite tap-difference budget and conditional Taylor interpolation error. |
| F4 | Offset range, padded reads, direct-arrival guard and late-window exclusion. |
| F5 | Local piecewise-linear inverse and affine Doppler ratio for positive arrival slope. |

Still open are a continuous passband certificate, analytic Kaiser-sinc
derivative and infinite-tail estimates, and an aliasing bound for general
time-varying resampling. The path renderer and transport have different
pre-arrival support policies.

## G. Current result

[Occlusion.lean](Occlusion.lean) and [MaterialEnergy.lean](MaterialEnergy.lean)
cover [direct transmission](README.md#occlusion).

| Step | Checked result |
|---|---|
| G1 | Nonparallel ray/edge equations, reversed intervals and ordered endpoint permutation. |
| G2 | Passive material partition and sample pressure reconstruction. |
| G3 | Forward energy and cumulative loss sum to one for any finite passive stack. |
| G4 | Filtering unique objects preserves uniqueness. Permuting layers preserves transmission, including reversal of the same hit set. |
| G5 | Pressure interpolation bound and coherent screen intensity identity per frequency. |

Open obligations include completeness of polygon hit selection, floating-point
ties and reciprocity of the full Fresnel aperture calculation.

## H. Current result

[Diffraction.lean](Diffraction.lean) covers the
[equivalent knife-edge model](README.md#prism-diffraction).

| Step | Checked result |
|---|---|
| H1 | Any finite metric detour arrives no earlier than the direct ray for positive sound speed. |
| H2 | Passive opacity product, half pressure at grazing for opaque objects and a conditional per-route spreading bound. |
| H3 | Fixed-opacity pressure changes by at most √(2 f Δexcess / c) for increasing excess. |

Open obligations include continuous Fresnel integral estimates in Lean,
visibility and route changes, and approximation error against a wave solution.

## I. Current result

[Hybrid.lean](Hybrid.lean) complements [Crossover.lean](Crossover.lean)
with [finite-record bounds](README.md#finite-hybrid-records).

| Step | Checked result |
|---|---|
| I1 | Low clipping and high backend support give zero output before the discrete arrival. |
| I2 | Convex early blending and bounded channel gain preserve explicit input bounds. |
| I3 | Two zero-state convolution prefixes and a contractive tail window yield a calibrated sample bound. |
| I4 | Global peak scaling bounds every channel by the target when active. Bypass keeps the original peak bound. |

Open obligations include backend support certification, the coherent
transition pressure budget, SOS implementation equivalence and rounding.

## J. Current result

[Reciprocity.lean](Reciprocity.lean) covers [raw pressure exchange](README.md#fdtd-reciprocity).

| Step | Checked result |
|---|---|
| J1 | Matched trace and lift with scalar memory give symmetric spatial coefficients at each lag. |
| J2 | Finite time reversal of the weak pressure equations proves exchange at every impulse sample. |
| J3 | Convolution with the same input preserves exchange. Averaging changes one trace by half the raw discrepancy. |

The mirrored centered solver is tested directly. Deriving the complete
pressure-only recurrence from Python state updates remains open. The
one-sided closure does not generally satisfy the symmetry hypothesis.

## K. Current result

[Spatial.lean](Spatial.lean) covers the [spatial models](README.md#spatial-array-and-ear-models).

| Step | Checked result |
|---|---|
| K1 | Listener yaw, pitch and roll preserve the squared norm of the FOA directional components. |
| K2 | Aperture margin bounds plane-wave delays. Pairwise delay is bounded by separation divided by sound speed. |
| K3 | Signed first-order pressure patterns are bounded. Analytic ears recover W and Y by sum and difference. |
| K4 | A causal FIR channel cannot arrive before input onset plus its first allowed tap. |

The proof excludes measured HRTF accuracy, fractional-delay approximation
error and transitions of moving paths. See track F for interpolation.

## L. Current result

[Metrics.lean](Metrics.lean) covers [temporal metrics](README.md#temporal-metrics).

| Step | Checked result |
|---|---|
| L1 | Squared-pressure suffix energy is nonnegative and nonincreasing. Normalization with a floor and the noise correction step preserve order. |
| L2 | Geometric energy bins with a terminal residual give exact geometric suffixes. Centered regression recovers the ideal RT60 for affine dB data. |
| L3 | Early and late energy partition the post-arrival record. A positive common energy scale cancels above the numerator floor. |
| L4 | Insufficient support, zero time variance, nonnegative slope or inadequate v2 headroom preclude fit eligibility. |

Remaining obligations include log conversion, floating-point limits,
Lundeby estimator accuracy and finite-record bias. Each track A–L now has
a checked model. The scope and open obligations of each track still apply.
