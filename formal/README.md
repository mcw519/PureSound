# Material energy

Run `cd formal` and then `lean MaterialEnergy.lean` with the pinned Lean
toolchain. Only Lean's standard library is required. The final two commands
list the axioms used by the proofs.

The specification follows `puresound/audio/rir/scene/schema.py`.

- `segment_budget` models one interval between adjacent knots of the union
  of absorption and transmission frequencies. Both functions are affine in
  log frequency there, so the same weight interpolates both endpoint pairs.
  The theorem preserves any upper bound, including the validator's
  `1 + 1e-12`. Constant tails use identical endpoints.
- `partition` models `SurfaceMaterial.energy_at`, including the saturation
  of excess transmission. Nonnegative transmission, absorption and scattering
  in [0, 1] suffice for four nonnegative fractions summing to one.

Both proofs use exact ordered-ring arithmetic. Constructing the union grid,
computing the interpolation weight, and floating-point rounding in Python
and NumPy are outside the proofs. Run
`python -m pytest test/rir/test_world_material_energy.py` from the repository
root to exercise the implementation, including collapsed log-frequency knots.

# Multiband FDN

Run `lean FDN.lean` from this directory. The reference implementation is
`puresound/audio/rir/render/multiband_fdn.py`. Work per band, starting at
the first sample after excitation stops. For a delay bank with maximum
length D, let E be the sum of squared samples across all buffer slots.

- `butterfly` proves the energy identity of a normalized two-way Hadamard
  stage. `attenuation` and `feedback` bound the energy written back by
  m q times the energy read, with q the largest squared loop gain and m
  an upper bound on the mixer's squared norm.
- `margin` connects the factored check in `_validate_design` to strict
  contraction for m = 1 + ||AᵀA − I||₂. This sufficient check can reject
  near-unity designs when the bound is too loose to certify contraction.
- `window` accumulates the energy budget. Slots can hold their energy
  until read. Over D steps, each original slot has been read at least
  once. `geometric` and `decay` yield E(kD) ≤ (m q)^k E(0) for m q < 1.

The proof assumes the mixer norm bound, the read/write energy balance
and FIFO coverage. It does not derive them from NumPy's matrix construction
or buffer indexing. Float64 roundoff, the output filters, and accuracy
of the requested RT60 are outside this result. Run
`python -m pytest test/rir/test_multiband_fdn.py` from the repository root
to check the scalar recurrence, buffer coverage, block renderer and an
expanding near-orthogonal example.

# Dynamic propagation

Run `lean Propagation.lean` from this directory. Let d(t) be nonnegative
travel time bounded by B seconds. For a fixed endpoint and a path whose
other endpoint moves at speed at most v, the reverse triangle inequality
gives a delay Lipschitz bound q = v/c. This geometric reduction is an
assumption of the formalization. The existence proof uses the least-upper-
bound property and the availability of arbitrarily small positive steps.

- `emission` covers `validation/analytic.py:DirectSoundCase.emission_times`.
  At fixed reception time r, iterate e ↦ r − d(e) from r.
- `reception` covers `render/dynamic.py:_RenderContext.reception`.
  Freeze the image at emission e and iterate u ↦ d(e + u) from d(0).
- For q < 1 both solutions exist, are unique and causal. After n iterations
  the absolute time error is at most qⁿ B. The generic `error_bound` can
  also use a tighter bound on the initial error.
- `arrival_order` shows e + d(e) increases strictly for a delay curve
  satisfying that same Lipschitz condition. The production `transport`
  checks the discrete grid directly and uses interpolation to invert it.

For validated tracks at up to 2 + 1e-9 m/s and sound speed at least
250 m/s, the six- and eight-step factors are below 2.622e-13 and
1.678e-17 respectively. Standalone analytic cases need their own speed
bound. These factors exclude floating-point error, interpolation error,
and the difference between the last evaluated receiver pose and the pose
at the returned delay. They make no claim about pre-ringing of sinc filters.

From the repository root run
`python -m pytest test/rir/test_dynamic_receiver.py test/rir/test_dynamic_reception.py test/rir/test_rir_validation.py test/rir/test_dynamic_scene.py`.

# Shoebox image sources

Run `lean ImageSource.lean` from this directory. The implementation is in
`puresound/audio/rir/path_events/geometry.py` and `generator.py`.

- `mirror_isometry`, `image_roundtrip`, `adjacent_faces` and `folded_step`
  cover the two parities of a rectangular image cell. In each axis the
  displacement is preserved or negated. Adjacent folds meet at the same wall.
- For a single face, choose inward normal coordinate x and translate the
  source's tangential coordinates to zero. `crossing` shows a solution of
  the plane equation is unique and interior for positive endpoint heights.
  `specular` gives the reflected displacement components. `later` proves
  the single reflection arrives strictly after the direct ray at equal speed.
- `path_length` and `travel_time` apply to any finite ordered decomposition
  of the unfolded ray satisfying the per-axis displacement rule. They show
  the sum of physical lengths equals the image distance and hence equals
  sound speed times the recorded delay.

The proofs assume exact arithmetic and a valid partition at all crossings.
They do not certify NumPy's tile selection, order enumeration, sorting,
floating-point tolerances or simultaneous edge/corner reflections.
Run `python -m pytest test/rir/test_rir_path_events.py` from the repository
root for numerical checks including independent sequential mirrors and
direction changes at each bounce through order five.

# Acoustic impedance and passivity

Run `lean Impedance.lean` from this directory. For one frequency let
c = cos(theta) > 0, y = a + ib be normalized admittance, and Gamma = u + iv.
The two real equations in `passive` encode Gamma (c + y) = c - y.

- `denominator` and `absorption_identity` give a positive denominator for
  a ≥ 0 and (1 - |Gamma|²) |c + y|² = 4ca. Thus reflected power is at
  most one, with equality exactly when a = 0.
- `impedance` proves the corresponding normal-incidence bound for
  Gamma = (Z - rho*c_sound)/(Z + rho*c_sound) by reversing the sign.
- `relaxation` and `resonant` establish nonnegative real parts of the
  individual branch responses at real frequencies. `bounce` bounds the
  power after multiplication by a passive complex reflection coefficient.
- `rescale` preserves the reflection equations under common scaling. The
  numerical helper in `physics/impedance/admittance.py` uses a positive
  scale for extreme operands. `path_events/schema.py` accepts positive
  grazing cosines even when the passive denominator is very small.

These results concern individual frequency responses in exact arithmetic.
They do not certify Float64 arithmetic, stability of discretized filters,
or total energy after coherent summation of different propagation paths.
From the repository root run `python -m pytest test/rir/test_acoustic_impedance.py`.

# Hybrid LR4 crossover

Run `lean Crossover.lean` from this directory. The model follows
`puresound/audio/rir/render/crossover.py` at one frequency below Nyquist.
With x = tan(π f/fs) / tan(π fc/fs), the normalized second-order Butterworth
denominator is D = 1 − x² + i√2 x. Cascading two identical sections gives
low and high responses 1/D² and x⁴/D². This transfer model is an input to
the proof. The Python tests compare it against actual filtered impulses.

- `denominator`, `phase_factor`, `allpass` and `complementary` establish
  a common unit-magnitude phase factor and nonnegative amplitude weights
  l = 1/(1+x⁴), h = x⁴/(1+x⁴) summing to one.
- `lr4` combines these contracts. For complex input responses A and B,
  output power is l|A|² + h|B|² − lh|A−B|². Identical inputs preserve
  magnitude. At crossover both weights are 1/2, so opposite phasors cancel.
  This is a frequency-wise bound relative to the gain-adjusted inputs.
- The proof excludes finite-record truncation, gain selection, tail fading,
  output normalization, floating-point error and the physical accuracy of
  the two backends. Its phase factor can change the waveform.

From the repository root run `python -m pytest test/rir/test_rir_crossover_phase.py`
for complex responses, delay interference and match-band edge cases.

# Staggered FDTD stability

Run `lean FDTD.lean` from this directory. The reference implementation
is `puresound/audio/rir/physics/wave/fdtd.py`. In an interior mode, choose
the velocity sign and impedance scaling so that v' = v + k p and
p' = p − k v' − w. Here w is an extra pressure decrement, with no source.
The spatial mode reduction is an assumption.

- `conserved` proves that E = p² + v² + k p v is invariant for w = 0.
  `work` gives the exact change −w(p+p'). `stability` bounds p²+v²
  uniformly in time for 0 ≤ k < 2 and nonnegative extracted work.
- For each axis j, x_j is c dt times the absolute staggered spatial
  symbol. The second-order sine factor is at most 1. `fourth_symbol`
  gives the fourth-order factor 7/6. With k² = 4 Σ x_j², `cfl` yields
  k < 2 whenever (c dt)² Σ (factor / spacing_j)² < 1.
- `critical_pair` exhibits linear growth every two steps at k = 2.
  `supercritical` shows growth in a cone after factoring out alternating
  signs for k > 2. These statements concern an isolated worst-case mode.
- `loaded_form` and `explicit_loss` give a separate energy for a scalar
  memoryless load w = g p. Its sum-of-squares form is positive definite
  for k² + 2g < 4, and it decreases or stays constant for g ≥ 0.

The proofs exclude the full wall-coupled spatial operator, admittance
history, near-wall closures, and floating-point roundoff. In particular,
the fourth-order closure cap of 0.25 is not derived here. Run
`python -m pytest test/rir/test_fdtd_reference.py test/rir/test_fourth_order_fdtd_validators.py`
from the repository root. The 3D rigid-wall test projects a second-order
solution onto a known cell-centered mode on unequal grid spacings.

# Fourth-order centered FDTD boundaries

Run `lean FDTDBoundary.lean` in this directory. The model follows
`fourth_order_mirrored` with `face_quadratic_time_centered` in
`puresound/audio/rir/physics/wave/fdtd.py`. Use impedance-scaled interior
velocity v, signed gradient K = −c dt grad and stacked face traces B.
Wall flux w includes the positive c dt / spacing weight of each axis.

- `balance` tests both source-free weak updates against old and new fields.
  With q the new pressure, grid energy E = ‖p‖² + ‖v‖² + ⟨v,Kp⟩ decreases
  by ⟨w,Bp+Bq⟩. The transpose lift adds all contributions at shared cells.
  `trace_lift` checks one quadratic row scaled by eight.
- `mirrored` and `stencil_bound` use first differences d with zero exterior
  differences. Summing the local squared bound along a line counts each
  d² with weight at most 28. Dividing by 24² gives the squared factor
  (7/6)². Since Σ d² ≤ 4 Σ p², stacking axes gives ‖Kp‖ ≤ 2 f ‖p‖ for
  f = (7/6) c dt ‖1/spacing‖₂. These finite sums are a hand argument.
  `coercivity` uses the resulting bound and a nonnegative squared norm
  to give E ≥ (1−f)(‖p‖²+‖v‖²) for 0 < f < 1.
- `relaxation` uses a = π frequency dt and midpoint input u = (Bp+Bq)/2.
  With old state x, low-pass output y = (x+a u)/(1+a) and next state
  z = 2y−x, storage is (lo+hi)x²/(2a). Eliminating the state yields
  the Tustin recurrence. Each branch's storage increase is bounded by
  twice input times output. Static conductance g ≥ 0 adds loss 2g u².
  Sum with the same positive axis weights to obtain wall storage S.
- `bounded` assumes the grid balance, storage inequalities and coercivity.
  Induction bounds the squared grid norm at every source-free step by
  (E₀+S₀)/(1−f). Grid energy alone can rise as walls release energy.

Lean checks these algebraic steps separately. Matrix assembly, summation
over branches and faces, the Python state representation, the implicit
solve and rounding remain outside Lean. Resonant sections and explicit
predictors are excluded. The solver's 0.25 cap is unchanged.

Run `python -m pytest -q test/rir/test_fdtd_boundary_energy.py` from the
repository root. An independent dense 6×7×8 grid checks the operator norm
and energy budget, then compares 64 corner impulse samples against the
production solver for low-pass and high-pass walls.

# Resonant boundary storage

Run `lean ResonantBoundary.lean` here and
`python -m pytest -q test/rir/test_fdtd_boundary_energy.py` at the repository root.
This extends the preceding centered boundary model to the prewarped Tustin
branches in `PassiveResonantAdmittance.digital_biquad_coefficients`.

For one branch let a = tan(π f dt), d = a/Q, g = peak admittance,
and u = midpoint face pressure. Assume 0 < f dt < 1/2, Q > 0 and g ≥ 0.
The oscillator with old state (x,z) has midpoint velocity
y = (x − a z + d u)/(1 + d + a²), output g y, and new state
(2y − x, z + 2a y). Its storage is S = g(x² + z²)/(2d).

- `biquad` eliminates these states over three samples. Dividing the Python
  numerator and denominator by bilinear_rate² gives the same unnormalized
  coefficients (g d, 0, −g d) and (1+d+a², 2(a²−1), 1−d+a²).
  Prepending two zero steps handles initialization from rest.
- `balance` proves ΔS + 2g y² = 2u g y. With zero input the branch can
  ring while its storage decreases or stays constant.
- `passive` proves nonnegative storage and the work inequality for d > 0.
  `combine` sums these inequalities over any finite list with nonnegative
  weights. Using c dt / spacing on each face supplies the storage and work
  bounds assumed by `FDTDBoundary.bounded`, including shared corner cells.

The algebra assumes exact arithmetic and consistent histories. The mapping
from physical parameters to a and d, equivalence of Python initialization,
and the connection to the grid solver are checked outside Lean. Tests
compare a two-resonance corner RIR with the dense oscillator model and
exercise individual biquads over 256 driven and 3840 undriven samples.
The observed decay threshold is specific to those examples. Passivity
alone supplies no uniform decay rate for arbitrary Q.

# Full grid stability

Track A in [ROADMAP.md](ROADMAP.md) extends the preceding proofs. From
the formal directory, with the pinned Lean toolchain, run in a shell

```sh
build=$(mktemp -d)
lean -o "$build/FDTDBoundary.olean" FDTDBoundary.lean &&
lean -o "$build/ResonantBoundary.olean" ResonantBoundary.lean &&
LEAN_PATH="$build" lean -o "$build/FullGrid.olean" FullGrid.lean &&
LEAN_PATH="$build" lean -o "$build/GridIndex.olean" GridIndex.lean &&
LEAN_PATH="$build" lean Reciprocity.lean &&
LEAN_PATH="$build" lean -o "$build/BoundaryAssembly.olean" BoundaryAssembly.lean &&
LEAN_PATH="$build" lean -o "$build/ImplicitSolver.olean" ImplicitSolver.lean &&
LEAN_PATH="$build" lean -o "$build/Eigenbasis.olean" Eigenbasis.lean &&
LEAN_PATH="$build" lean StateEquivalence.lean
```

`adjacent` bounds squared first differences by four times the line energy.
`filtered` telescopes the neighboring terms in `stencil_bound` with zero
outer differences. Thus `lines` bounds the squared unscaled gradient by
3136 = 4 × 28² times pressure energy. This formalizes the finite sums
previously described by hand. With t_j = c dt/(24 spacing_j) and
f² = 784 Σ t_j², `xyz` gives ‖Kp‖² ≤ 4 f² ‖p‖².

For 0 < f < 1, `stable` combines this estimate, staggered balance and a
finite weighted sum of local passive branches. At any source-free step n,

    (1−f)(‖pₙ‖² + ‖vₙ‖²) ≤ Eₙ + Sₙ ≤ E₀ + S₀.

The result assumes the three layouts preserve the pressure norm and
represent K, the expanded velocity square is nonnegative, pairings are
symmetric, and the weak updates and wall work match. Local storage and
work inequalities are inputs, such as those proved for resonant branches.
`implicit_unique` rules out distinct solutions given a definite norm and
the homogeneous energy identity with nonnegative face gains. It does not
establish existence. No conclusion extends to explicit predictors or
floating-point roundoff. Run the boundary energy tests above for comparisons
of the Python divergence with dense transposes on 6×6×6 and 7×8×9 grids.

## A1. Rectangular indexing and interior adjoint

Run the full grid commands above. In GridIndex.lean each pressure field
is a function on Fin nz × Fin ny × Fin nx in NumPy order. The X, Y, Z
line families enumerate (z,y), (z,x), (y,x) respectively, then traverse
the remaining coordinate in ascending order. The list of interior faces
concatenates these families in X, Y, Z order. In the solver convention
use signed scales −c dt/(24 spacing) in that same order.

- `pick` and `expand` reconstruct any field from unit cells. `partition`
  exchanges finite sums and `layout` derives the three-axis norm identity.
- `linear` propagates linear combinations through first differences and
  the mirrored stencil. `divergence` pairs velocity with each column K eᵢ.
  `adjoint` proves ⟨p,div v⟩ = ⟨v,Kp⟩ by expanding p in this basis.
- `indexedStable` specializes `FullGrid.stable` to these operators. The
  pressure equation is pointwise and velocities use zero-extended list
  addition. Starting at rest, each velocity update uses the fixed face
  layout. The wall lift and work contracts remain inputs for A2.

The column definition specifies a dense transpose. Equivalence with the
optimized NumPy scatter for arbitrary sizes remains outside Lean. The
boundary energy test batches all interior unit velocities on 6×6×6 and
7×8×9 grids, comparing every coefficient against independent gradient
rows. It uses Z, Y, X block order for both sides of the comparison.

## A2. Six-wall assembly

Run the full grid commands above. BoundaryAssembly.lean uses dimensions
(z+6, y+6, x+6) to enforce the solver minimum. For each tangential index
pair, ends enumerates both inward triples starting at opposite walls.
The low side uses outward flux equal to minus the Cartesian velocity,
the high side uses positive Cartesian velocity, both impedance-scaled.
Each trace has coefficients (15, −10, 3)/8. For signed gradient scales
(a,b,c), the corresponding positive flux weights are −24 times the scales.

- `faceCount` counts the two ends of every line in all three directions.
  Each face sample is paired with the same finite list of branch labels.
  Inactive branches may use zero conductance.
- `transpose` expands the weighted lift on unit cells. Its sum includes
  all overlapping samples, with no disjoint-support assumption at edges
  or corners. `midpointWork` splits the resulting work across time levels.
- `budget` derives local passivity from static, relaxation or resonant
  steps. `assembledStable` supplies all wall contracts to indexedStable.
  It assumes the pointwise updates, midpoint inputs and branch equations
  hold with shared storage across steps. It does not construct solutions
  or verify Python history buffers. The implicit solve is track A3.

The boundary energy tests check all 292 unit outward fluxes on a 6×7×8
grid against the mimetic divergence. A separate corner RIR comparison
runs the implicit solver with distinct static conductances on six walls
and two resonances per wall.

## A3. Implicit pressure solve

Run the full grid commands above. For each face sample use e = 1/8 and
g = c dt times normalized feedthrough divided by twice the axis spacing.
The RHS includes the previous pressure, divergence, source, old half of
the feedthrough term and explicit filter histories. It may be arbitrary.

- `form`, `symmetricGram`, `definite` and `coercive` give the symmetric
  quadratic form ‖p‖² + Σ gⱼ (Bp)ⱼ², strictly positive for nonzero p
  when all gains are nonnegative. This part needs no eigenbasis.
- `collapse` eliminates the two tangential sums at a cell. `assemble`
  reduces equality of the six-face operator and the sum of the identity
  and three axis loads to the two-end action on each 1D line.
- `Basis` assumes exact inverse transforms and one-dimensional
  diagonalization. `interchange`, `cancel` and `diagonal` prove the XYZ
  transforms commute across axes, undo each other in the same axis order,
  and give denominators 1 + λx + λy + λz. `lower` tests the Gram bound
  on inverse-transformed unit modes to prove every denominator is ≥ 1.
- `uniqueSolve` characterizes the answer as the inverse transform of
  the transformed RHS divided componentwise by those denominators.
  `sixWallSolve` derives existence and uniqueness over an ordered field
  under the stated line and basis contracts. These require a common load
  per axis across parallel lines, as for uniform feedthrough per wall.

The 3×3 blocks in fdtd.py are scaled outer products of the trace weights
and their reversal, with identity basis on intervening cells. A3.1 constructs an independent basis for these blocks. Lean does
not certify numpy.linalg.eigh. The full-pressure
test compares every output cell and residual for one deterministic random
RHS per grid (6×6×6 and 6×7×8), including one rigid wall. Run
`python -m pytest -q test/rir/test_fdtd_boundary_energy.py`.

## A3.1 Analytic wall eigenbasis

Run the full grid commands above. For a wall with effective gain g
(including the midpoint factor and Courant weight), let w = (15,−10,3).
The load is (g/64) w wᵀ. In inward order the forward transform has rows

    15  −10   3
     2    3   0
    −9    6  65

Their squared norms are 334, 13 and 4342. The first row sees eigenvalue
334g/64 and the other two see zero. For g = 0 the entire block vanishes.
The inverse uses the transposed rows divided by their squared norms.
Keeping integer rows avoids square roots and fixes the basis even for
repeated eigenvalues.

- `analytic` builds an ImplicitSolver.Basis for any axis of length n+6.
  The far end is indexed in reverse. Interior entries pass unchanged
  through the transforms and contribute zero load.
- `rankOne` and `line` identify this load with both trace lifts.
  `uniquePressure` applies sixWallSolve over an ordered field for any
  RHS and six nonnegative gains, each constant across its wall.
  No eigenvectors, line identities or reciprocal witnesses are inputs.
- The full-pressure test compares the analytic tensor product, dense Gram
  solve and production solver on the same two grids. Compare solutions,
  since NumPy may choose different bases for repeated eigenvalues.
  Production continues to use numpy.linalg.eigh. No performance change
  or general floating-point error bound is claimed.

## A3.2 Filter state equivalence

Run the full grid commands above. StateEquivalence.lean models the
normalized coefficients used by boundary_velocity and
boundary_normalized_history in physics/wave/fdtd.py. Here u is the
midpoint pressure, d₀ is direct feedthrough and H is history before the
current sample. The outward normalized flux is d₀ u + H.

- For relaxation use a = π f dt, b = 1/(1+a). The low-pass taps are
  (ab, ab, (a−1)b). Its zero-input contribution is b x for oscillator
  state x, so H = (lo−hi)b x and d₀ = lo ab + hi(1−ab).
- For resonance use a = tan(π f dt), d = a/Q, b = 1/(1+d+a²), peak g.
  The two direct-form history combinations are H = gb(x−az) and
  b₂ u₁ − a₂ o₁ = gb(−x−az), where o₁ is the previous scaled output.
  The direct term is d₀ = gdb. Neither invariant divides by the gain.
- `relaxRun` and `resonantRun` induct from rest for any input sequence.
  They produce the Realized contract (nonnegative feedthrough and a
  passive Branch step) with storage shared across consecutive steps.
  `staticStep` covers a constant conductance.
- `groupedGram` sums the branch loads at each face. `pressureExists`
  uses the analytic solver for wall-uniform nonnegative gains.
  `unsplit` recombines the implicit half of the new trace with the old
  half and the full history. `implicitStable` takes the resulting
  source-free solve, midpoint, velocity update and local Realized
  contracts to the all-time bound from A2.

The proofs take normalized taps, storage scales and signs as model inputs.
The conversions from physical frequencies and Q, array indexing in Python,
floating-point clamping and numerical eigensolver are not verified by Lean.
The bound assumes no external forcing during the interval. Tests also
exercise driven transients, including injected work in the dense energy
budget, then check free decay. Run
`python -m pytest -q test/rir/test_fdtd_boundary_energy.py`.

# FDN network and RT60

From formal, with the pinned Lean toolchain, run

```sh
build=$(mktemp -d)
lean -o "$build/FDN.olean" FDN.lean &&
LEAN_PATH="$build" lean FDNNetwork.lean
```

This specializes the earlier FDN model to the default design in
`render/multiband_fdn.py`. Consider one band after excitation stops.

- `Sylvester` applies the two half-size transforms and combines their sums
  and differences. `orthogonal` cancels the squared amplification 2ⁿ
  with the final scale squared, including both permutations and signs.
- `slices` matches the two block slices to modular offsets. `visitOnce`
  proves coverage and uniqueness. `fifo` changes coordinates from a
  circular buffer to oldest-first queue order. `block` proves that a
  block fitting in the queue reads its original prefix and appends the
  writes after the untouched suffix. Production limits the block to the
  shortest line. These are local lemmas about the scalar model.
- Let N = sample_rate × target_rt60_s and q = 10^(−6/N). The pressure
  gain on a delay of length d is 10^(−3d/N). Its square is q^d.
  `gainLaw` proves the integer power identity for a per-sample pressure
  multiplier. The conversion from real exponentials is outside Lean.
- For oldest-first slot j starting at zero, weight its squared sample
  by q^(d−1−j). Each surviving slot loses a factor q per step. The
  departing slot would contribute q^d times its squared sample after
  decay, exactly the post-gain energy supplied to the lossless mixer.
  `accounting` and `exactDecay` give W(n) = q^n W(0) for every Run.
  A Run pairs a Tick on nonempty queues with a Mixer at each step.
- For 0 < q ≤ 1 and D = longest delay minus one, `comparison` proves
  q^D E(n) ≤ W(n) ≤ E(n) for ordinary stored energy E. `envelope`
  bounds E(n) between q^(n+D) E(0) and q^n E(0)/q^D.
  If N is integral and 10⁶ q^N = 1, `rt60` gives 10⁶ W(N) = W(0).
  For N ≥ D, `bracket` bounds E(N−D) from below and E(N+D) from
  above by E(0)/10⁶. No rounding rule for fractional N is assumed.

These guarantees concern delay storage. Output projections can cancel,
and filtering and finite-record regression affect measured decay. Run
`python -m pytest -q test/rir/test_multiband_fdn.py` from the repository
root for mixer columns, block/scalar comparisons, state trajectories,
and existing measured-band tests.

# Shoebox lattice completeness

Run `lean ImageLattice.lean` from formal and
`python -m pytest -q test/rir/test_image_lattice.py test/rir/test_rir_path_events.py`
from the repository root. The model follows path_events/geometry.py.

Coordinates are integer multiples of a common unit, so rational inputs can
be scaled exactly. Assume positive dimensions and source and receiver
strictly inside each interval. The direct path is generated separately.

- `tile`, `neighbor` and `physicalMirror` connect the signed floor-division
  image formula to adjacent tiles and reflections in the original room.
  Disjoint open tiles imply injectivity for a fixed source.
- `Reach` permits any sequence of at most n physical mirrors, including
  cancellations. `minimum` shows that the minimum length is the Manhattan
  degree. `enumeration` and `noDuplicates` check the nested, shrinking
  ranges before output sorting. Different mirror sequences can reach the
  same tile. The enumerator counts images once, not all generating words.
- `crosses` proves the open interval test for integer wall planes and
  `uniquePlanes` excludes duplicates. `indexedPlanes` enumerates the same
  planes from the receiver side. `inverseWord` recovers an axis index from
  its wall count and first side in this reverse order. `noRepeatedWords`
  proves uniqueness of the resulting three-axis signatures.
- `events` expresses hit times on the common denominator given by the
  product of the three absolute ray displacements (one for a zero
  displacement). `commonScale` cancels the third factor when testing a
  pair. `sameAxis` rules out ties between distinct parallel planes.
  `exactExclusion` characterizes the retained lattice by absence of
  simultaneous hits after sorting. `sortedCheck` also works with a positive
  gap in common ticks. Python uses 1e-10 in normalized ray time, so a
  sufficiently close pair of distinct hits can also be excluded.

The independent Python checks use breadth-first physical mirrors at all
supported budgets 0 through 20. For two rooms through order six, a rational
reverse ray follows the next wall and reflects the target back toward the
source. It checks face order, positions, tie groups and physical exclusion.
Diagnostic grouping does not model scattering at an edge. Lean does not
establish Float64 equivalence, visibility through objects, radius clipping,
or completeness for arbitrary geometries or continuous specular paths.

# Digital impedance

From formal, run with the pinned toolchain

```sh
build=$(mktemp -d)
lean -o "$build/Impedance.olean" Impedance.lean &&
LEAN_PATH="$build" lean DigitalImpedance.lean
```

The model follows physics/impedance/admittance.py. Write z for the
forward shift and K for the bilinear rate. After clearing powers of z
and common scales, the complex substitution is s = K(z−1)/(z+1).
Use a = ω₀/K and d = damping/K.

- For relaxation K = 2 sample_rate. The denominator is a(z+1)+(z−1),
  with numerator lo a(z+1)+hi(z−1). The warped analog frequency in Hz
  is sample_rate tan(π f/sample_rate)/π. No prewarp is applied.
- For resonance the denominator is (z−1)²+d(z²−1)+a²(z+1)² with
  numerator peak d(z²−1). K = ω₀/tan(π f₀/sample_rate) is chosen
  separately for each branch. The branch response at f₀ is peak
  with zero imaginary part. Other branches and the static term can
  change both magnitude and phase of the total response there.
- `relaxationTaps` and `resonantTaps` check the coefficient scaling.
  `relaxationPoles` and `resonantPoles` exclude denominator roots
  with |z| ≥ 1. The quadratic proof uses the real part of the product
  with the conjugate of z²−1 and checks z = ±1 explicitly.
- `Safe` requires positive denominator power and a nonnegative numerator
  dot denominator. `relaxationPair` and `resonantPair` prove this condition
  on the closed exterior disk. `rescalePair` covers common nonzero real
  scaling. `assembled` combines finitely many sections, a nonnegative
  conductance and the Cayley transform. For incidence cosine c > 0,
  the reflection denominator has positive power and |Γ| ≤ 1.
- `halfAngle` assumes C²+S²=1 and S=t C for t = tan(θ/2).
  The warp lemmas factor out z+1 or its square. `prewarp` uses the
  reciprocal of the positive tangent at resonance. `nyquist` checks
  z = −1 without a tangent. The model assumes valid positive scales,
  nonnegative branch strengths and sub-Nyquist resonances.

These are exact algebraic statements. They do not certify transcendental
library calls, floating-point coefficient generation, root finding,
polynomial convolution code or near-cancellation error. Run
`python -m pytest -q test/rir/test_acoustic_impedance.py test/rir/test_fdtd_boundary_energy.py`
for warped responses, pole checks, mixed branches and history regressions.

# Rectangular room modes

Run `lean Modal.lean` from formal. From the repository root run
`python -m pytest -q test/rir/test_modal_math.py test/rir/test_rir_modal_reference.py test/rir/test_dynamic_modal.py test/rir/test_fdtd_reference.py`.

The real rigid-wall model uses x = nx/Lx, y = ny/Ly, z = nz/Lz and
2f = c sqrt(x²+y²+z²). `rigidFrequency` verifies the Helmholtz residual
after supplying the cosine second derivatives and frequency formula.
`axisLimit` bounds each nonnegative component by the radial cutoff.
The analysis helper excludes the uniform mode. Distinct triples at a
shared frequency must be retained individually.

For N midpoint samples, `harmonicEdges` uses sine addition at cell edges,
equal endpoint sines and a reciprocal of 2 sin(kπ/(2N)). The finite
telescope gives zero mean for nonzero harmonics below 2N. Given these
witnesses and product-to-sum, `cosineGram` derives the diagonal Gram
matrix with entries N at DC and N/2 elsewhere for indices below N.
`tensor` separates the three spatial sums. This establishes discrete
orthogonality under those identities. Continuous differentiation,
trigonometric identities and continuous integration are not formalized.

In render/low_frequency/pytard.py, v2 source scaling is 8 Nx Ny Nz / V.
Each receiver factor contributes 1/Nj, halved for a zero index.
`coupling` reduces their product to the reciprocal spatial weight
2^(number of nonzero indices) / V times the two mode values. The
analytic_modal.py probe uses a separate engineering amplitude including
0.015 and the first-to-current frequency ratio. Its scale differs from
the v2 Green function.

For v2 let r = exp(−γ dt), θ = sqrt(ω²−γ²) dt and c = cos θ.
`underdamped` checks the 0.95ω cap for ω > 0. `impulse` verifies the
sampled damped sine given initialization and the sine recurrence.
`trajectory` proves the homogeneous quadratic form
E(x,y) = x² − 2rcxy + r²y² scales by r² per step. `energyBound`
shows E ≥ sin²(θ) x² under the unit-circle identity. This does not
bound amplitude at zero sine. v2 suppresses DC and modes at or above
Nyquist. Material-to-rate calibration and the FFT approximation are
outside the recurrence proof.

For a finite frequency-sorted candidate list, `sampleBound` and
`truncation` bound the pointwise omitted sum by the sum of omitted
absolute amplitudes times their decay envelopes. `parsevalTail` gives
the exact spatial squared error for pairwise orthogonal discarded fields
on a common grid. A single receiver generally has cross terms. Neither
result bounds modes outside the candidate set, the infinite Green series,
or complex impedance eigenfunctions.

# Fractional delay and transport

From formal run `lean LagrangeOrders.lean` and `lean FractionalDelay.lean`.
From the repository root run
`python -m pytest -q test/rir/test_fractional_delay_math.py test/rir/test_rir_path_band_effects.py test/rir/test_rir_path_events.py test/rir/test_dynamic_reception.py test/rir/test_dynamic_receiver.py test/rir/test_dynamic_sampling.py`.

- The forward Lagrange renderer uses nodes 0 through n after splitting
  the integer delay and snapping fractions within 1e-12 of an endpoint.
  `allOrders` checks integer polynomial coefficients by kernel reduction.
  With n! clearing all denominators, the kth weighted moment has only
  one nonzero coefficient, n! at degree k, for 0 ≤ k ≤ n and 1 ≤ n ≤ 8.
  The explicit cubic identity is also checked over a commutative ring.
- For the 40-tap causal wideband FIR, assume table rows meet their four
  moment constraints. Interpolate from phase t to t+h with weight u,
  h = 1/1024. Constant and first moments remain exact. The second moment
  exceeds the ideal by V = u(1−u)h² ≤ h²/4. The third residual is
  V(3t+(1+u)h). `allpass` checks the near-Nyquist target's numerator
  and denominator powers, not the fitted FIR. `gain` bounds the power
  of a complex chord from above, with no corresponding flatness guarantee.
- The 32-tap sinc regression samples 2049 phases and 897 frequency bins
  through 7/8 Nyquist. The sampled peak absolute deviation is about
  0.01222 dB. Midpoint table interpolation has tap L1 error below 1.65e-6
  on that grid. These measurements are not continuum bounds.
  `interpolationError` is a one-sided h²/4 bound times a Taylor remainder
  constant. Apply it also to the negated component for a two-sided bound.
  `errorBudget` bounds finite filtering or clipping error by the input
  peak times the sum of absolute tap errors.
- Sinc support begins at floor(delay)−15. The arrival-safe renderer
  switches reflected paths to sinc only for an integer gap of at least
  16 from the direct sample. It uses a forward kernel on the direct path.
  Dynamic transport instead uses zero-extended sinc reads, which can
  overlap the signal even when the requested center lies outside it.
- For affine delay d+s e, the inverse emission-time slope is 1/(1+s).
  `inverseSegment` checks the interpolation identity. `phaseRate`
  checks the corresponding phase increment before aliasing or FIR error.
  For a delay Lipschitz constant q < 1, an arrival residual of at most
  ε yields a one-sided timing bound (1−q) Δe ≤ ε. See Propagation.lean
  for arrival ordering. No amplitude Jacobian is assumed.

## Occlusion

Run `lean Occlusion.lean` in this directory. The Python regression cases
are in [test_occlusion_math.py](../test/rir/test_occlusion_math.py).

For a direct ray, assume unique objects and one correctly classified
entry/exit interval per hit. The prism routine spans the first to last
occupied parameter even for a concave footprint with gaps. `crossing`
assumes an invertible 2D determinant. `reverse_interval` maps the same
points under ray reversal. `ordered_hits` specifies sorting labeled
endpoints globally, retaining ties. Python groups coincident endpoints
within 1e-10 m per coordinate. Neither tolerance handling nor the Python
sort implementation is formally verified.

At a fixed frequency, `direct` filters objects before expanding endpoints.
For each energy fraction T in [0,1], loss is (1−T) times the incoming
energy. This includes all energy leaving the forward beam. Separating it
into absorption and reflection requires a valid material partition
(also A+T ≤ 1 for scalar inputs). `reorder` permits any permutation.
The ledger excludes repeated reflections and paths around edges.

`pressure` takes the square-root relations for peak and normalized gain
as hypotheses. Between samples, `blend` bounds squared linear pressure
by interpolated power for a common convex weight. This does not certify
continuous spectral accuracy. For the separate Fresnel model, `screen`
expands the squared magnitude of 1−(1−t)(a+ib) with pressure transmission
t and complex aperture a+ib. Interference can raise local intensity above
one. The identity gives no global field energy or diffraction accuracy bound.

## Prism diffraction

Run `lean Diffraction.lean` in this directory. See
[test_prism_diffraction.py](../test/rir/test_prism_diffraction.py) for a
complex erfcx cross-check of the SciPy Fresnel calculation and a two-bend
screen with varying transmission.

For a blocked ray of length D > 0, take one selected polyline of length L,
sound speed c > 0 and frequency f ≥ 0. The model uses a single equivalent
knife edge with excess a = L − D and v = √(4af/c). The pressure multiplier
is O P(v), where O is the product of 1 − √T over distinct touched objects
and P is the magnitude of the complex Fresnel tail divided by √2.
Assume energy transmission T in [0,1]. Before directivity, spreading gives
gain O P(v)/L ≤ 1/(2D). At grazing, P(0) = 1/2.

The following analytic inputs remain external to Lean.

- With z = (1−i)√π v/2, twice P equals |erfcx(z)|. Its integral uses
  normalized weights 2 exp(−s²)/√π on s ≥ 0 and factors exp(−2zs)
  of modulus at most one. Projecting onto the resultant direction gives
  2P ≤ 1. Lean checks the finite weighted projection inequality and
  `routeGain` assumes the continuous bound.
- Between u and v the Fresnel integrand has unit modulus. The distance
  between normalized complex tails is at most (v−u)/√2 for u ≤ v.
  Given this chord bound and the norm triangle inequalities, `tailChange`,
  `parameter` and `transition` give
  |O P(v) − O P(u)|² ≤ 2(b−a)f/c for excesses a ≤ b and fixed O.

These bounds apply at individual frequency samples. They do not cover
switching visible routes, changing materials, coherent sums, wedge phase,
or errors in the finite visibility graph and floating-point evaluation.

# Finite hybrid records

Run `lean Hybrid.lean` and `lean Crossover.lean` here. The independent
[finite-record tests](../test/rir/test_hybrid_math.py) compute Butterworth
coefficients by bilinear substitution, convolve each section twice and
compare the resulting waveforms with the Python SOS path.

For each channel let A be floor(distance × sample rate / sound speed),
assuming positive rate and sound speed above the renderer's safety floor.
The low branch is clipped at A. The high backend must already be silent
for n < A. Assume subsequent early-field edits preserve those zeros.
`support` proves zero output there, including when A exceeds the record.
It does not require a nonzero sample at A. The proof concerns support,
not streaming causality. Matching and normalization inspect the full record.

Treat the cascades as linear time-invariant filters with zero initial
state. Let L,H bound absolute input samples after transducer gains and
early edits. `blend` covers the convex fallback. The coherent transition
with an added weighted pressure needs its own input bound. Let G bound
the applied low gain (use 1 on bypass), with ordered nonnegative clipping
limits when matching. A fixed channel gain commutes with linear filtering,
so both legacy and v2 fit the model even though they estimate different gains.

For sample n, let Kₗ and Kₕ be the sums of absolute cascade impulse
responses through lag n. `calibrated` gives |output[n]| ≤ G Kₗ L + Kₕ H
for any fade multiplier of magnitude at most one. This finite bound
requires no infinite-tail estimate. A zero final weight forces silence
even after scaling. Without a fade the final sample need not vanish.

`delivery` uses the post-fade peak across all channels. In peak-normalized
mode, peak > 1e-9 and target > 0 enable a common scale satisfying
scale × peak = target. Otherwise the existing bound remains. This does
not impose a unit ceiling on calibrated output. The exact arithmetic
model excludes floating-point error, including final float32 conversion.

# FDTD reciprocity

Run the Track A build above through `Reciprocity.lean`. The proof imports
the finite sum interchange from GridIndex. The
[raw exchange tests](../test/rir/test_fdtd_reciprocity.py) use
`simulate_fdtd_reference` without DC removal, swapping both the coordinates
and any spatial weights. The transfer is between pressure ports with the
same injection and observation functionals in the two experiments.

Assume zero initial state and stationary pressure equations. For impulse
source s and pressure sequence p, at each time t and test field v require

    Σ(i=0..t) K[t−i](p[i],v) = δ[t=0] s(v).

The expected mirrored centered discretization uses a sum of terms
w[k] T(p) T(v) at lag k. Cell rows represent the pressure difference
(weights 1, −1, then zero). Integrating the staggered velocity gives
gradient rows at positive lags with the transpose divergence. Each wall
uses its own face trace for both sampling and lifting. For scalar wall
impulse response g the centered weights are proportional to g[0]/2 at
lag zero and (g[k]+g[k−1])/2 thereafter. The room need not be geometrically
symmetric and different walls may have different responses. This mapping
assumes exact elimination of the internal states and an exact implicit solve.

For a second impulse r with solution q, set t = n−j and v = q[j].
Summing over j gives s(q[n]). The triangle i+j ≤ n is invariant under
swapping i and j. Symmetry of each K then gives r(p[n]). No commutation
of different lag matrices is required. The driven theorem assumes the
usual zero-state convolution representation for a common waveform.

The one-sided stencil may violate this contract. The wrapper
`simulate_reciprocal_fdtd_reference` returns the arithmetic mean and
records the raw discrepancy. Agreement after averaging alone provides
no evidence of native reciprocity. The proof excludes floating-point
roundoff, time-varying walls and unmatched directional transducers.

# Spatial array and ear models

Run `lean Spatial.lean` here. [Python checks](../test/rir/test_spatial_math.py)
use a controlled plane impulse, independent rotation matrices and synthetic
ear FIRs. Array timing lives in `render/spatial_late_field.py`. The
`render/arrays.py` helpers only handle array shapes and lengths.

For propagation unit vector u, centroid C, sensor position x and aperture
radius R ≥ ‖x−C‖, the nominal delay in samples is
(R + (x−C)·u) fs/c. The projection proof uses the squared cross product
identity. For positive sample rate and sound speed this delay lies in
[0, 2R fs/c]. The common offset cancels in differences, giving
|Δsamples| ≤ ‖x₁−x₂‖ fs/c. Absolute time here is relative to the delayed
centroid reference. The reported maximum in Python includes the margin.
The bound describes the requested delay, not the peak of an interpolated
or truncated waveform.

Arrival is −u. First-order ACN/SN3D orders components W,Y,Z,X.
The listener transform leaves W unchanged and rotates X,Y,Z with
unit sine/cosine pairs. The signed pressure law α+(1−α)cos θ lies
in [−1,1] for α in [0,1]. This includes negative figure-eight lobes.

The analytic decoder gives L=(W+Y)/2 and R=(W−Y)/2. Reflecting Y
swaps ears. Each gain lies in [0,1] for a unit plane wave with W=1.
This single-tap demo introduces no interaural delay. For supplied FIRs,
the support lemma applies per channel with zero prehistory. Summation
can cancel an onset. Neither individual HRTF gains nor localization
accuracy follow from the demo bounds.

# Temporal metrics

Run `lean Metrics.lean` here. See [temporal tests](../test/rir/test_temporal_math.py)
and [metric integration tests](../test/rir/test_rir_metrics.py).

- After the selected arrival, the Schroeder integral is the energy of
  each remaining suffix. For positive total energy the normalized floor
  preserves order. For the corrected curve, subtracting expected noise
  can cause local increases. Clipping to zero and taking a running minimum
  keeps each new value between zero and the preceding value.
- For 0 < q < 1 and initial energy E > 0, use bins E(1−q)qᵏ up to
  k = N−1 and a final residual E qᴺ. Every suffix has energy E qᵏ.
  With q = 10^(−6/(fs T)), the normalized dB slope is −60/T.
  Lean checks the suffix identity and the centered least-squares algebra
  given affine dB samples, their corresponding means and positive time
  variance. Log identities and monotonicity are external assumptions.
  Simply truncating an exponential omits the residual and biases the fit.
- DRR and clarity ignore pre-arrival energy. The split sample belongs
  to the late window. A nonpositive late energy returns positive infinity,
  including silence. A positive late energy uses a numerator floor of
  1e−12. Subtracting logarithms avoids overflow of the intermediate ratio.
  Squaring and accumulating extreme samples can still underflow or overflow.
- Empty decay arrays and all-NaN silent curves yield no estimate.
  `reject` covers finite fit eligibility, including the v2 requirement
  of at least 10 dB of extrapolated headroom after the fit. Python tests
  cover sentinels, nonfinite inputs and corrected curves. The proof does
  not validate automatic arrival selection or noise-floor estimation.
