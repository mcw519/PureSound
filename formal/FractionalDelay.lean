import Std

namespace PureSound.FractionalDelay
open Std Lean.Grind
variable {R : Type} [CommRing R]

-- Numerators of the four forward Lagrange taps with denominator six.
theorem cubic (t : R) :
    let a := -(t-1)*(t-2)*(t-3)
    let b := 3*t*(t-2)*(t-3)
    let c := -3*t*(t-1)*(t-3)
    let d := t*(t-1)*(t-2)
    a+b+c+d = 6 ∧ b+2*c+3*d = 6*t ∧
    b+4*c+9*d = 6*t*t ∧ b+8*c+27*d = 6*t*t*t := by
  dsimp
  grind

def blend (u a b : R) := (1-u)*a + u*b
def power (a b : R) := a*a+b*b

-- A single component of a moment or complex frequency response.
def response : List (R × R × R) → R → R
  | [], _ => 0
  | (a,b,w)::xs, u => blend u a b*w + response xs u

theorem linear (xs : List (R × R × R)) (u : R) :
    response xs u = blend u (response xs 0) (response xs 1) := by
  induction xs with
  | nil => simp [response,blend]; grind
  | cons p xs ih =>
    obtain ⟨a,b,w⟩ := p
    simp only [response]
    rw [ih]
    unfold blend
    grind

-- Exact residuals when adjacent wideband table rows obey the four
-- moment constraints at phases t and t+h.
theorem moments (t h u : R) :
    let f := t+u*h
    let variance := u*(1-u)*h*h
    blend u 1 1 = 1 ∧ blend u t (t+h) = f ∧
    blend u (t*t) ((t+h)*(t+h)) - f*f = variance ∧
    blend u (t*t*t) ((t+h)*(t+h)*(t+h)) - f*f*f =
      variance*(3*t+(1+u)*h) := by
  dsimp
  unfold blend
  grind

theorem allpass (p x y : R) (unit : power x y = 1) :
    power (p+x) y = power (1+p*x) (p*y) := by
  unfold power at *
  have h := congrArg (fun a => p*p*a) unit
  grind

theorem chord (u a b c d : R) :
    power (blend u a c) (blend u b d) =
    blend u (power a b) (power c d) - u*(1-u)*power (a-c) (b-d) := by
  unfold power blend
  grind

-- Offset j in a 2H tap kernel. pad = 2H in fractional_read.
theorem support (whole H j : Int) (_width : 2 ≤ H) (tap : 0 ≤ j ∧ j < 2*H) :
    whole-H+1 ≤ whole-H+1+j ∧ whole-H+1+j ≤ whole+H := by omega

theorem arrivalSafe (direct whole H : Int) (guard : H ≤ whole-direct) :
    direct < whole-H+1 := by omega

theorem gather (n whole H j : Int) (_size : 0 ≤ n) (_width : 2 ≤ H)
    (tap : 0 ≤ j ∧ j < 2*H) :
    let i := whole-H+1+j
    (-H ≤ whole ∧ whole < n+H → 0 ≤ i+2*H ∧ i+2*H < n+4*H) ∧
    (whole < -H ∨ n+H ≤ whole → i < 0 ∨ n ≤ i) := by
  dsimp
  omega

theorem emptyWindow (start n j : Int) (late : n ≤ start) (tap : 0 ≤ j) :
    n ≤ start+j := by omega

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

private theorem sq (x : R) : 0 ≤ x*x := by
  by_cases h : 0 ≤ x
  · exact OrderedRing.mul_nonneg h h
  have h' : 0 ≤ (-x)*(-x) := by apply OrderedRing.mul_nonneg <;> grind
  grind

private theorem mono {a b c : R} (ha : 0 ≤ a) (h : b ≤ c) : a*b ≤ a*c := by
  have := OrderedRing.mul_nonneg ha (show 0 ≤ c-b by grind)
  grind

theorem gain (u a b c d bound : R) (lo : 0 ≤ u) (hi : u ≤ 1)
    (left : power a b ≤ bound) (right : power c d ≤ bound) :
    power (blend u a c) (blend u b d) ≤ bound := by
  have pos : 0 ≤ 1-u := by grind
  have dist : 0 ≤ power (a-c) (b-d) := by
    unfold power
    have := sq (a-c)
    have h := sq (b-d)
    grind
  have h := OrderedRing.mul_nonneg (OrderedRing.mul_nonneg lo pos) dist
  have l := mono pos left
  have r := mono lo right
  rw [chord]
  unfold blend
  grind

theorem varianceBound (h u : R) (lo : 0 ≤ u) (hi : u ≤ 1) :
    0 ≤ u*(1-u)*h*h ∧ 4*(u*(1-u)*h*h) ≤ h*h := by
  have pos := OrderedRing.mul_nonneg (OrderedRing.mul_nonneg lo (show 0 ≤ 1-u by grind)) (sq h)
  have := sq ((2*u-1)*h)
  grind

-- For a component of a smooth kernel, assume the two endpoint Taylor
-- remainders are bounded by M times the squared offset (M = sup |f''|/2).
theorem interpolationError (u h x slope a b M : R)
    (lo : 0 ≤ u) (hi : u ≤ 1) (hm : 0 ≤ M)
    (left : a-x+slope*u*h ≤ M*(u*h)*(u*h))
    (right : b-x-slope*(1-u)*h ≤ M*((1-u)*h)*((1-u)*h)) :
    4*(blend u a b-x) ≤ M*h*h := by
  have l := mono (show 0 ≤ 1-u by grind) left
  have r := mono lo right
  have v := mono hm (varianceBound h u lo hi).2
  unfold blend
  grind

-- Compare two finite filters aligned on a common sample grid. Missing
-- and clipped taps are zero. Each entry gives a delta, input and |delta| bound.
theorem errorBudget (xs : List (R × R × R)) (B : R)
    (valid : ∀ p ∈ xs, -p.2.2 ≤ p.1 ∧ p.1 ≤ p.2.2 ∧ -B ≤ p.2.1 ∧ p.2.1 ≤ B) :
    let err := (xs.map fun p => p.1*p.2.1).sum
    let limit := B*(xs.map fun p => p.2.2).sum
    (-limit) ≤ err ∧ err ≤ limit := by
  induction xs with
  | nil => simp; grind
  | cons p xs ih =>
    obtain ⟨x,y,m⟩ := p
    have head := valid (x,y,m) (by simp)
    have tail := ih (fun p h => valid p (by simp [h]))
    simp only [List.map_cons,List.sum_cons] at *
    by_cases h : 0 ≤ x
    · have l := mono h head.2.2.1
      have r := mono h head.2.2.2
      have b := mono (show 0 ≤ B by grind) head.2.1
      grind
    have hn : 0 ≤ -x := by grind
    have l := mono hn head.2.2.1
    have r := mono hn head.2.2.2
    have b := mono (show 0 ≤ B by grind) (show -x ≤ m by grind)
    grind

-- Arrival times at emissions i and i+1 are i+d0 and i+1+d1.
theorem inverseSegment (i d0 d1 r u : R) (monoTime : 0 < 1+d1-d0)
    (inside : i+d0 ≤ r ∧ r ≤ i+1+d1)
    (interp : u*(1+d1-d0) = r-(i+d0)) :
    0 ≤ u ∧ u ≤ 1 ∧ i+u+blend u d0 d1 = r := by
  have low : 0 ≤ u := by
    by_cases h : u < 0
    · have := OrderedRing.mul_pos (show 0 < -u by grind) monoTime
      grind
    grind
  have high : u ≤ 1 := by
    by_cases h : 1 < u
    · have := OrderedRing.mul_pos (show 0 < u-1 by grind) monoTime
      grind
    grind
  unfold blend
  grind

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem doppler (s d x y r t : R) (first : r = x+(d+s*x))
    (second : t = y+(d+s*y)) :
    (1+s)*(y-x) = t-r := by grind

-- A lower bound on the arrival slope controls inverse timing error.
-- Take trueTime ≤ approx for the upper estimate, or swap the two
-- instants for the lower estimate. A useful margin requires q < 1.
theorem inverseError (q trueTime approx dTrue dApprox target err : R)
    (exactMap : trueTime+dTrue = target)
    (slope : -(q*(approx-trueTime)) ≤ dApprox-dTrue)
    (residual : approx+dApprox-target ≤ err) :
    (1-q)*(approx-trueTime) ≤ err := by grind

-- A discrete tone with phase increment omega sees omega/(1+s) on an
-- affine interval. A positive reception slope is needed for inversion.
theorem phaseRate (s omega rate x y r t d : R) (positive : 0 < 1+s)
    (first : r = x+(d+s*x)) (second : t = y+(d+s*y))
    (ratio : rate*(1+s) = omega) (inc : r < t) :
    x < y ∧ rate*(t-r) = omega*(y-x) := by
  have h := doppler s d x y r t first second
  constructor
  · by_cases neg : y ≤ x
    · have bad := OrderedRing.mul_nonneg (le_of_lt positive) (show 0 ≤ x-y by grind)
      grind
    grind
  · rw [← h,← ratio]
    grind

#print axioms cubic
#print axioms moments
#print axioms linear
#print axioms allpass
#print axioms gain
#print axioms varianceBound
#print axioms interpolationError
#print axioms errorBudget
#print axioms gather
#print axioms arrivalSafe
#print axioms emptyWindow
#print axioms inverseSegment
#print axioms inverseError
#print axioms phaseRate
end PureSound.FractionalDelay
