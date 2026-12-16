import Std

/- Pointwise passivity at a single frequency in exact arithmetic.
   Use real and imaginary components and cross-multiplied quotients. -/
namespace PureSound.Impedance
open Std Lean.Grind

variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

private theorem square (x : R) : 0 ≤ x*x := by
  by_cases h : 0 ≤ x
  · exact OrderedRing.mul_nonneg h h
  have h' : 0 ≤ (-x)*(-x) := by apply OrderedRing.mul_nonneg <;> grind
  grind

private theorem quotient_nonneg (x d : R) (hd : 0 < d) (hx : 0 ≤ x*d) :
    0 ≤ x := by
  by_cases h : x < 0
  · have bad : 0 < (-x)*d := by apply OrderedRing.mul_pos <;> grind
    grind
  grind

def power (x y : R) := x*x + y*y

-- c is cos(theta), a + ib is normalized admittance, u + iv is Gamma.
-- The real part of the denominator is strictly positive even when a = 0.
theorem denominator (c a b : R) (hc : 0 < c) (ha : 0 ≤ a) :
    0 < power (c+a) b := by
  have pos : 0 < c+a := by grind
  have h := OrderedRing.mul_pos pos pos
  have h' := square b
  unfold power
  grind

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem absorption_identity (c a b u v : R)
    (re : u*(c+a) - v*b = c-a) (im : v*(c+a) + u*b = -b) :
    (1 - power u v) * power (c+a) b = 4*c*a := by
  unfold power
  grind

theorem passive (c a b u v : R) (hc : 0 < c) (ha : 0 ≤ a)
    (re : u*(c+a) - v*b = c-a) (im : v*(c+a) + u*b = -b) :
    power u v ≤ 1 ∧ 0 ≤ 1 - power u v ∧ 1 - power u v ≤ 1 ∧
      (power u v = 1 ↔ a = 0) := by
  have hd := denominator c a b hc ha
  have eq := absorption_identity c a b u v re im
  have ca : 0 ≤ c*a := by apply OrderedRing.mul_nonneg <;> grind
  have loss := quotient_nonneg (1 - power u v) _ hd (by rw [eq]; grind)
  have p : 0 ≤ power u v := by
    have hu := square u
    have hv := square v
    unfold power
    grind
  refine ⟨by grind, loss, by grind, ?_, ?_⟩
  · intro h
    by_cases pos : 0 < a
    · have bad := OrderedRing.mul_pos hc pos
      rw [h] at eq
      grind
    grind
  · intro h
    subst a
    have bad : 0 ≤ (power u v - 1) * power (c+0) b := by grind
    have := quotient_nonneg _ _ hd bad
    grind

-- Normal incidence: Z = a + ib, c = rho * sound speed. Negating Gamma
-- exchanges the numerator sign and preserves reflected power.
theorem impedance (c a b u v : R) (hc : 0 < c) (ha : 0 ≤ a)
    (re : u*(a+c) - v*b = a-c) (im : v*(a+c) + u*b = b) :
    power u v ≤ 1 := by
  have h := (passive c a b (-u) (-v) hc ha (by grind) (by grind)).1
  unfold power at *
  grind

-- A first-order branch has response (low + i*x*high)/(1 + i*x).
-- This includes a negative relaxation residue when low < high.
theorem relaxation (low high x a b : R) (hl : 0 ≤ low) (hh : 0 ≤ high)
    (re : a - b*x = low) (im : b + a*x = x*high) : 0 ≤ a := by
  have sq := square x
  have h := OrderedRing.mul_nonneg hh sq
  have eq : a*(1+x*x) = low + high*(x*x) := by grind
  exact quotient_nonneg a (1+x*x) (by grind) (by rw [eq]; grind)

-- A resonant section at jω has numerator i*peak*v and denominator
-- u + i*v, with u = 1 - (ω/ω₀)^2 and v = ω/(Q*ω₀).
theorem resonant (peak u v a b : R) (hp : 0 ≤ peak) (hd : 0 < power u v)
    (re : a*u - b*v = 0) (im : b*u + a*v = peak*v) : 0 ≤ a := by
  have h := OrderedRing.mul_nonneg hp (square v)
  have eq : a * power u v = peak * (v*v) := by unfold power; grind
  exact quotient_nonneg a _ hd (by rw [eq]; exact h)

-- Multiplying boundary coefficients along a specular path.
theorem bounce (x y u v : R) (bound : power u v ≤ 1) :
    power (x*u - y*v) (x*v + y*u) ≤ power x y := by
  have p : 0 ≤ power x y := by
    have hx := square x
    have hy := square y
    unfold power
    grind
  have loss : 0 ≤ power x y * (1 - power u v) := by
    apply OrderedRing.mul_nonneg p
    grind
  have eq : power (x*u - y*v) (x*v + y*u) = power x y * power u v := by
    unfold power
    grind
  rw [eq]
  grind

-- Scaling the reference and both load components together leaves the
-- same solution of the reflection equations, as used in _reflection_ratio.
omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem rescale (c a b u v k : R)
    (re : u*(c+a) - v*b = c-a) (im : v*(c+a) + u*b = -b) :
    u*(k*c+k*a) - v*(k*b) = k*c-k*a ∧
    v*(k*c+k*a) + u*(k*b) = -(k*b) := by
  grind

end PureSound.Impedance

#print axioms PureSound.Impedance.passive
#print axioms PureSound.Impedance.impedance
#print axioms PureSound.Impedance.relaxation
#print axioms PureSound.Impedance.resonant
#print axioms PureSound.Impedance.bounce

#print axioms PureSound.Impedance.rescale
