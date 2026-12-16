import Std

/- LR4 at one frequency in exact arithmetic. x is the bilinear-warped
   frequency ratio. One Butterworth denominator is D = 1-x² + i√2 x.
   Cascading twice yields numerators 1 and x⁴ over the common D². -/
namespace PureSound.Crossover
open Std Lean.Grind

variable {R : Type} [CommRing R]

def power (a b : R) := a*a + b*b

theorem denominator (x s : R) (root : s*s = 2) :
    power (1-x*x) (s*x) = 1 + (x*x)*(x*x) := by
  unfold power
  grind

-- u+iv = conjugate(D)/D is a pure phase. Multiplying it by D²
-- gives the sum of the two LR4 numerators.
theorem phase_factor (a b u v : R)
    (re : u*a-v*b = a) (im : v*a+u*b = -b) :
    u*(a*a-b*b)-v*(2*a*b) = power a b ∧
    v*(a*a-b*b)+u*(2*a*b) = 0 := by
  unfold power
  grind

theorem rotate (u v x y : R) (unit : power u v = 1) :
    power (u*x-v*y) (v*x+u*y) = power x y := by
  unfold power at *
  grind

-- The convex combination is applied to complex input phasors, including
-- any low-band gain chosen by the renderer.
def mix (l h x y : R) := l*x + h*y

theorem interference (l h a b c d : R) (weights : l+h = 1) :
    power (mix l h a c) (mix l h b d) =
      l*power a b + h*power c d - l*h*power (a-c) (b-d) := by
  unfold power mix
  grind

theorem midpoint (l h a b c d : R) (low : 2*l = 1) (high : 2*h = 1) :
    4 * power (mix l h a c) (mix l h b d) = power (a+c) (b+d) := by
  unfold power mix
  grind

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

private theorem square (x : R) : 0 ≤ x*x := by
  by_cases h : 0 ≤ x
  · exact OrderedRing.mul_nonneg h h
  have h' : 0 ≤ (-x)*(-x) := by apply OrderedRing.mul_nonneg <;> grind
  grind

private theorem cancel (a b k : R) (pos : 0 < k) (eq : a*k = b*k) : a = b := by
  have lt : ∀ x y : R, x < y → x*k < y*k := by
    intro x y h
    have p : 0 < (y-x)*k := by apply OrderedRing.mul_pos <;> grind
    grind
  have l := lt a b
  have r := lt b a
  clear lt
  by_cases h : a < b <;> by_cases h' : b < a <;> grind

theorem allpass (a b u v : R) (pos : 0 < power a b)
    (re : u*a-v*b = a) (im : v*a+u*b = -b) :
    power u v = 1 := by
  apply cancel _ _ _ pos
  unfold power
  grind

-- l = 1/(1+x⁴), h = x⁴/(1+x⁴).
theorem complementary (x l h : R)
    (low : l*(1+(x*x)*(x*x)) = 1)
    (high : h*(1+(x*x)*(x*x)) = (x*x)*(x*x)) :
    0 ≤ l ∧ 0 ≤ h ∧ l+h = 1 := by
  have sq := square (x*x)
  have pos : 0 < 1+(x*x)*(x*x) := by grind
  have nonneg : ∀ y : R, 0 ≤ y*(1+(x*x)*(x*x)) → 0 ≤ y := by
    intro y hy
    by_cases neg : y < 0
    · have bad : 0 < (-y)*(1+(x*x)*(x*x)) := by apply OrderedRing.mul_pos <;> grind
      grind
    grind
  exact ⟨nonneg l (by grind), nonneg h (by grind), cancel _ _ _ pos (by grind)⟩

theorem power_bound (l h a b c d : R) (hl : 0 ≤ l) (hh : 0 ≤ h)
    (weights : l+h = 1) :
    power (mix l h a c) (mix l h b d) ≤ l*power a b + h*power c d := by
  have p : 0 ≤ power (a-c) (b-d) := by
    have x := square (a-c)
    have y := square (b-d)
    unfold power
    grind
  have loss := OrderedRing.mul_nonneg (OrderedRing.mul_nonneg hl hh) p
  rw [interference l h a b c d weights]
  grind

-- For the normalized LR4 transfer, rotate the weighted input sum by
-- conjugate(D)/D. The entire reduction from the weighted input powers
-- is the squared phasor difference times the overlap of the two weights.
theorem lr4 (x s l h u v a b c d : R)
    (root : s*s = 2)
    (low : l*power (1-x*x) (s*x) = 1)
    (high : h*power (1-x*x) (s*x) = (x*x)*(x*x))
    (re : u*(1-x*x)-v*(s*x) = 1-x*x)
    (im : v*(1-x*x)+u*(s*x) = -(s*x)) :
    let r := mix l h a c
    let i := mix l h b d
    power (u*r-v*i) (v*r+u*i) = l*power a b + h*power c d - l*h*power (a-c) (b-d) ∧
    power (u*r-v*i) (v*r+u*i) ≤ l*power a b + h*power c d := by
  have norm := denominator x s root
  rw [norm] at low high
  have pos : 0 < power (1-x*x) (s*x) := by
    rw [norm]
    have sq := square (x*x)
    grind
  have unit := allpass _ _ _ _ pos re im
  obtain ⟨hl, hh, sum⟩ := complementary x l h low high
  intro r i
  rw [rotate _ _ _ _ unit]
  exact ⟨interference l h a b c d sum, power_bound l h a b c d hl hh sum⟩

end PureSound.Crossover

#print axioms PureSound.Crossover.denominator
#print axioms PureSound.Crossover.phase_factor
#print axioms PureSound.Crossover.allpass
#print axioms PureSound.Crossover.rotate
#print axioms PureSound.Crossover.complementary
#print axioms PureSound.Crossover.power_bound
#print axioms PureSound.Crossover.midpoint
#print axioms PureSound.Crossover.lr4
