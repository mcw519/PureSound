import Std

namespace PureSound.ResonantBoundary
open Std Lean.Grind

variable {R : Type} [CommRing R]

-- a = tan(π f dt), d = a/Q. The output is peak*y.
def residual (a d x z u y : R) :=
  (1+d+a*a)*y - (x-a*z+d*u)

-- Eliminate two oscillator states over three samples. Zero prehistory
-- is a valid zero step, so this also covers the first two outputs.
theorem biquad (a d peak x z u v w y b c : R)
    (first : residual a d x z u y = 0)
    (second : residual a d (2*y-x) (z+2*a*y) v b = 0)
    (third : residual a d (2*b-(2*y-x)) (z+2*a*y+2*a*b) w c = 0) :
    (1+d+a*a)*(peak*c) + 2*(a*a-1)*(peak*b) + (1-d+a*a)*(peak*y)
      = peak*d*(w-u) := by
  unfold residual at *
  grind

def storage (s x z : R) := s*(x*x+z*z)

theorem balance (a d peak s x z u y : R)
    (scale : 2*d*s = peak) (step : residual a d x z u y = 0) :
    storage s (2*y-x) (z+2*a*y) - storage s x z + 2*peak*y*y =
      2*u*(peak*y) := by
  unfold residual at step
  unfold storage
  grind

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

private theorem square (x : R) : 0 ≤ x*x := by
  by_cases h : 0 ≤ x
  · exact OrderedRing.mul_nonneg h h
  have hn : 0 ≤ (-x)*(-x) := by apply OrderedRing.mul_nonneg <;> grind
  grind

theorem passive (a d peak s x z u y : R)
    (hd : 0 < d) (hp : 0 ≤ peak) (scale : 2*d*s = peak)
    (step : residual a d x z u y = 0) :
    0 ≤ storage s x z ∧
    storage s (2*y-x) (z+2*a*y) - storage s x z ≤ 2*u*(peak*y) := by
  have hs : 0 ≤ s := by
    by_cases h : s < 0
    · have bad : 0 < d*(-s) := by apply OrderedRing.mul_pos <;> grind
      grind
    grind
  constructor
  · unfold storage
    apply OrderedRing.mul_nonneg hs
    have := square x
    have hz := square z
    grind
  have loss := OrderedRing.mul_nonneg hp (square y)
  have := balance a d peak s x z u y scale step
  grind

-- Each index can identify a face sample and a branch. The same
-- nonnegative Courant weight must multiply storage and work.
theorem combine {I : Type} (indices : List I) (weight before after work : I → R)
    (hw : ∀ i, 0 ≤ weight i) (hs : ∀ i, 0 ≤ before i)
    (hp : ∀ i, after i - before i ≤ work i) :
    0 ≤ (indices.map fun i => weight i * before i).sum ∧
    (indices.map fun i => weight i * after i).sum -
      (indices.map fun i => weight i * before i).sum ≤
      (indices.map fun i => weight i * work i).sum := by
  induction indices with
  | nil => simp <;> grind
  | cons i rest ih =>
    simp only [List.map_cons, List.sum_cons]
    have stored := OrderedRing.mul_nonneg (hw i) (hs i)
    have slack : 0 ≤ weight i * (work i - (after i - before i)) := by
      apply OrderedRing.mul_nonneg (hw i)
      have := hp i
      grind
    grind

#print axioms combine
#print axioms biquad
#print axioms balance
#print axioms passive
end PureSound.ResonantBoundary
