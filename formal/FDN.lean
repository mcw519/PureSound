import Std

/- One frequency band of render_multiband_fdn, after excitation stops.
   Each pair contains a pressure sample read from a delay and its loop gain. -/
namespace PureSound.FDN
open Std Lean.Grind

variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

def energy : List R → R
  | [] => 0
  | x :: xs => x * x + energy xs

def attenuate (xs : List (R × R)) := xs.map fun (x, g) => g * x

private theorem mul_le {a b c : R} (hc : 0 ≤ c) (hab : a ≤ b) :
    c * a ≤ c * b := by
  have h : 0 ≤ c * (b - a) := by apply OrderedRing.mul_nonneg <;> grind
  grind

-- q bounds squared pressure gains, not pressure gains.
theorem attenuation (xs : List (R × R)) (q : R)
    (gain : ∀ p ∈ xs, p.2 * p.2 ≤ q) :
    energy (attenuate xs) ≤ q * energy (xs.map Prod.fst) := by
  induction xs with
  | nil => simp [attenuate, energy]; grind
  | cons p xs ih =>
    have tail := ih (fun y hy => gain y (by simp [hy]))
    have sq : 0 ≤ p.1 * p.1 := by
      by_cases hp : 0 ≤ p.1
      · exact OrderedRing.mul_nonneg hp hp
      · have h : 0 ≤ (-p.1) * (-p.1) := by apply OrderedRing.mul_nonneg <;> grind
        grind
    have head := mul_le sq (gain p (by simp))
    simp only [attenuate, List.map_cons, energy] at tail ⊢
    grind

-- One normalized Sylvester butterfly. c is the reciprocal square root of two.
omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem butterfly (x y c : R) (scale : 2 * c * c = 1) :
    (c * (x + y)) * (c * (x + y)) + (c * (x - y)) * (c * (x - y)) =
      x * x + y * y := by
  grind

-- m bounds the energy expansion of the mixer (one for an isometry).
theorem feedback (mix : List R → List R) (xs : List (R × R)) (q : R)
    (gain : ∀ p ∈ xs, p.2 * p.2 ≤ q)
    (m : R) (hm : 0 ≤ m)
    (mixBound : energy (mix (attenuate xs)) ≤ m * energy (attenuate xs)) :
    energy (mix (attenuate xs)) ≤ (m * q) * energy (xs.map Prod.fst) := by
  have h := mul_le hm (attenuation xs q gain)
  grind

-- The factored margin is the guard used by _validate_design.
theorem margin (err peak : R)
    (guard : err * peak ^ 2 < (1 - peak) * (1 + peak)) :
    (1 + err) * peak ^ 2 < 1 := by
  grind

-- E includes every buffer slot. C counts cumulative energy read since
-- the start of the window. A sample step replaces only the slots read.
theorem window (E C read write : Nat → R) (q : R) (n : Nat)
    (hq : q ≤ 1) (start : C 0 = 0)
    (count : ∀ i, C (i+1) = C i + read i)
    (balance : ∀ i, E (i+1) = E i - read i + write i)
    (step : ∀ i, write i ≤ q * read i)
    (coverage : E 0 ≤ C n) :
    E n ≤ q * E 0 := by
  have budget : ∀ k, E k + (1 - q) * C k ≤ E 0 := by
    intro k
    induction k with
    | zero => rw [start]; grind
    | succ k ih =>
      rw [balance, count]
      have h := step k
      grind
  have h := budget n
  have used := mul_le (c := 1 - q) (by grind) coverage
  grind

-- Sample the stored energy once per full traversal of the longest line.
theorem geometric (E : Nat → R) (q : R) (hq : 0 ≤ q)
    (step : ∀ i, E (i+1) ≤ q * E i) (n : Nat) :
    E n ≤ q ^ n * E 0 := by
  induction n with
  | zero => grind
  | succ n ih =>
    have h := mul_le hq ih
    have next := step n
    rw [Semiring.pow_succ]
    grind

-- D is the maximum delay. The FIFO obligation says that within D
-- reads every slot present at the start has been read at least once.
theorem decay (E C : Nat → R) (xs : Nat → List (R × R))
    (mix : List R → List R) (D : Nat) (m q : R)
    (hm : 0 ≤ m) (hq : 0 ≤ q) (strict : m * q < 1)
    (gain : ∀ i, ∀ p ∈ xs i, p.2 * p.2 ≤ q)
    (mixBound : ∀ v, energy (mix v) ≤ m * energy v)
    (count : ∀ i, C (i+1) = C i + energy ((xs i).map Prod.fst))
    (balance : ∀ i, E (i+1) = E i - energy ((xs i).map Prod.fst) +
      energy (mix (attenuate (xs i))))
    (coverage : ∀ i, E i ≤ C (i + D) - C i) (k : Nat) :
    E (k * D) ≤ (m * q) ^ k * E 0 := by
  have step : ∀ j : Nat, E ((j+1)*D) ≤ (m*q) * E (j*D) := by
    intro j
    rw [Nat.succ_mul]
    let b := j * D
    apply window (fun i => E (b+i)) (fun i => C (b+i) - C b)
      (fun i => energy ((xs (b+i)).map Prod.fst))
      (fun i => energy (mix (attenuate (xs (b+i))))) (m*q) D
    · grind
    · grind
    · intro i
      rw [← Nat.add_assoc, count]
      grind
    · intro i
      rw [← Nat.add_assoc, balance]
    · intro i
      exact feedback mix (xs (b+i)) q (gain (b+i)) m hm (mixBound _)
    · exact coverage b
  simpa using geometric (fun j => E (j*D)) (m*q) (OrderedRing.mul_nonneg hm hq) step k

end PureSound.FDN

#print axioms PureSound.FDN.butterfly
#print axioms PureSound.FDN.feedback
#print axioms PureSound.FDN.window
#print axioms PureSound.FDN.geometric
#print axioms PureSound.FDN.decay
#print axioms PureSound.FDN.margin
