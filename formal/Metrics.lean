import Std

namespace PureSound.Metrics
open Std Lean.Grind
variable {R : Type} [CommRing R]

def energy : List R → R
  | [] => 0
  | x :: xs => x*x + energy xs

theorem partition (early late : List R) :
    energy (early ++ late) = energy early + energy late := by
  induction early <;> simp [energy] <;> grind

-- The terminal sample holds the remaining tail energy, not a truncated bin.
def bins (q e : R) : Nat → List R
  | 0 => [e]
  | n+1 => (e-q*e) :: bins q (q*e) n

theorem geometric (q e : R) (n : Nat) : (bins q e n).sum = e := by
  induction n generalizing e with
  | zero => simp [bins] <;> grind
  | succ n ih => simp [bins, ih] <;> grind

theorem suffix (q e : R) (n k : Nat) (h : k ≤ n) :
    ((bins q e n).drop k).sum = e*q^k := by
  induction k generalizing n e with
  | zero => simp [geometric] <;> grind
  | succ k ih =>
    cases n with
    | zero => omega
    | succ n =>
      simp only [bins, List.drop_succ_cons]
      rw [ih _ _ (by omega)]
      grind

-- Centered time samples after interval selection. Subtracting the
-- mean removes the dB intercept from an affine decay.
def cross (xs : List R) (m b t y : R) : R :=
  (xs.map fun x => (x-t)*(m*x+b-y)).sum

theorem covariance (xs : List R) (m b t : R) :
    cross xs m b t (m*t+b) = m * energy (xs.map fun x => x-t) := by
  induction xs with
  | nil => simp [cross, energy] <;> grind
  | cons x xs ih =>
    unfold cross at *
    simp only [List.map_cons, List.sum_cons, energy]
    grind

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

private theorem square (x : R) : 0 ≤ x*x := by
  by_cases h : 0 ≤ x
  · exact OrderedRing.mul_nonneg h h
  have hn : 0 ≤ -x := by grind
  have := OrderedRing.mul_nonneg hn hn
  grind

theorem decay (xs : List R) (i j : Nat) (h : i ≤ j) :
    0 ≤ energy (xs.drop j) ∧ energy (xs.drop j) ≤ energy (xs.drop i) := by
  have nonneg (ys : List R) : 0 ≤ energy ys := by
    induction ys with
    | nil => simp [energy] <;> grind
    | cons x ys ih => have := square x; simp only [energy]; grind
  refine ⟨nonneg _, ?_⟩
  have eq := partition ((xs.drop i).take (j-i)) ((xs.drop i).drop (j-i))
  rw [List.take_append_drop, List.drop_drop, show i+(j-i) = j by omega] at eq
  have := nonneg ((xs.drop i).take (j-i))
  grind

theorem corrected [DecidableLE R] (prev raw noise count : R) (hp : 0 ≤ prev) :
    let x := raw-noise*count
    let clipped := if x ≤ 0 then 0 else x
    let next := if prev ≤ clipped then prev else clipped
    0 ≤ next ∧ next ≤ prev := by
  dsimp
  split <;> split <;> grind

theorem cancel (a b c : R) (pos : 0 < c) (eq : a*c = b*c) : a = b := by
  by_cases h : a = b
  · exact h
  by_cases h' : a < b
  · have := OrderedRing.mul_pos (show 0 < b-a by grind) pos
    grind
  have := OrderedRing.mul_pos (show 0 < a-b by grind) pos
  grind

theorem recovery (xs : List R) (m b t fit rt target : R)
    (spread : 0 < energy (xs.map fun x => x-t))
    (ols : fit * energy (xs.map fun x => x-t) = cross xs m b t (m*t+b))
    (fall : m < 0) (ideal : m*target = -60) (reported : fit*rt = -60) :
    fit = m ∧ rt = target := by
  rw [covariance] at ols
  have h := cancel _ _ _ spread ols
  exact ⟨h, cancel rt target (-m) (by grind) (by grind)⟩

theorem normalized [DecidableLE R] (a b total x y floor : R)
    (pos : 0 < total) (order : a ≤ b) (ha : x*total = a) (hb : y*total = b) :
    (if x ≤ floor then floor else x) ≤ (if y ≤ floor then floor else y) := by
  have h : x ≤ y := by
    by_cases h : x ≤ y
    · exact h
    have := OrderedRing.mul_pos (show 0 < x-y by grind) pos
    grind
  split <;> split <;> grind

-- A common energy scale cancels when the numerator floor is inactive.
theorem ratio (early late scale r s : R) (pos : 0 < late) (hs : 0 < scale)
    (base : r*late = early) (scaled : s*(scale*late) = scale*early) :
    r = s := by
  have := congrArg (fun x => scale*x) base
  exact cancel r s _ (OrderedRing.mul_pos hs pos) (by grind)

def eligible (points required : Nat) (duration minimum spread slope remaining : R)
    (v2 : Bool) : Prop :=
  2 ≤ points ∧ required ≤ points ∧ minimum ≤ duration ∧ 0 < spread ∧
  slope < 0 ∧ (v2 = true → 10 ≤ remaining * (-slope))

theorem reject (n k : Nat) (d minimum spread slope tail : R) (v2 : Bool)
    (bad : n < 2 ∨ n < k ∨ d < minimum ∨ spread ≤ 0 ∨ 0 ≤ slope ∨
      (v2 = true ∧ tail * (-slope) < 10)) :
    ¬ eligible n k d minimum spread slope tail v2 := by
  unfold eligible
  grind

end PureSound.Metrics

#print axioms PureSound.Metrics.partition
#print axioms PureSound.Metrics.geometric
#print axioms PureSound.Metrics.suffix
#print axioms PureSound.Metrics.covariance
#print axioms PureSound.Metrics.decay
#print axioms PureSound.Metrics.corrected
#print axioms PureSound.Metrics.cancel
#print axioms PureSound.Metrics.recovery
#print axioms PureSound.Metrics.normalized
#print axioms PureSound.Metrics.ratio
#print axioms PureSound.Metrics.reject
