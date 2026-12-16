import Std

namespace PureSound.Hybrid
open Std Lean.Grind

variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

def within (x b : R) : Prop := -b ≤ x ∧ x ≤ b

def clip (arrival : Nat) (x : Nat → R) (n : Nat) : R :=
  if n < arrival then 0 else x n

-- At output n, use lags 0 through n of the zero-state cascade response.
def sample (h x : Nat → R) (n : Nat) (lags : List Nat) : R :=
  (lags.map fun j => h j * x (n-j)).sum

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem support (a n : Nat) (early : n < a) (low high h k : Nat → R)
    (backend : ∀ i < a, high i = 0) (gain fade scale : R) :
    scale * (fade * (gain * sample h (clip a low) n (List.range (n+1)) +
      sample k high n (List.range (n+1)))) = 0 := by
  have zero (f x : Nat → R) (silent : ∀ i < a, x i = 0) (js : List Nat) :
      sample f x n js = 0 := by
    induction js with
    | nil => simp [sample]
    | cons j js ih =>
      unfold sample at *
      simp [silent (n-j) (by omega), ih] <;> grind
  have hc : ∀ i < a, clip a low i = 0 := by intro i hi; simp [clip, hi]
  simp [zero h _ hc, zero k _ backend] <;> grind

theorem product {x y a b : R} (hx : within x a) (hy : within y b) :
    within (x*y) (a*b) := by
  unfold within at *
  have xa : 0 ≤ a+x := by grind
  have xb : 0 ≤ a-x := by grind
  have ya : 0 ≤ b+y := by grind
  have yb : 0 ≤ b-y := by grind
  have := OrderedRing.mul_nonneg xa ya
  have := OrderedRing.mul_nonneg xb yb
  have := OrderedRing.mul_nonneg xa yb
  have := OrderedRing.mul_nonneg xb ya
  grind

theorem finiteGain (h x mag : Nat → R) (b : R) (n : Nat) (js : List Nat)
    (kernel : ∀ j, within (h j) (mag j)) (input : ∀ i, within (x i) b) :
    within (sample h x n js) ((js.map mag).sum * b) := by
  induction js with
  | nil => simp [within, sample] <;> grind
  | cons j js ih =>
    have term := product (kernel j) (input (n-j))
    unfold within at *
    unfold sample at *
    simp only [List.map_cons, List.sum_cons]
    grind

theorem blend (x y w b : R) (hx : within x b) (hy : within y b)
    (lo : 0 ≤ w) (hi : w ≤ 1) : within (w*x + (1-w)*y) b := by
  have h := product (show within w w by unfold within; grind) hx
  have k := product (show within (1-w) (1-w) by unfold within; grind) hy
  unfold within at *
  grind

theorem combine (l h a b g cap w : R) (low : within l a) (high : within h b)
    (gain : within g cap) (fade : within w 1) :
    within (w*(g*l+h)) (cap*a+b) := by
  have scaled := product gain low
  have sum : within (g*l+h) (cap*a+b) := by
    unfold within at *
    grind
  have := product fade sum
  unfold within at *
  grind

theorem normalize (x peak target scale : R) (bound : within x peak)
    (pos : 0 < peak) (requested : 0 < target) (ratio : scale*peak = target) :
    within (scale*x) target ∧ scale*peak = target := by
  have hn : 0 ≤ scale := by
    by_cases h : 0 ≤ scale
    · exact h
    have := OrderedRing.mul_pos (show 0 < -scale by grind) pos
    grind
  have := product (show within scale scale by unfold within; grind) bound
  unfold within at *
  grind

theorem matchBound [DecidableLE R] (raw lo hi : R) (positive : 0 ≤ lo)
    (ordered : lo ≤ hi) :
    let gain := if raw ≤ lo then lo else if hi ≤ raw then hi else raw
    lo ≤ gain ∧ within gain hi := by
  dsimp [within]
  split <;> grind

theorem delivery [DecidableLT R] (enabled : Bool) (x peak threshold target scale : R)
    (bound : within x peak) (floor : 0 ≤ threshold)
    (ratio : enabled = true → threshold < peak → 0 < target → scale*peak = target) :
    let active := enabled && decide (threshold < peak) && decide (0 < target)
    within (if active then scale*x else x) (if active then target else peak) := by
  dsimp
  split
  · apply (normalize x peak target scale bound (by grind) (by grind) (ratio (by grind) (by grind) (by grind))).1
  · exact bound

theorem calibrated (n : Nat) (low high lp hp ml mh : Nat → R)
    (a b g cap w : R) (gain : within g cap) (fade : within w 1)
    (hl : ∀ i, within (low i) a) (hh : ∀ i, within (high i) b)
    (kl : ∀ j, within (lp j) (ml j)) (kh : ∀ j, within (hp j) (mh j)) :
    let js := List.range (n+1)
    within (w*(g*sample lp low n js + sample hp high n js))
      (cap*((js.map ml).sum*a) + (js.map mh).sum*b) := by
  exact combine _ _ _ _ _ _ _ (finiteGain _ _ _ _ _ _ kl hl)
    (finiteGain _ _ _ _ _ _ kh hh) gain fade

end PureSound.Hybrid

#print axioms PureSound.Hybrid.support
#print axioms PureSound.Hybrid.product
#print axioms PureSound.Hybrid.finiteGain
#print axioms PureSound.Hybrid.blend
#print axioms PureSound.Hybrid.combine
#print axioms PureSound.Hybrid.normalize
#print axioms PureSound.Hybrid.matchBound
#print axioms PureSound.Hybrid.delivery
#print axioms PureSound.Hybrid.calibrated
