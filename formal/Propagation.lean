import Std

/- Direct propagation in exact arithmetic. Times and delays use seconds.
   A two-sided bound avoids choosing an absolute-value implementation. -/
namespace PureSound.Propagation
open Std Lean.Grind

variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

def Lipschitz (f : R → R) (q : R) : Prop :=
  ∀ x y, x ≤ y → -(q * (y - x)) ≤ f y - f x ∧ f y - f x ≤ q * (y - x)

private theorem shrink (q x y : R) (slow : q < 1) (lt : x < y) :
    q * (y - x) < y - x := by
  have h : 0 < (1 - q) * (y - x) := by
    apply OrderedRing.mul_pos <;> grind
  grind

-- The arrival grid inverted by transport must be strictly increasing.
theorem arrival_order (d : R → R) (q : R) (slow : q < 1)
    (lip : Lipschitz d q) (x y : R) (lt : x < y) :
    x + d x < y + d y := by
  have h := lip x y (by grind)
  have s := shrink q x y slow lt
  grind

theorem causal (d : R → R) (nonneg : ∀ x, 0 ≤ d x) (r x : R)
    (solution : x = r - d x) : x ≤ r := by
  have h := nonneg x
  grind

theorem unique (f : R → R) (q : R) (slow : q < 1)
    (lip : Lipschitz f q) (x y : R) (hx : f x = x) (hy : f y = y) : x = y := by
  have order : ∀ a b, a < b → f b - f a < b - a := by
    intro a b lt
    have h := lip a b (by grind)
    have s := shrink q a b slow lt
    grind
  have xy := order x y
  have yx := order y x
  clear order
  by_cases h : x < y
  · have := xy h
    grind
  by_cases h' : y < x
  · have := yx h'
    grind
  grind

def iterate (f : R → R) (x : R) : Nat → R
  | 0 => x
  | n + 1 => f (iterate f x n)

theorem error_bound (f : R → R) (q : R) (hq : 0 ≤ q)
    (lip : Lipschitz f q) (x root B : R) (fixed : f root = root)
    (initial : -B ≤ x - root ∧ x - root ≤ B) (n : Nat) :
    -(q ^ n * B) ≤ iterate f x n - root ∧ iterate f x n - root ≤ q ^ n * B := by
  induction n with
  | zero => rw [iterate]; grind
  | succ n ih =>
    rw [iterate, Semiring.pow_succ]
    have up : 0 ≤ q * (q ^ n * B - (iterate f x n - root)) := by
      apply OrderedRing.mul_nonneg <;> grind
    have down : 0 ≤ q * (q ^ n * B + (iterate f x n - root)) := by
      apply OrderedRing.mul_nonneg <;> grind
    by_cases h : root ≤ iterate f x n
    · have step := lip root (iterate f x n) h
      grind
    · have step := lip (iterate f x n) root (by grind)
      grind

theorem emission_map (d : R → R) (q r : R) (lip : Lipschitz d q) :
    Lipschitz (fun e => r - d e) q := by
  intro x y h
  have step := lip x y h
  grind

theorem receiver_map (d : R → R) (q e : R) (lip : Lipschitz d q) :
    Lipschitz (fun delay => d (e + delay)) q := by
  intro x y h
  have step := lip (e + x) (e + y) (by grind)
  grind

-- State completeness explicitly: an ordered ring alone can have gaps.
def Complete (R : Type) [LE R] : Prop :=
  ∀ P : R → Prop, (∃ x, P x) → (∃ b, ∀ x, P x → x ≤ b) →
    ∃ s, (∀ x, P x → x ≤ s) ∧ (∀ b, (∀ x, P x → x ≤ b) → s ≤ b)

theorem existence (complete : Complete R)
    (small : ∀ a : R, 0 < a → ∃ h, 0 < h ∧ h + h < a)
    (f : R → R) (q : R) (slow : q < 1) (lip : Lipschitz f q)
    (lo hi : R) (lower : lo ≤ f lo) (upper : f hi ≤ hi) :
    ∃ x, f x = x := by
  have bound : ∀ x, x ≤ f x → x ≤ hi := by
    intro x hx
    by_cases h : hi < x
    · have a := shrink q hi x slow h
      have b := lip hi x (by grind)
      grind
    grind
  obtain ⟨s, top, least⟩ := complete (fun x => x ≤ f x) ⟨lo, lower⟩ ⟨hi, bound⟩
  refine ⟨s, ?_⟩
  by_cases up : s < f s
  · obtain ⟨h, pos, gap⟩ := small (f s - s) (by grind)
    have a := shrink q s (s+h) slow (by grind)
    have b := lip s (s+h) (by grind)
    have atTop := top (s+h) (by grind)
    grind
  by_cases down : f s < s
  · obtain ⟨h, pos, gap⟩ := small (s - f s) (by grind)
    have smaller : ∀ x, x ≤ f x → x ≤ s - h := by
      intro x hx
      have le := top x hx
      have b := lip x s le
      by_cases lt : x < s
      · have a := shrink q x s slow lt
        grind
      grind
    have bad := least (s-h) smaller
    grind
  grind

-- Both time maps are bounded by the maximum travel time B. For the
-- emission map, the initial guess is reception time r.
theorem emission (complete : Complete R)
    (small : ∀ a : R, 0 < a → ∃ h, 0 < h ∧ h + h < a)
    (d : R → R) (q r B : R) (hq : 0 ≤ q) (slow : q < 1)
    (lip : Lipschitz d q) (bounds : ∀ t, 0 ≤ d t ∧ d t ≤ B) :
    ∃ x, x + d x = r ∧ x ≤ r ∧ (∀ y, y + d y = r → y = x) ∧
      ∀ n, -(q ^ n * B) ≤ iterate (fun e => r - d e) r n - x ∧
        iterate (fun e => r - d e) r n - x ≤ q ^ n * B := by
  have contraction := emission_map d q r lip
  have low := bounds (r - B)
  have high := bounds r
  obtain ⟨x, hx⟩ := existence complete small _ q slow contraction (r-B) r
    (by grind) (by grind)
  change r - d x = x at hx
  have dx := bounds x
  refine ⟨x, by grind, by grind, ?_, ?_⟩
  · intro y hy
    exact unique _ q slow contraction y x (by grind) hx
  · exact error_bound _ q hq contraction r x B hx (by grind)

-- _RenderContext.reception starts from the distance to the initial mic.
-- The image is frozen at emission, so d varies with receiver time only.
theorem reception (complete : Complete R)
    (small : ∀ a : R, 0 < a → ∃ h, 0 < h ∧ h + h < a)
    (d : R → R) (q e B : R) (hq : 0 ≤ q) (slow : q < 1)
    (lip : Lipschitz d q) (bounds : ∀ t, 0 ≤ d t ∧ d t ≤ B) :
    ∃ x, d (e + x) = x ∧ e ≤ e + x ∧ (∀ y, d (e + y) = y → y = x) ∧
      ∀ n, -(q ^ n * B) ≤ iterate (fun u => d (e + u)) (d 0) n - x ∧
        iterate (fun u => d (e + u)) (d 0) n - x ≤ q ^ n * B := by
  have contraction := receiver_map d q e lip
  obtain ⟨x, hx⟩ := existence complete small _ q slow contraction 0 B
    (bounds (e + 0)).1 (bounds (e + B)).2
  change d (e + x) = x at hx
  have dx := bounds (e + x)
  have init := bounds 0
  refine ⟨x, hx, by grind, ?_, ?_⟩
  · intro y hy
    exact unique _ q slow contraction y x hy hx
  · exact error_bound _ q hq contraction (d 0) x B hx (by grind)

end PureSound.Propagation

#print axioms PureSound.Propagation.reception

#print axioms PureSound.Propagation.emission
#print axioms PureSound.Propagation.receiver_map
#print axioms PureSound.Propagation.arrival_order
#print axioms PureSound.Propagation.causal
