import Std

namespace PureSound.Occlusion
open Std Lean.Grind

variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

-- Ray and edge parameters from the two oriented area ratios.
omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem crossing (x y u v a b inv : R)
    (h : inv * (x*v-y*u) = 1) :
    let t := (a*v-b*u)*inv
    let s := (a*y-b*x)*inv
    t*x = a+s*u ∧ t*y = b+s*v := by
  have ha := congrArg (fun z => a*z) h
  have hb := congrArg (fun z => b*z) h
  grind

theorem reverse_interval (x y l r : R) (hl : 0 ≤ l) (hr : r ≤ 1) (h : l < r) :
    0 ≤ 1-r ∧ 1-r < 1-l ∧ 1-l ≤ 1 ∧ x+l*(y-x) = y+(1-l)*(x-y) := by
  grind

def through : List R → R
  | [] => 1
  | t :: ts => t * through ts

-- Absorption and reflection leave the forward beam at each layer.
def removed : List R → R
  | [] => 0
  | t :: ts => (1-t) + t * removed ts

theorem budget (ts : List R) (valid : ∀ t ∈ ts, 0 ≤ t ∧ t ≤ 1) :
    0 ≤ through ts ∧ through ts ≤ 1 ∧ removed ts + through ts = 1 := by
  induction ts with
  | nil => simp [through, removed] <;> grind
  | cons t ts ih =>
    simp only [List.forall_mem_cons] at valid
    obtain ⟨lo, hi, eq⟩ := ih valid.2
    have hp := OrderedRing.mul_nonneg valid.1.1 lo
    have hq : 0 ≤ t * (1 - through ts) := by
      apply OrderedRing.mul_nonneg <;> grind
    have he := congrArg (fun z => t*z) eq
    simp only [through, removed]
    grind

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem reorder {xs ys : List R} (h : xs.Perm ys) : through xs = through ys := by
  induction h <;> simp [through, *] <;> grind

theorem unique_hits {α : Type} (objects : List α) (hit : α → Bool)
    (h : objects.Nodup) : (objects.filter hit).Nodup :=
  h.sublist (List.filter_sublist)

-- Keep labels even when two parameters coincide.
theorem ordered_hits [DecidableLE R] (hits : List (R × String)) :
    let sorted := hits.mergeSort (fun a b => decide (a.1 ≤ b.1))
    sorted.Perm hits ∧ sorted.Pairwise (fun a b => a.1 ≤ b.1) := by
  refine ⟨List.mergeSort_perm _ _, ?_⟩
  have hs := List.sorted_mergeSort (le := fun a b : R × String => decide (a.1 ≤ b.1))
    (by simp; grind) (by simp; grind) hits
  simpa using hs

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem pressure (peak base relative energy : R)
    (hb : base*base = peak) (he : peak*relative^2 = energy) :
    (base*relative)^2 = energy := by
  grind

theorem blend (p q w : R) (lo : 0 ≤ w) (hi : w ≤ 1) :
    ((1-w)*p+w*q)^2 ≤ (1-w)*p^2+w*q^2 := by
  have hw : 0 ≤ w*(1-w) := by apply OrderedRing.mul_nonneg <;> grind
  have hs : 0 ≤ (p-q)^2 := by
    by_cases h : p ≤ q
    · have hn : 0 ≤ q-p := by grind
      have := OrderedRing.mul_nonneg hn hn
      grind
    · have hn : 0 ≤ p-q := by grind
      have := OrderedRing.mul_nonneg hn hn
      grind
  have := OrderedRing.mul_nonneg hw hs
  grind

-- Select each intersected object once, independently of its endpoint count.
theorem direct {α : Type} (objects : List α) (hit : α → Bool) (energy : α → R)
    (unique : objects.Nodup) (valid : ∀ o ∈ objects, 0 ≤ energy o ∧ energy o ≤ 1) :
    let selected := objects.filter hit
    let ts := selected.map energy
    selected.Nodup ∧ 0 ≤ through ts ∧ through ts ≤ 1 ∧ removed ts + through ts = 1 := by
  refine ⟨unique_hits objects hit unique, budget _ ?_⟩
  intro t ht
  obtain ⟨o, ho, rfl⟩ := List.mem_map.mp ht
  exact valid o (List.mem_filter.mp ho).1

-- Complex aperture a + i b, pressure transmission t.
omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem screen (a b t : R) :
    (1-(1-t)*a)^2 + (-(1-t)*b)^2 =
      1-2*(1-t)*a+(1-t)^2*(a^2+b^2) := by
  grind

end PureSound.Occlusion

#print axioms PureSound.Occlusion.crossing
#print axioms PureSound.Occlusion.reverse_interval
#print axioms PureSound.Occlusion.budget
#print axioms PureSound.Occlusion.reorder
#print axioms PureSound.Occlusion.unique_hits
#print axioms PureSound.Occlusion.ordered_hits
#print axioms PureSound.Occlusion.pressure
#print axioms PureSound.Occlusion.blend
#print axioms PureSound.Occlusion.direct
#print axioms PureSound.Occlusion.screen
