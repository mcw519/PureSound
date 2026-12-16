import Std

namespace PureSound.Diffraction
open Std Lean.Grind

variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

def lengthVia {α : Type} (d : α → α → R) (b : α) (a : α) : List α → R
  | [] => d a b
  | x :: xs => d a x + lengthVia d b x xs

theorem detour {α : Type} (d : α → α → R)
    (tri : ∀ a x b, d a b ≤ d a x + d x b) (a b : α) (xs : List α) :
    d a b ≤ lengthVia d b a xs := by
  induction xs generalizing a with
  | nil => simp [lengthVia] <;> grind
  | cons x xs ih =>
    have := tri a x b
    have := ih x
    simp only [lengthVia]
    grind

theorem arrival (direct route c t u : R) (hc : 0 < c) (hd : direct ≤ route)
    (ht : c*t = direct) (hu : c*u = route) : t ≤ u := by
  by_cases h : t ≤ u
  · exact h
  have := OrderedRing.mul_pos hc (show 0 < t-u by grind)
  grind

-- Input list contains one amplitude transmission per distinct object.
def opacity : List R → R
  | [] => 1
  | t :: ts => (1-t) * opacity ts

theorem passive (ts : List R) (valid : ∀ t ∈ ts, 0 ≤ t ∧ t ≤ 1) :
    0 ≤ opacity ts ∧ opacity ts ≤ 1 := by
  induction ts with
  | nil => simp [opacity] <;> grind
  | cons t ts ih =>
    simp only [List.forall_mem_cons] at valid
    obtain ⟨lo, hi⟩ := ih valid.2
    have := OrderedRing.mul_nonneg valid.1.1 lo
    have := OrderedRing.mul_nonneg (show 0 ≤ 1-t by grind) lo
    simp only [opacity]
    grind

-- m bounds the normalized complex tail magnitude (twice edge pressure).
theorem routeGain (m o p d r g : R) (hm : 0 ≤ m) (bound : m ≤ 1)
    (ho : 0 ≤ o) (pass : o ≤ 1) (hp : 2*p = o*m)
    (hd : 0 < d) (hr : d ≤ r) (hg : r*g = p) :
    0 ≤ g ∧ 2*d*g ≤ 1 := by
  have := OrderedRing.mul_nonneg ho hm
  have := OrderedRing.mul_nonneg ho (show 0 ≤ 1-m by grind)
  have hn : 0 ≤ g := by
    by_cases h : 0 ≤ g
    · exact h
    have := OrderedRing.mul_pos (show 0 < r by grind) (show 0 < -g by grind)
    grind
  have := OrderedRing.mul_nonneg (show 0 ≤ r-d by grind) hn
  grind

-- u,v correspond to ordered excess lengths a,b at common f/c = k.
theorem parameter (a b k u v : R) (hu : 0 ≤ u) (hv : u ≤ v)
    (ha : u^2 = 4*a*k) (hb : v^2 = 4*b*k) :
    (v-u)^2 ≤ 4*(b-a)*k := by
  have := OrderedRing.mul_nonneg hu (show 0 ≤ v-u by grind)
  grind

-- d is the distance between complex Fresnel tails divided by sqrt(2).
theorem tailChange (p q d u v : R) (left : p ≤ q+d) (right : q ≤ p+d)
    (chord : 2*d^2 ≤ (v-u)^2) : 2*(p-q)^2 ≤ (v-u)^2 := by
  have := OrderedRing.mul_nonneg (show 0 ≤ d-(p-q) by grind)
    (show 0 ≤ d+(p-q) by grind)
  grind

theorem transition (p q o u v a b k : R)
    (param : (v-u)^2 ≤ 4*(b-a)*k)
    (tail : 2*(p-q)^2 ≤ (v-u)^2) (lo : 0 ≤ o) (hi : o ≤ 1) :
    (o*p-o*q)^2 ≤ 2*(b-a)*k := by
  have hs : 0 ≤ (p-q)*(p-q) := by
    by_cases h : q ≤ p
    · have hn : 0 ≤ p-q := by grind
      exact OrderedRing.mul_nonneg hn hn
    have hn : 0 ≤ q-p := by grind
    have := OrderedRing.mul_nonneg hn hn
    grind
  have := OrderedRing.mul_nonneg lo (show 0 ≤ 1-o by grind)
  have := OrderedRing.mul_nonneg (show 0 ≤ 1-o*o by grind) hs
  grind

-- Contractive projections of a normalized positive quadrature.
def project : List (R × R) → R
  | [] => 0
  | (w,x) :: xs => w*x + project xs

theorem projection (xs : List (R × R))
    (valid : ∀ z ∈ xs, 0 ≤ z.1 ∧ z.2 ≤ 1) :
    project xs ≤ (xs.map Prod.fst).sum := by
  induction xs with
  | nil => simp [project] <;> grind
  | cons z xs ih =>
    obtain ⟨w,x⟩ := z
    simp only [List.forall_mem_cons] at valid
    have := ih valid.2
    have := OrderedRing.mul_nonneg (show 0 ≤ w by grind) (show 0 ≤ 1-x by grind)
    simp only [project, List.map_cons, List.sum_cons]
    grind

theorem grazing (p o : R) (hp : 0 ≤ p) (ho : 0 ≤ o)
    (field : 8*p^2 = 2*o^2) : 2*p = o := by
  by_cases h : 2*p = o
  · exact h
  by_cases h' : 2*p < o
  · have := OrderedRing.mul_pos (show 0 < o-2*p by grind) (show 0 < o+2*p by grind)
    grind
  have := OrderedRing.mul_pos (show 0 < 2*p-o by grind) (show 0 < 2*p+o by grind)
  grind

end PureSound.Diffraction

#print axioms PureSound.Diffraction.detour
#print axioms PureSound.Diffraction.arrival
#print axioms PureSound.Diffraction.passive
#print axioms PureSound.Diffraction.routeGain
#print axioms PureSound.Diffraction.parameter
#print axioms PureSound.Diffraction.transition
#print axioms PureSound.Diffraction.projection
#print axioms PureSound.Diffraction.grazing
#print axioms PureSound.Diffraction.tailChange
