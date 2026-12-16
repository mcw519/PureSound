import ResonantBoundary
import FDTDBoundary

namespace PureSound.FullGrid
open Std Lean.Grind PureSound.FDTDBoundary
variable {R : Type} [CommRing R]

def norm : List R → R
  | [] => 0
  | x :: xs => x*x + norm xs

def first : List R → R
  | [] => 0
  | x :: _ => x

def differences (x : R) : List R → List R
  | [] => []
  | y :: ys => (y-x) :: differences y ys

def stencil (left : R) : List R → List R
  | [] => []
  | d :: ds => (26*d-left-first ds) :: stencil d ds

def gradient : List R → List R
  | [] => []
  | x :: xs => stencil 0 (differences x xs)

def axis (op : List R → List R) : List (List R) → R
  | [] => 0
  | x :: xs => norm (op x) + axis op xs

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

private theorem sq (x : R) : 0 ≤ x*x := by
  by_cases h : 0 ≤ x
  · exact OrderedRing.mul_nonneg h h
  have hn : 0 ≤ (-x)*(-x) := by apply OrderedRing.mul_nonneg <;> grind
  grind

theorem adjacent (x : R) (xs : List R) :
    norm (differences x xs) ≤ 2*x*x + 4*norm xs := by
  induction xs generalizing x with
  | nil => simp only [differences, norm]; have := sq x; grind
  | cons y ys ih =>
    simp only [differences, norm]
    have := sq (x+y)
    have h := ih y
    grind

-- Endpoint terms telescope, including a line with a single difference.
theorem filtered (l : R) (ds : List R) :
    norm (stencil l ds) + 28*first ds*first ds ≤ 784*norm ds + 28*l*l := by
  induction ds generalizing l with
  | nil => simp only [stencil, norm, first]; have := sq l; grind
  | cons d ds ih =>
    simp only [stencil, norm, first.eq_2]
    have h := ih d
    have := stencil_bound l d (first ds)
    grind

theorem line (xs : List R) : norm (gradient xs) ≤ 3136*norm xs := by
  cases xs with
  | nil => simp only [gradient, norm]; grind
  | cons x xs =>
    simp only [gradient, norm]
    have h := filtered 0 (differences x xs)
    have := adjacent x xs
    have hx := sq x
    have hd := sq (first (differences x xs))
    grind

theorem lines (xs : List (List R)) : axis gradient xs ≤ 3136*axis id xs := by
  induction xs with
  | nil => simp only [axis]; grind
  | cons x xs ih =>
    simp only [axis, id_eq]
    have := line x
    grind

private theorem scaled (xs : List (List R)) (t p : R) (cover : axis id xs = p) :
    t*t*axis gradient xs ≤ 3136*t*t*p := by
  have slack : 0 ≤ t*t*(3136*axis id xs - axis gradient xs) := by
    apply OrderedRing.mul_nonneg (sq t)
    have := lines xs
    grind
  grind

-- t_j = c dt / (24 spacing_j). Each axis partitions the same pressure grid.
theorem xyz (x y z : List (List R)) (a b c f p : R)
    (hx : axis id x = p) (hy : axis id y = p) (hz : axis id z = p)
    (cfl : f*f = 784*(a*a+b*b+c*c)) :
    a*a*axis gradient x + b*b*axis gradient y + c*c*axis gradient z ≤ 4*f*f*p := by
  have h1 := scaled x a p hx
  have h2 := scaled y b p hy
  have h3 := scaled z c p hz
  have he : 4*f*f*p = 3136*a*a*p + 3136*b*b*p + 3136*c*c*p := by
    rw [show 4*f*f = 4*(f*f) by grind, cfl]
    grind
  rw [he]
  grind

variable {P V W I : Type}

def total (ports : List I) (weight : I → R) (value : I → R) :=
  (ports.map fun j => weight j * value j).sum

-- Weak staggered equations, with wall work measured at both pressure levels.
theorem stable (pp : P → P → R) (vv : V → V → R) (wall : W → W → R)
    (K : P → V) (B : P → W) (p : Nat → P) (v : Nat → V) (w : Nat → W)
    (ports : List I) (weight : I → R) (storage work : Nat → I → R) (a b c f : R) (n : Nat)
    (hf : 0 < f) (strict : f < 1) (cfl : f*f = 784*(a*a+b*b+c*c))
    (layout : ∀ t, ∃ x y z : List (List R),
      axis id x = pp t t ∧ axis id y = pp t t ∧ axis id z = pp t t ∧
      vv (K t) (K t) = a*a*axis gradient x + b*b*axis gradient y + c*c*axis gradient z)
    (square : ∀ t u, 0 ≤ vv (K t) (K t) + 4*f*vv u (K t) + 4*f*f*vv u u)
    (ps : ∀ r t, pp r t = pp t r) (vs : ∀ r t, vv r t = vv t r)
    (velocity : ∀ i t, vv (v (i+1)) t = vv (v i) t + vv t (K (p i)))
    (pressure : ∀ i t, pp (p (i+1)) t = pp (p i) t -
      vv (v (i+1)) (K t) - wall (w i) (B t))
    (weights : ∀ j, 0 ≤ weight j)
    (stored : ∀ i j, 0 ≤ storage i j)
    (localWork : ∀ i j, storage (i+1) j - storage i j ≤ work i j)
    (coupling : ∀ i, total ports weight (work i) =
      wall (w i) (B (p i)) + wall (w i) (B (p (i+1)))) :
    0 < 1-f ∧ (1-f)*(pp (p n) (p n) + vv (v n) (v n)) ≤
      energy pp vv K (p n) (v n) + total ports weight (storage n) ∧
      energy pp vv K (p n) (v n) + total ports weight (storage n) ≤ energy pp vv K (p 0) (v 0) + total ports weight (storage 0) := by
  have budget (i : Nat) : 0 ≤ total ports weight (storage i) ∧
      total ports weight (storage (i+1)) - total ports weight (storage i) ≤
        total ports weight (work i) :=
    PureSound.ResonantBoundary.combine ports weight _ _ _ weights (stored i) (localWork i)
  obtain ⟨x,y,z,hx,hy,hz,hk⟩ := layout (p n)
  have op := xyz x y z a b c f _ hx hy hz cfl
  rw [← hk] at op
  have lower := coercivity _ _ _ _ f hf op (square (p n) (v n))
  refine ⟨by grind, ?_, ?_⟩
  · unfold energy
    have := (budget n).1
    grind
  clear lower op hx hy hz hk
  induction n with
  | zero => exact le_refl _
  | succ i ih =>
    have h := balance pp vv wall K B (p i) (p (i+1)) (v i) (v (i+1))
      (w i) (ps _ _) (vs _ _) (velocity i) (pressure i)
    have hp := (budget i).2
    rw [coupling i] at hp
    grind

-- For the difference of two implicit solutions, testing with that
-- difference gives ‖δp‖² + sum_j gain_j (B δp)_j² = 0.
theorem implicit_unique (ports : List I) (gain trace : I → R)
    (hg : ∀ j, 0 ≤ gain j) (delta : P) (norm2 : P → R) (zero : P)
    (positive : 0 ≤ norm2 delta) (definite : norm2 delta = 0 → delta = zero)
    (homogeneous : norm2 delta + total ports gain (fun j => trace j * trace j) = 0) :
    delta = zero := by
  have nonneg : 0 ≤ total ports gain (fun j => trace j * trace j) := by
    clear homogeneous
    unfold total
    induction ports with
    | nil => simp only [List.map_nil, List.sum_nil]; grind
    | cons j js ih =>
      simp only [List.map_cons, List.sum_cons]
      have := OrderedRing.mul_nonneg (hg j) (sq (trace j))
      grind
  apply definite
  grind

#print axioms implicit_unique
#print axioms lines
#print axioms xyz
#print axioms stable
end PureSound.FullGrid
