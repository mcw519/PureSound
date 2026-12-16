import FullGrid

namespace PureSound.GridIndex
open Std Lean.Grind PureSound.FullGrid
variable {R I J : Type} [CommRing R]

def sum (xs : List I) (f : I → R) := (xs.map f).sum

theorem split (xs : List I) (f g : I → R) :
    sum xs (fun i => f i + g i) = sum xs f + sum xs g := by
  induction xs with
  | nil => simp [sum]; grind
  | cons x xs ih => simp [sum] at *; grind

theorem swap (xs : List I) (ys : List J) (f : I → J → R) :
    sum xs (fun i => sum ys (f i)) = sum ys (fun j => sum xs (fun i => f i j)) := by
  induction xs with
  | nil =>
    simp [sum]
    induction ys <;> simp only [List.map_cons, List.sum_cons, List.map_nil, List.sum_nil] <;> grind
  | cons i xs ih =>
    have h := split ys (f i) (fun j => sum xs (fun k => f k j))
    simp [sum] at *
    grind

def pairs (xs : List I) (ys : List J) := xs.flatMap fun x => ys.map fun y => (x,y)

theorem productSum (xs : List I) (ys : List J) (f : I × J → R) :
    sum (pairs xs ys) f = sum xs (fun i => sum ys (fun j => f (i,j))) := by
  have app (l r : List (I × J)) : sum (l ++ r) f = sum l f + sum r f := by
    induction l <;> simp [sum] at * <;> grind
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [show pairs (x::xs) ys = _ ++ pairs xs ys from List.flatMap_cons, app, ih]
    simp [sum, Function.comp_def]

variable {nz ny nx : Nat}
abbrev Cell (z y x : Nat) := Fin z × Fin y × Fin x
abbrev Field (z y x : Nat) (α : Type) := Cell z y x → α

def cells (z y x : Nat) := pairs (List.finRange z) (pairs (List.finRange y) (List.finRange x))

def rows (outer : List I) (inner : List J) (p : I → J → R) :=
  outer.map fun i => inner.map (p i)

theorem rowSum (xs : List I) (ys : List J) (p : I → J → R) :
    axis id (rows xs ys p) = sum xs (fun i => sum ys (fun j => p i j * p i j)) := by
  have h (i : I) : norm (ys.map (p i)) = sum ys (fun j => p i j * p i j) := by
    induction ys <;> simp [sum, norm] at * <;> grind
  induction xs with
  | nil => rfl
  | cons i xs ih =>
    simp only [rows, List.map_cons, axis, id_eq, h] at *
    rw [ih]
    rfl

def pp (p q : Field nz ny nx R) := sum (cells nz ny nx) fun i => p i * q i

def X (p : Field nz ny nx R) := rows (pairs (List.finRange nz) (List.finRange ny))
  (List.finRange nx) fun i x => p (i.1,i.2,x)
def Y (p : Field nz ny nx R) := rows (pairs (List.finRange nz) (List.finRange nx))
  (List.finRange ny) fun i y => p (i.1,y,i.2)
def Z (p : Field nz ny nx R) := rows (pairs (List.finRange ny) (List.finRange nx))
  (List.finRange nz) fun i z => p (z,i.1,i.2)

theorem partition (p : Field nz ny nx R) :
    axis id (X p) = pp p p ∧ axis id (Y p) = pp p p ∧ axis id (Z p) = pp p p := by
  simp only [X,Y,Z,pp,cells,rowSum,productSum]
  refine ⟨trivial, ?_, ?_⟩
  · apply congrArg (sum _)
    funext z
    exact swap _ _ (fun x y => p (z,y,x) * p (z,y,x))
  · rw [← productSum _ _ (fun i => sum (List.finRange nz) fun z =>
      p (z,i.1,i.2) * p (z,i.1,i.2))]
    rw [swap _ _ (fun (i : Fin ny × Fin nx) z => p (z,i.1,i.2) * p (z,i.1,i.2))]
    simp only [productSum]

def dot : List R → List R → R
  | x::xs, y::ys => x*y + dot xs ys
  | _, _ => 0

def faces (a : R) (ls : List (List R)) :=
  ls.flatMap fun l => (gradient l).map (fun x => a*x)

theorem dotAppend (xs ys : List R) :
    dot (xs ++ ys) (xs ++ ys) = dot xs xs + dot ys ys := by
  induction xs <;> simp [dot] at * <;> grind

theorem faceNorm (a : R) (ls : List (List R)) :
    dot (faces a ls) (faces a ls) = a*a*axis gradient ls := by
  have scale (xs : List R) :
      dot (xs.map (a*·)) (xs.map (a*·)) = a*a*norm xs := by
    induction xs <;> simp [dot,norm] at * <;> grind
  induction ls with
  | nil => simp [faces,dot,axis]; grind
  | cons l ls ih =>
    simp only [faces,List.flatMap_cons,dotAppend,scale,axis] at *
    grind

def K (a b c : R) (p : Field nz ny nx R) :=
  faces a (X p) ++ faces b (Y p) ++ faces c (Z p)

theorem layout (a b c : R) (p : Field nz ny nx R) :
    ∃ x y z : List (List R),
      axis id x = pp p p ∧ axis id y = pp p p ∧ axis id z = pp p p ∧
      dot (K a b c p) (K a b c p) =
        a*a*axis gradient x + b*b*axis gradient y + c*c*axis gradient z := by
  obtain ⟨hx,hy,hz⟩ := partition p
  exact ⟨X p,Y p,Z p,hx,hy,hz,by simp only [K,dotAppend,faceNorm]⟩

-- Three equally shaped lists, with the third equal to s times the first plus the second.
inductive Mix (s : R) : List R → List R → List R → Prop
  | nil : Mix s [] [] []
  | cons {x y z : R} {xs ys zs} : z = s*x+y → Mix s xs ys zs →
      Mix s (x::xs) (y::ys) (z::zs)

variable {s : R} {xs ys zs : List R}

theorem Mix.diff (h : Mix s xs ys zs) (x y z : R) (eq : z = s*x+y) :
    Mix s (differences x xs) (differences y ys) (differences z zs) := by
  induction h generalizing x y z with
  | nil => exact .nil
  | cons e _ ih => exact .cons (by grind) (ih _ _ _ e)

theorem Mix.filter (h : Mix s xs ys zs) (x y z : R) (eq : z = s*x+y) :
    Mix s (stencil x xs) (stencil y ys) (stencil z zs) := by
  induction h generalizing x y z with
  | nil => exact .nil
  | cons e tail ih =>
    apply Mix.cons
    · cases tail <;> simp only [first] <;> grind
    exact ih _ _ _ e

theorem Mix.grad (h : Mix s xs ys zs) :
    Mix s (gradient xs) (gradient ys) (gradient zs) := by
  cases h with
  | nil => exact .nil
  | cons e tail => exact (tail.diff _ _ _ e).filter 0 0 0 (by grind)

theorem Mix.append (h : Mix s xs ys zs) {u v w} (t : Mix s u v w) :
    Mix s (xs++u) (ys++v) (zs++w) := by
  induction h with
  | nil => exact t
  | cons e _ ih => exact .cons e ih

theorem Mix.scale (h : Mix s xs ys zs) (a : R) :
    Mix s (xs.map (a*·)) (ys.map (a*·)) (zs.map (a*·)) := by
  induction h with
  | nil => exact .nil
  | cons _ _ ih => exact .cons (by grind) ih

theorem mixRows (s a : R) (i : List I) (j : List J) (p q : I → J → R) :
    Mix s (faces a (rows i j p)) (faces a (rows i j q))
      (faces a (rows i j fun x y => s*p x y + q x y)) := by
  induction i with
  | nil => exact .nil
  | cons x i ih =>
    have h : Mix s (j.map (p x)) (j.map (q x)) (j.map fun y => s*p x y + q x y) := by
      clear ih
      induction j with
      | nil => exact .nil
      | cons _ _ ht => exact .cons rfl ht
    simp only [faces,rows,List.map_cons,List.flatMap_cons] at *
    exact (h.grad.scale a).append ih

theorem Mix.pair (h : Mix s xs ys zs) (v : List R) :
    dot v zs = s*dot v xs + dot v ys := by
  induction h generalizing v with
  | nil => cases v <;> simp [dot] <;> grind
  | cons _ _ ih => cases v <;> simp [dot] <;> grind

theorem linear (a b c s : R) (v : List R) (p q : Field nz ny nx R) :
    dot v (K a b c (fun i => s*p i + q i)) =
      s*dot v (K a b c p) + dot v (K a b c q) := by
  unfold K X Y Z
  apply Mix.pair
  apply Mix.append
  · apply Mix.append <;> apply mixRows
  apply mixRows

theorem pick {n : Nat} (i : Fin n) (f : Fin n → R) :
    sum (List.finRange n) (fun j => if j = i then f j else 0) = f i := by
  have hn {k : Nat} (j : Fin k) : j.succ ≠ 0 := Fin.succ_ne_zero j
  have hz {k : Nat} (j : Fin k) : (0 : Fin (k+1)) ≠ j.succ := Ne.symm (hn j)
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    rw [List.finRange_succ]
    cases i using Fin.cases with
    | zero =>
      simp [sum,Function.comp_def, hn]
      have h (l : List (Fin n)) : (l.map fun _ => (0:R)).sum = 0 := by
        induction l <;> simp <;> grind
      grind
    | succ i =>
      have := ih i (fun j => f j.succ)
      simp [sum,Function.comp_def, hz, Fin.succ_inj] at *
      grind

def basis (i j : Cell nz ny nx) : R := if i = j then 1 else 0

theorem expand (p : Field nz ny nx R) :
    (fun j => sum (cells nz ny nx) fun i => p i * basis i j) = p := by
  funext j
  obtain ⟨z,y,x⟩ := j
  have h (i : Cell nz ny nx) : p i * basis i (z,y,x) =
      (if i.2.2 = x then (if i.2.1 = y then (if i.1 = z then p i else 0) else 0) else 0) := by
    obtain ⟨u,v,w⟩ := i
    simp [basis]
    split <;> grind
  simp only [h,cells,productSum]
  simp only [pick]

-- Column i is the signed gradient of a unit pressure at cell i.
def divergence (nz ny nx : Nat) (a b c : R) (v : List R) : Field nz ny nx R :=
  fun i => dot v (K a b c (basis i))

theorem adjoint (a b c : R) (v : List R) (p : Field nz ny nx R) :
    pp p (divergence nz ny nx a b c v) = dot v (K a b c p) := by
  let F := fun q : Field nz ny nx R => dot v (K a b c q)
  have zero : F (fun _ => 0) = 0 := by
    have h := linear a b c 1 v (fun _ : Cell nz ny nx => 0) (fun _ => 0)
    rw [show (fun _ : Cell nz ny nx => (1:R)*0+0) = (fun _ => 0) by funext; grind] at h
    unfold F
    grind
  have aux (l : List (Cell nz ny nx)) :
      sum l (fun i => p i * F (basis i)) =
        F (fun j => sum l fun i => p i * basis i j) := by
    induction l with
    | nil => exact zero.symm
    | cons i l ih =>
      simp only [sum,List.map_cons,List.sum_cons] at *
      rw [ih]
      exact (linear a b c (p i) v (basis i) _).symm
  have h := aux (cells nz ny nx)
  rw [expand] at h
  exact h

theorem symmetric (x y : List R) : dot x y = dot y x := by
  induction x generalizing y with
  | nil => cases y <;> rfl
  | cons _ _ ih => cases y <;> simp [dot] <;> grind

theorem fieldSymm (p q : Field nz ny nx R) : pp p q = pp q p := by
  unfold pp
  apply congrArg (sum _)
  funext
  grind

def add : List R → List R → List R
  | [], ys => ys
  | xs, [] => xs
  | x::xs, y::ys => (x+y)::add xs ys

theorem dotAdd (x y z : List R) : dot (add x y) z = dot x z + dot y z := by
  induction x generalizing y z with
  | nil => cases z <;> simp [dot,add] <;> grind
  | cons _ _ ih => cases y <;> cases z <;> simp [dot,add] <;> grind

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem square (x y : List R) (f : R) :
    0 ≤ dot x x + 4*f*dot y x + 4*f*f*dot y y := by
  have sq (r : R) : 0 ≤ r*r := by
    by_cases h : 0 ≤ r
    · exact OrderedRing.mul_nonneg h h
    have hn : 0 ≤ (-r)*(-r) := by apply OrderedRing.mul_nonneg <;> grind
    grind
  induction x generalizing y with
  | nil =>
    induction y with
    | nil => simp [dot]; grind
    | cons u us ih =>
      have := sq (2*f*u)
      simp [dot] at *
      grind
  | cons t ts ih =>
    cases y with
    | nil =>
      have := sq t
      have h := ih []
      simp [dot] at *
      grind
    | cons u us =>
      have := sq (t+2*f*u)
      have h := ih us
      simp [dot] at *
      grind

open PureSound.FDTDBoundary

-- The wall lift remains abstract until A2. Scales include the sign of K.
theorem indexedStable {W : Type} (wall : W → W → R) (B : Field nz ny nx R → W)
    (lift : W → Field nz ny nx R) (p : Nat → Field nz ny nx R)
    (v : Nat → List R) (w : Nat → W)
    (ports : List I) (weight : I → R) (storage work : Nat → I → R)
    (a b c f : R) (n : Nat)
    (hf : 0 < f) (strict : f < 1) (cfl : f*f = 784*(a*a+b*b+c*c))
    (velocity : ∀ i, v (i+1) = add (v i) (K a b c (p i)))
    (pressure : ∀ i j, p (i+1) j = p i j -
      divergence nz ny nx a b c (v (i+1)) j - lift (w i) j)
    (boundary : ∀ i t, pp t (lift (w i)) = wall (w i) (B t))
    (weights : ∀ j, 0 ≤ weight j)
    (stored : ∀ i j, 0 ≤ storage i j)
    (localWork : ∀ i j, storage (i+1) j - storage i j ≤ work i j)
    (coupling : ∀ i, total ports weight (work i) =
      wall (w i) (B (p i)) + wall (w i) (B (p (i+1)))) :
    0 < 1-f ∧ (1-f)*(pp (p n) (p n) + dot (v n) (v n)) ≤
      energy pp dot (K a b c) (p n) (v n) + total ports weight (storage n) ∧
      energy pp dot (K a b c) (p n) (v n) + total ports weight (storage n) ≤
      energy pp dot (K a b c) (p 0) (v 0) + total ports weight (storage 0) := by
  refine stable pp dot wall (K a b c) B p v w ports weight storage work a b c f n
    hf strict cfl (layout a b c) (fun _ _ => square _ _ _) fieldSymm symmetric
    ?_ ?_ weights stored localWork coupling
  · intro i t
    rw [velocity, dotAdd, symmetric (K a b c (p i))]
  · intro i t
    rw [← adjoint, ← boundary, fieldSymm t, fieldSymm t (lift _)]
    unfold pp
    generalize cells nz ny nx = l
    induction l with
    | nil => simp [sum]; grind
    | cons j l ih =>
      simp only [sum,List.map_cons,List.sum_cons] at *
      rw [pressure i j]
      grind

#print axioms partition
#print axioms expand
#print axioms adjoint
#print axioms indexedStable
end PureSound.GridIndex
