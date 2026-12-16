import GridIndex

namespace PureSound.BoundaryAssembly
open Std Lean.Grind PureSound.GridIndex PureSound.FullGrid PureSound.FDTDBoundary
variable {R I J : Type} [CommRing R] {z y x : Nat}

inductive Axis where | X | Y | Z

structure Face (nz ny nx : Nat) where
  axis : Axis
  cell : Fin 3 → Cell nz ny nx

-- Offsets run from the wall inward. Opposite faces use outward fluxes.
def ends {n : Nat} (axis : Axis) (atCell : Fin (n+6) → Cell z y x) :
    List (Face z y x) :=
  [⟨axis, fun k => atCell ⟨k.val, by omega⟩⟩,
   ⟨axis, fun k => atCell ⟨n+5-k.val, by omega⟩⟩]

def faces6 (z y x : Nat) : List (Face (z+6) (y+6) (x+6)) :=
  (pairs (List.finRange (z+6)) (List.finRange (y+6))).flatMap
    (fun i => ends (n := x) .X fun j => (i.1,i.2,j)) ++
  (pairs (List.finRange (z+6)) (List.finRange (x+6))).flatMap
    (fun i => ends (n := y) .Y fun j => (i.1,j,i.2)) ++
  (pairs (List.finRange (y+6)) (List.finRange (x+6))).flatMap
    (fun i => ends (n := z) .Z fun j => (j,i.1,i.2))

private theorem countEnds {n : Nat} (l : List I) (d : Axis)
    (f : I → Fin (n+6) → Cell z y x) :
    (l.flatMap fun i => ends d (f i)).length = 2*l.length := by
  induction l with
  | nil => rfl
  | cons i l ih =>
    rw [List.flatMap_cons, List.length_append, ih, List.length_cons]
    simp [ends]
    omega

private theorem countPairs (l : List I) (r : List J) :
    (pairs l r).length = l.length*r.length := by
  induction l with
  | nil => simp [pairs]
  | cons i l ih =>
    simp only [pairs, List.flatMap_cons, List.length_append, List.length_map,
      List.length_cons, Nat.add_mul, Nat.one_mul] at *
    omega

theorem faceCount (z y x : Nat) :
    (faces6 z y x).length =
      2*((z+6)*(y+6)) + 2*((z+6)*(x+6)) + 2*((y+6)*(x+6)) := by
  simp only [faces6, List.length_append, countEnds, countPairs, List.length_finRange]

abbrev Port (z y x : Nat) (J : Type) := Face z y x × J

def weight (a b c : R) (j : Port z y x J) :=
  -24 * (match j.1.axis with | .X => a | .Y => b | .Z => c)

def sample (e : R) (p : Field z y x R) (j : Port z y x J) :=
  e*(15*p (j.1.cell 0) - 10*p (j.1.cell 1) + 3*p (j.1.cell 2))

theorem quadratic (e : R) (he : 8*e = 1) (p : Field z y x R) (j : Port z y x J) :
    8*sample e p j = 15*p (j.1.cell 0) - 10*p (j.1.cell 1) + 3*p (j.1.cell 2) := by
  unfold sample
  generalize 15*p (j.1.cell 0) - 10*p (j.1.cell 1) + 3*p (j.1.cell 2) = t
  rw [show 8*(e*t) = (8*e)*t by grind, he]; grind

def pairing (ports : List I) (g u t : I → R) := sum ports fun j => g j * (u j * t j)

def lift (ports : List (Port z y x J)) (g : Port z y x J → R) (e : R)
    (u : Port z y x J → R) : Field z y x R :=
  fun i => pairing ports g u (sample e (basis i))

private theorem factor (l : List I) (k : R) (f : I → R) :
    sum l (fun i => k*f i) = k*sum l f := by
  induction l <;> simp [sum] at * <;> grind

theorem transpose (ports : List (Port z y x J)) (g u : Port z y x J → R)
    (e : R) (p : Field z y x R) :
    pp p (lift ports g e u) = pairing ports g u (sample e p) := by
  unfold pp lift pairing
  simp only [← factor]
  rw [swap]
  apply congrArg (sum _)
  funext j
  have h (l : List (Cell z y x)) :
      sum l (fun i => p i * (g j * (u j * sample e (basis i) j))) =
        g j * (u j * sample e (fun k => sum l fun i => p i * basis i k) j) := by
    induction l <;> simp [sum,sample] at * <;> grind
  rw [h, expand]

theorem midpointWork (ports : List I) (g u m r t : I → R)
    (mid : ∀ j, 2*m j = r j + t j) :
    total ports g (fun j => 2*m j*u j) = pairing ports g u r + pairing ports g u t := by
  induction ports with
  | nil => simp [total,pairing,sum]; grind
  | cons j js ih =>
    simp [total,pairing,sum] at *
    rw [mid j]
    grind

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

-- Input, outward normalized flux, old storage, new storage.
inductive Branch : R → R → R → R → Prop where
  | static (u g : R) (hg : 0 ≤ g) : Branch u (g*u) 0 0
  | relaxation (u y x z a lo hi s : R)
      (hl : 0 ≤ lo) (hh : 0 ≤ hi) (hs : 0 ≤ s) (scale : 2*a*s = lo+hi)
      (mid : x+z = 2*y) (step : z-x = 2*a*(u-y)) :
      Branch u (lo*y+hi*(u-y)) (s*x*x) (s*z*z)
  | resonance (u y x z a d peak s : R)
      (hd : 0 < d) (hp : 0 ≤ peak) (scale : 2*d*s = peak)
      (step : PureSound.ResonantBoundary.residual a d x z u y = 0) :
      Branch u (peak*y) (PureSound.ResonantBoundary.storage s x z)
        (PureSound.ResonantBoundary.storage s (2*y-x) (z+2*a*y))

private theorem sq (x : R) : 0 ≤ x*x := by
  by_cases h : 0 ≤ x
  · exact OrderedRing.mul_nonneg h h
  have hn : 0 ≤ (-x)*(-x) := by apply OrderedRing.mul_nonneg <;> grind
  grind

theorem budget {m u r t : R} (h : Branch m u r t) : 0 ≤ r ∧ t-r ≤ 2*m*u := by
  cases h with
  | static g hg =>
    have := OrderedRing.mul_nonneg hg (sq m)
    grind
  | relaxation y x z a lo hi s hl hh hs scale mid step =>
    have := OrderedRing.mul_nonneg hs (sq x)
    exact ⟨by grind, relaxation m y x z a lo hi s hl hh scale mid step⟩
  | resonance y x z a d peak s hd hp scale step =>
    exact PureSound.ResonantBoundary.passive a d peak s x z m y hd hp scale step

abbrev P (z y x : Nat) (R : Type) := Field (z+6) (y+6) (x+6) R
abbrev U (z y x : Nat) (J R : Type) := Port (z+6) (y+6) (x+6) J → R

def ports6 (z y x : Nat) (branches : List J) := pairs (faces6 z y x) branches

theorem assembledStable (branches : List J) (p : Nat → P z y x R)
    (v : Nat → List R) (u m S : Nat → U z y x J R)
    (a b c f : R) (e : {r : R // 8*r = 1}) (n : Nat)
    (ha : a ≤ 0) (hb : b ≤ 0) (hc : c ≤ 0)
    (hf : 0 < f) (strict : f < 1) (cfl : f*f = 784*(a*a+b*b+c*c))
    (velocity : ∀ i, v (i+1) = add (v i) (K a b c (p i)))
    (pressure : ∀ i j, p (i+1) j = p i j -
      divergence (z+6) (y+6) (x+6) a b c (v (i+1)) j -
      lift (ports6 z y x branches) (weight a b c) e.val (u i) j)
    (mid : ∀ i j, 2*m i j = sample e.val (p i) j + sample e.val (p (i+1)) j)
    (step : ∀ i j, Branch (m i j) (u i j) (S i j) (S (i+1) j)) :
    let E := fun i => energy pp dot (K a b c) (p i) (v i) +
      total (ports6 z y x branches) (weight a b c) (S i)
    0 < 1-f ∧ (1-f)*(pp (p n) (p n) + dot (v n) (v n)) ≤ E n ∧ E n ≤ E 0 := by
  let ports := ports6 z y x branches
  let g : U z y x J R := weight a b c
  refine indexedStable (pairing ports g) (sample e.val) (lift ports g e.val)
    p v u ports g S (fun i j => 2*m i j*u i j) a b c f n hf strict cfl
    velocity pressure (fun i t => transpose ports g (u i) e.val t) ?_
    (fun i j => (budget (step i j)).1) (fun i j => (budget (step i j)).2)
    (fun i => midpointWork ports g (u i) (m i) _ _ (mid i))
  intro j
  unfold g weight
  split <;> grind

#print axioms faceCount
#print axioms quadratic
#print axioms transpose
#print axioms midpointWork
#print axioms budget
#print axioms assembledStable
end PureSound.BoundaryAssembly
