import GridIndex

namespace PureSound.Reciprocity
open Std Lean.Grind PureSound.GridIndex
variable {R V I : Type} [CommRing R]

-- Rows can be cell coordinates, staggered differences or face traces.
-- Each row has its own scalar causal memory, shared by both experiments.
def kernel (rows : List I) (trace : I → V → R) (weight : Nat → I → R)
    (lag : Nat) (p q : V) :=
  sum rows fun i => weight lag i * trace i p * trace i q

theorem symmetric (rows : List I) (trace : I → V → R) (weight : Nat → I → R)
    (lag : Nat) (p q : V) :
    kernel rows trace weight lag p q = kernel rows trace weight lag q p := by
  unfold kernel
  apply congrArg (sum _)
  funext
  grind

-- Zero-state pressure equation tested against v at time n-j.
-- Indices after n-j are masked, so both experiments use the same square.
def entry (K : Nat → V → V → R) (n i j : Nat) (p v : V) :=
  if i+j ≤ n then K (n-(i+j)) p v else 0

def impulse (K : Nat → V → V → R) (n : Nat) (src : V → R) (p : Nat → V) :=
  ∀ j ≤ n, ∀ v, sum (List.range (n+1)) (fun i => entry K n i j (p i) v) =
    if j = n then src v else 0

private theorem evaluate (K : Nat → V → V → R) (n : Nat) (s : V → R)
    (p q : Nat → V) (hp : impulse K n s p) :
    sum (List.range (n+1)) (fun j =>
      sum (List.range (n+1)) (fun i => entry K n i j (p i) (q j))) = s (q n) := by
  let f := fun j => sum (List.range (n+1)) (fun i => entry K n i j (p i) (q j))
  have zero (xs : List Nat) (small : ∀ j ∈ xs, j < n) : sum xs f = 0 := by
    induction xs with
    | nil => simp [sum]
    | cons j js ih =>
      simp only [List.forall_mem_cons] at small
      have hj : f j = 0 := by
        unfold f
        rw [hp j (by omega)]
        simp [show j ≠ n by omega]
      have rest := ih small.2
      simp [sum, hj] at rest ⊢
      grind
  have z := zero (List.range n) (by simp)
  have last : f n = s (q n) := by simp [f, hp n (by omega)]
  change sum (List.range (n+1)) f = _
  rw [List.range_succ]
  have append (xs : List Nat) : sum (xs ++ [n]) f = sum xs f + f n := by
    induction xs <;> simp [sum] at * <;> grind
  rw [append, z, last]
  grind

theorem exchange (K : Nat → V → V → R) (n : Nat) (s r : V → R)
    (p q : Nat → V) (sym : ∀ k x y, K k x y = K k y x)
    (hp : impulse K n s p) (hq : impulse K n r q) : r (p n) = s (q n) := by
  rw [← evaluate K n r q p hq, ← evaluate K n s p q hp, swap]
  apply congrArg (sum _)
  funext i
  apply congrArg (sum _)
  funext j
  unfold entry
  rw [Nat.add_comm j i, sym _ (q i) (p j)]

theorem driven (rows : List I) (trace : I → V → R) (weight : Nat → I → R)
    (s r : V → R) (p q : Nat → V) (signal : Nat → R) (n : Nat)
    (hp : ∀ k ≤ n, impulse (kernel rows trace weight) k s p)
    (hq : ∀ k ≤ n, impulse (kernel rows trace weight) k r q) :
    sum (List.range (n+1)) (fun i => signal i * r (p (n-i))) =
    sum (List.range (n+1)) (fun i => signal i * s (q (n-i))) := by
  apply congrArg (sum _)
  funext i
  rw [exchange _ (n-i) s r p q (symmetric rows trace weight)
    (hp _ (by omega)) (hq _ (by omega))]

-- Symmetrization alone cannot establish exchange of the original traces.
theorem average (a b half : R) (h : 2*half = 1) :
    half*(a+b) = half*(b+a) ∧ half*(a+b) - a = half*(b-a) := by
  have := congrArg (fun x => x*a) h
  grind

-- A stationary wall driven by (current + previous)/2 contributes
-- both the current lag and the preceding lag of its impulse response.
theorem centeredLag (rows : List I) (trace : I → V → R) (g : Nat → I → R)
    (half : R) (k : Nat) (p q : V) :
    kernel rows trace (fun t i => half*(g (t+1) i + g t i)) k p q =
    kernel rows trace (fun t i => half*g t i) (k+1) p q +
    kernel rows trace (fun t i => half*g t i) k p q := by
  unfold kernel
  rw [← GridIndex.split]
  apply congrArg (sum _)
  funext
  grind

end PureSound.Reciprocity

#print axioms PureSound.Reciprocity.symmetric
#print axioms PureSound.Reciprocity.exchange
#print axioms PureSound.Reciprocity.driven
#print axioms PureSound.Reciprocity.average
#print axioms PureSound.Reciprocity.centeredLag
