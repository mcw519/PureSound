import FDN

namespace PureSound.FDN
open Std Lean.Grind
variable {R : Type} [CommRing R]

theorem appendEnergy (xs ys : List R) :
    energy (xs ++ ys) = energy xs + energy ys := by
  induction xs <;> simp [energy] at * <;> grind

theorem permEnergy {xs ys : List R} (h : xs.Perm ys) : energy xs = energy ys := by
  induction h <;> simp [energy] at * <;> grind

inductive Signed : List R → List R → Prop where
  | nil : Signed [] []
  | cons {x s : R} {xs ys} : s*s = 1 → Signed xs ys → Signed (x::xs) (s*x::ys)

theorem signEnergy {xs ys : List R} (h : Signed xs ys) : energy xs = energy ys := by
  induction h with
  | nil => rfl
  | @cons x s xs ys hs _ ih =>
    have h : s*s*(x*x) = x*x := by rw [hs]; grind
    simp only [energy]
    grind

-- Unnormalized Sylvester recursion, with a single final normalization.
def combine (u v : List R) := List.zipWith (· + ·) u v ++ List.zipWith (· - ·) u v

theorem pairEnergy (u v : List R) (same : u.length = v.length) :
    energy (combine u v) = 2*(energy u + energy v) := by
  unfold combine
  rw [appendEnergy]
  induction u generalizing v with
  | nil => cases v <;> simp [energy] at * <;> grind
  | cons x xs ih =>
    cases v with
    | nil => simp at same
    | cons y ys =>
      have := ih ys (by simpa using same)
      simp only [List.zipWith_cons_cons, energy]
      grind

inductive Sylvester : Nat → List R → List R → Prop where
  | one (x : R) : Sylvester 0 [x] [x]
  | double {n : Nat} {x y u v : List R} :
      Sylvester n x u → Sylvester n y v → Sylvester (n+1) (x++y) (combine u v)

theorem sylvesterEnergy {n : Nat} {x y : List R} (h : Sylvester n x y) :
    y.length = 2^n ∧ energy y = (2:R)^n * energy x := by
  induction h with
  | one => simp; grind
  | @double n x y u v _ _ hu hv =>
    constructor
    · simp [combine,hu.1,hv.1,Nat.pow_succ]; omega
    rw [pairEnergy _ _ (hu.1.trans hv.1.symm),hu.2,hv.2,appendEnergy,Semiring.pow_succ]
    grind

theorem scaleEnergy (c : R) (x : List R) :
    energy (x.map (c*·)) = c*c*energy x := by
  induction x <;> simp [energy] at * <;> grind

def Mixer (x y : List R) : Prop :=
  ∃ n c a b u v, x.Perm a ∧ Signed a b ∧ Sylvester n b u ∧
    c*c*(2:R)^n = 1 ∧ Signed (u.map (c*·)) v ∧ v.Perm y

theorem orthogonal {x y : List R} (h : Mixer x y) : energy y = energy x := by
  obtain ⟨n,c,a,b,u,v,ha,hb,hu,hc,hv,hy⟩ := h
  rw [← permEnergy hy, ← signEnergy hv, scaleEnergy, (sylvesterEnergy hu).2,
    permEnergy ha, signEnergy hb]
  have := congrArg (fun k => k*energy b) hc
  grind

-- The two slices in the block renderer. Offsets below the first
-- slice length address the suffix, all others address the prefix.
def slot (p n i : Nat) := if p+i < n then p+i else p+i-n

theorem slices (p n b i : Nat) (hp : p < n) (hb : b ≤ n) (hi : i < b) :
    let first := min b (n-p)
    slot p n i = (if i < first then p+i else i-first) ∧
      slot p n i < n ∧ slot p n i = (p+i)%n := by
  dsimp [slot]
  split
  · rw [Nat.mod_eq_of_lt (by omega)]
    split <;> omega
  · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
    split <;> omega

theorem visitOnce (p n j : Nat) (hp : p < n) (hj : j < n) :
    ∃ i, i < n ∧ slot p n i = j ∧ ∀ k, k < n → slot p n k = j → k = i := by
  refine ⟨if p ≤ j then j-p else n-p+j, ?_⟩
  unfold slot
  split <;> grind

-- A scalar overwrite seen from the next read pointer is a FIFO shift.
def view (buf : Nat → R) (p n : Nat) :=
  (List.range n).map fun i => buf (slot p n i)

omit [CommRing R] in
theorem fifo (buf : Nat → R) (p n : Nat) (hp : p < n) (w : R) :
    view (fun j => if j = p then w else buf j) ((p+1)%n) n =
      (view buf p n).drop 1 ++ [w] := by
  have next : (p+1)%n = if p+1 < n then p+1 else 0 := by
    split
    · exact Nat.mod_eq_of_lt (by omega)
    · rw [show p+1 = n by omega, Nat.mod_self]
  cases n with
  | zero => omega
  | succ m =>
    unfold view
    rw [next]
    conv => lhs; rw [List.range_succ, List.map_append]
    rw [List.range_succ_eq_map]
    simp only [List.map_cons,List.map_nil,List.map_map,List.drop_succ_cons,List.drop_zero]
    congr 1
    · apply List.map_congr_left
      intro i hi
      simp only [List.mem_range] at hi
      simp only [Function.comp_def,slot]
      split <;> grind
    · unfold slot
      split <;> grind

-- Consume one head and append one write at a time. A legal block
-- cannot observe its own writes, including when it fills the line.
def transact {α : Type} : List α → List α → List α × List α
  | [], _ => ([], [])
  | xs, [] => ([], xs)
  | x::xs, w::ws =>
    let result := transact (xs ++ [w]) ws
    (x::result.1, result.2)

theorem block {α : Type} (reads rest writes : List α)
    (len : reads.length = writes.length) :
    transact (reads ++ rest) writes = (reads, rest ++ writes) := by
  induction writes generalizing reads rest with
  | nil =>
    have h : reads = [] := by simpa using len
    subst reads
    cases rest <;> simp [transact]
  | cons w ws ih =>
    cases reads with
    | nil => simp at len
    | cons x xs =>
      simp only [List.cons_append,transact,List.append_assoc]
      rw [ih xs (rest ++ [w]) (by simpa using len)]
      simp

theorem advance (p n b : Nat) :
    ((p%n)+b)%n = (p+b)%n := by
  exact Nat.mod_add_mod p n b

-- Queue order is oldest first. The newest slot has unit weight.
def stored (q : R) : List R → R
  | [] => 0
  | x::xs => q^xs.length*(x*x) + stored q xs

def network (q : R) : List (List R) → R
  | [] => 0
  | l::ls => stored q l + network q ls

theorem enqueue (q w : R) (xs : List R) :
    stored q (xs ++ [w]) = q * stored q xs + w*w := by
  induction xs with
  | nil => simp [stored]; grind
  | cons x xs ih =>
    simp only [List.cons_append,stored,List.length_append,List.length_singleton,
      Semiring.pow_succ,ih]
    grind

-- If pressure decays by r per sample, a d-sample loop uses r^d.
theorem gainLaw (r : R) (d : Nat) : r^d * r^d = (r*r)^d := by
  induction d with
  | zero => grind
  | succ d ih =>
    rw [Semiring.pow_succ, Semiring.pow_succ (r*r), ← ih]
    grind

-- One synchronous read and write per nonempty delay. q is the energy
-- multiplier per sample. Gains are applied before the lossless mixer.
inductive Tick (q : R) : List (List R) → List (List R) → List R → List R → Prop where
  | nil : Tick q [] [] [] []
  | line {x g w : R} {xs ls next reads writes} :
      g*g = q^(xs.length+1) → Tick q ls next reads writes →
      Tick q ((x::xs)::ls) ((xs++[w])::next) (g*x::reads) (w::writes)

theorem accounting {q : R} {ls next : List (List R)} {reads writes : List R}
    (h : Tick q ls next reads writes) :
    network q next + energy reads = q*network q ls + energy writes := by
  induction h with
  | nil => simp [network,energy]; grind
  | @line x g w xs ls next reads writes hg _ ih =>
    have eq := congrArg (fun k => k*(x*x)) hg
    rw [Semiring.pow_succ] at eq
    simp only [network,stored,energy,enqueue]
    grind

def Run (q : R) (state : Nat → List (List R)) :=
  ∀ i, ∃ u v, Tick q (state i) (state (i+1)) u v ∧ Mixer u v

theorem exactDecay {q : R} {state : Nat → List (List R)} (h : Run q state) (n : Nat) :
    network q (state n) = q^n * network q (state 0) := by
  induction n with
  | zero => grind
  | succ i ih =>
    obtain ⟨u,v,step,mix⟩ := h i
    have eq := accounting step
    rw [orthogonal mix,ih] at eq
    rw [Semiring.pow_succ]
    grind

theorem rt60 {q : R} {state : Nat → List (List R)} (h : Run q state)
    (n : Nat) (target : 1000000*q^n = 1) :
    1000000*network q (state n) = network q (state 0) := by
  rw [exactDecay h]
  have := congrArg (fun k => k*network q (state 0)) target
  grind

def Fits (D : Nat) (ls : List (List R)) := ∀ l ∈ ls, l.length ≤ D+1

omit [CommRing R] in
theorem fitsTail {D : Nat} {l : List R} {ls : List (List R)} :
    Fits D (l::ls) ↔ l.length ≤ D+1 ∧ Fits D ls := by
  simp [Fits]

theorem sizes {q : R} {state : Nat → List (List R)} (h : Run q state)
    (D : Nat) (init : Fits D (state 0)) (n : Nat) : Fits D (state n) := by
  have keep {ls next : List (List R)} {u v : List R} (t : Tick q ls next u v) :
      Fits D ls → Fits D next := by
    induction t with
    | nil => exact id
    | line _ _ ih => simp only [fitsTail,List.length_append,List.length_cons]; grind
  induction n with
  | zero => exact init
  | succ i ih =>
    obtain ⟨_,_,t,_⟩ := h i
    exact keep t ih

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

private theorem mono {a b c : R} (ha : 0 ≤ a) (h : b ≤ c) : a*b ≤ a*c := by
  have := OrderedRing.mul_nonneg ha (show 0 ≤ c-b by grind)
  grind

private theorem shrink {a b : R} (ha : 0 ≤ a) (hb : b ≤ 1) : a*b ≤ a := by
  have := mono ha hb
  grind

private theorem powers (q : R) (hq : 0 ≤ q) (upper : q ≤ 1) (i j : Nat) (h : i ≤ j) :
    0 ≤ q^j ∧ q^j ≤ q^i ∧ q^i ≤ 1 := by
  have one (n : Nat) : 0 ≤ q^n ∧ q^n ≤ 1 := by
    induction n with
    | zero => grind
    | succ n ih =>
      rw [Semiring.pow_succ]
      exact ⟨OrderedRing.mul_nonneg ih.1 hq, le_trans (shrink ih.1 upper) ih.2⟩
  refine ⟨(one j).1, ?_, (one i).2⟩
  rw [show q^j = q^i*q^(j-i) by rw [← Semiring.pow_add, Nat.add_sub_of_le h]]
  exact shrink (one i).1 (one (j-i)).2

private theorem sandwich (a b c d x : R) (hx : 0 ≤ x)
    (lo : a ≤ b) (hi : b ≤ 1) (tail : a*c ≤ d ∧ d ≤ c) :
    a*(x+c) ≤ b*x+d ∧ b*x+d ≤ x+c := by
  have := mono hx lo
  have h := shrink hx hi
  grind

theorem comparison (q : R) (hq : 0 ≤ q) (upper : q ≤ 1)
    (D : Nat) (ls : List (List R)) (fits : Fits D ls) :
    q^D * network 1 ls ≤ network q ls ∧ network q ls ≤ network 1 ls := by
  have bound (l : List R) (hl : l.length ≤ D+1) :
      q^D * stored 1 l ≤ stored q l ∧ stored q l ≤ stored 1 l := by
    induction l with
    | nil => simp [stored]; grind
    | cons x xs ih =>
      simp only [List.length_cons] at hl
      have tail := ih (by omega)
      have hx : 0 ≤ x*x := by
        by_cases h : 0 ≤ x
        · exact OrderedRing.mul_nonneg h h
        have neg : 0 ≤ (-x)*(-x) := by apply OrderedRing.mul_nonneg <;> grind
        grind
      have pow := powers q hq upper xs.length D (by omega)
      have onePow (n : Nat) : (1:R)^n = 1 := by
        induction n with
        | zero => grind
        | succ n ih => rw [Semiring.pow_succ,ih]; grind
      simp only [stored, onePow, show ∀ t : R, 1*t = t by intro; grind]
      exact sandwich _ _ _ _ _ hx pow.2.1 pow.2.2 tail
  induction ls with
  | nil => simp [network]; grind
  | cons l ls ih =>
    have h := fitsTail.mp fits
    have head := bound l h.1
    have tail := ih h.2
    simp only [network]
    grind

-- Relative to q^n times initial unweighted energy, the discrepancy
-- is at most D samples of decay in either direction.
theorem envelope {q : R} {state : Nat → List (List R)}
    (run : Run q state) (hq : 0 ≤ q) (upper : q ≤ 1)
    (D : Nat) (fits : Fits D (state 0)) (n : Nat) :
    q^n * (q^D * network 1 (state 0)) ≤ network 1 (state n) ∧
    q^D * network 1 (state n) ≤ q^n * network 1 (state 0) := by
  have first := comparison q hq upper D _ fits
  have last := comparison q hq upper D _ (sizes run D fits n)
  rw [exactDecay run n] at last
  have pos := (powers q hq upper n n (le_refl _)).1
  exact ⟨le_trans (mono pos first.1) last.2, le_trans last.1 (mono pos first.2)⟩

-- Bracket the ordinary buffer energy at N-D and N+D without division.
theorem bracket {q : R} {state : Nat → List (List R)}
    (run : Run q state) (hq : 0 < q) (upper : q ≤ 1)
    (D N : Nat) (fits : Fits D (state 0)) (long : D ≤ N)
    (target : 1000000*q^N = 1) :
    network 1 (state 0) ≤ 1000000 * network 1 (state (N-D)) ∧
    1000000 * network 1 (state (N+D)) ≤ network 1 (state 0) := by
  have pos (n : Nat) : 0 < q^n := by
    induction n with
    | zero => grind
    | succ i ih =>
      rw [Semiring.pow_succ]
      exact OrderedRing.mul_pos ih hq
  have early := (envelope run (le_of_lt hq) upper D fits (N-D)).1
  have late := (envelope run (le_of_lt hq) upper D fits (N+D)).2
  have assoc (a b c : R) : a*(b*c) = a*b*c := by grind
  rw [assoc, ← Semiring.pow_add, Nat.sub_add_cancel long] at early
  rw [Nat.add_comm N D, Semiring.pow_add, ← assoc] at late
  have cancel (a b c : R) (ha : 0 < a) (h : a*b ≤ a*c) : b ≤ c := by
    by_cases bad : c < b
    · have := OrderedRing.mul_pos ha (show 0 < b-c by grind)
      grind
    grind
  have bound := mono (show (0:R) ≤ 1000000 by grind) (cancel _ _ _ (pos D) late)
  rw [assoc,target] at bound
  have before := mono (show (0:R) ≤ 1000000 by grind) early
  rw [assoc,target] at before
  grind

#print axioms gainLaw
#print axioms bracket
#print axioms orthogonal
#print axioms slices
#print axioms visitOnce
#print axioms fifo
#print axioms block
#print axioms advance
#print axioms exactDecay
#print axioms rt60
#print axioms envelope
end PureSound.FDN
