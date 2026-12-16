import Std

namespace PureSound.ImageLattice

-- Lengths are integer multiples of any common positive unit.
def image (L s k : Int) :=
  2*((k+1)/2)*L + (if k%2 = 0 then s else -s)

theorem tile (L s k : Int) (hs : 0 < s) (hl : s < L) :
    k*L < image L s k ∧ image L s k < (k+1)*L := by
  unfold image
  rw [Int.add_mul, Int.one_mul]
  split
  · rw [show 2*((k+1)/2) = k by omega]
    omega
  · rw [show 2*((k+1)/2) = k+1 by omega, Int.add_mul, Int.one_mul]
    omega

theorem neighbor (L s k : Int) :
    image L s (k+1) = 2*((k+1)*L) - image L s k := by
  unfold image
  by_cases h : k%2 = 0
  · rw [if_pos h, if_neg (show (k+1)%2 ≠ 0 by omega),
        show 2*((k+1)/2) = k by omega, show 2*((k+1+1)/2) = k+2 by omega]
    grind
  · rw [if_neg h, if_pos (show (k+1)%2 = 0 by omega),
        show 2*((k+1)/2) = k+1 by omega, show 2*((k+1+1)/2) = k+1 by omega]
    grind

theorem ordered (L s i j : Int) (hs : 0 < s) (hl : s < L) (lt : i < j) :
    image L s i < image L s j := by
  have h := Int.mul_le_mul_of_nonneg_right (show i+1 ≤ j by omega) (show 0 ≤ L by omega)
  have a := tile L s i hs hl
  have b := tile L s j hs hl
  omega

theorem injective (L s i j : Int) (hs : 0 < s) (hl : s < L)
    (eq : image L s i = image L s j) : i = j := by
  by_cases a : i < j
  · have := ordered L s i j hs hl a
    omega
  by_cases b : j < i
  · have := ordered L s j i hs hl b
    omega
  omega

def span (n : Nat) := (List.range (2*n+1)).map fun (i : Nat) => (i:Int)-n

theorem inSpan (n : Nat) (k : Int) : k ∈ span n ↔ k.natAbs ≤ n := by
  simp only [span,List.mem_map,List.mem_range]
  constructor
  · rintro ⟨i,hi,rfl⟩
    omega
  · intro h
    exact ⟨(k+n).toNat, by omega, by omega⟩

theorem uniqueSpan (n : Nat) : (span n).Nodup := by
  apply List.pairwise_map.mpr
  apply List.Pairwise.imp _ List.nodup_range
  intro i j h
  dsimp
  omega

def pairs {I J : Type} (xs : List I) (f : I → List J) :=
  xs.flatMap fun i => (f i).map fun j => (i,j)

theorem member {I J : Type} (xs : List I) (f : I → List J) (i : I) (j : J) :
    (i,j) ∈ pairs xs f ↔ i ∈ xs ∧ j ∈ f i := by simp [pairs]

theorem uniquePairs {I J : Type} (xs : List I) (f : I → List J)
    (hx : xs.Nodup) (hf : ∀ i, (f i).Nodup) : (pairs xs f).Nodup := by
  apply List.pairwise_flatMap.mpr
  constructor
  · intro i _
    apply List.pairwise_map.mpr
    exact List.Pairwise.imp (by simp) (hf i)
  · apply List.Pairwise.imp _ hx
    intro i j h
    simp
    grind

abbrev Order := Int × Int × Int
def degree (k : Order) := k.1.natAbs + k.2.1.natAbs + k.2.2.natAbs
def lattice (n : Nat) := pairs (span n) fun i =>
  pairs (span (n-i.natAbs)) fun j => span (n-i.natAbs-j.natAbs)
def reflections (n : Nat) := (lattice n).filter fun k => k != (0,0,0)

theorem complete (n : Nat) (k : Order) :
    k ∈ reflections n ↔ 0 < degree k ∧ degree k ≤ n := by
  obtain ⟨i,j,l⟩ := k
  simp [reflections,lattice,member,inSpan,degree]
  omega

theorem noDuplicates (n : Nat) : (reflections n).Nodup := by
  apply List.Pairwise.filter
  exact uniquePairs _ _ (uniqueSpan _) (fun _ => uniquePairs _ _ (uniqueSpan _) (fun _ => uniqueSpan _))

-- The unfolded ray runs from the image to the receiver in tile zero.
def planes (k : Int) := (List.range k.natAbs).map fun (i : Nat) =>
  min k 0 + 1 + (i:Int)

theorem planeSet (k j : Int) : j ∈ planes k ↔ min k 0 < j ∧ j ≤ max k 0 := by
  simp only [planes,List.mem_map,List.mem_range]
  constructor
  · rintro ⟨i,hi,rfl⟩
    omega
  · intro h
    exact ⟨(j-min k 0-1).toNat,by omega,by omega⟩

theorem uniquePlanes (k : Int) : (planes k).Nodup := by
  apply List.pairwise_map.mpr
  apply List.Pairwise.imp _ List.nodup_range
  intro i j h
  dsimp
  omega

def between (a b c : Int) := (a < b ∧ b < c) ∨ (c < b ∧ b < a)

theorem crosses (L s r k j : Int) (hs : 0 < s) (hl : s < L)
    (hr : 0 < r) (hu : r < L) :
    j ∈ planes k ↔ between (image L s k) (j*L) r := by
  have pos : 0 ≤ L := by omega
  have hit := tile L s k hs hl
  have side : (j ≤ k ∧ j*L < image L s k) ∨ (k < j ∧ image L s k < j*L) := by
    by_cases h : j ≤ k
    · have := Int.mul_le_mul_of_nonneg_right h pos
      omega
    have := Int.mul_le_mul_of_nonneg_right (show k+1 ≤ j by omega) pos
    omega
  have base : (j ≤ 0 ∧ j*L < r) ∨ (0 < j ∧ r < j*L) := by
    by_cases h : j ≤ 0
    · have := Int.mul_le_mul_of_nonneg_right h pos
      omega
    have := Int.mul_le_mul_of_nonneg_right (show 1 ≤ j by omega) pos
    omega
  rw [planeSet]
  unfold between
  omega

def hits (k : Order) :=
  (planes k.1).length + (planes k.2.1).length + (planes k.2.2).length

theorem count (k : Order) : hits k = degree k := by simp [hits,degree,planes]

-- The final wall on an active axis is plane 1 for positive tiles and
-- plane 0 for negative tiles. Its side and the count recover the tile.
def decode (n : Nat) (upper : Bool) : Int := if upper then n else -(n:Int)

theorem lastWall (k : Int) (hk : k ≠ 0) :
    let last := if k > 0 then (1:Int) else 0
    last ∈ planes k ∧ (∀ j ∈ planes k, j.natAbs ≥ last.natAbs) ∧
    decode (planes k).length (decide (last%2 ≠ 0)) = k := by
  have len : (planes k).length = k.natAbs := by simp [planes]
  dsimp only
  simp only [len,planeSet,decode]
  split <;> simp <;> grind

theorem recovered (k : Int) :
    decode (planes k).length (decide (0 < k)) = k := by
  simp [decode,planes]
  split <;> omega

-- Exact hit times as positive fractions of the unfolded segment.
def time (a b c : Int) := ((b-a).natAbs, (c-a).natAbs)
theorem interior (a b c : Int) (h : between a b c) :
    0 < (time a b c).1 ∧ (time a b c).1 < (time a b c).2 := by
  unfold between at h
  simp only [time]
  omega

def tied (u v : Nat × Nat) := u.1*v.2 = v.1*u.2

theorem sameAxis (L s r k i j : Int) (hs : 0 < s) (hl : s < L)
    (hr : 0 < r) (hu : r < L) (hi : i ∈ planes k) (hj : j ∈ planes k)
    (tie : tied (time (image L s k) (i*L) r) (time (image L s k) (j*L) r)) :
    i = j := by
  have a := (crosses L s r k i hs hl hr hu).mp hi
  have b := (crosses L s r k j hs hl hr hu).mp hj
  have pos := interior _ _ _ a
  simp only [time,tied] at tie pos
  have eq := Nat.eq_of_mul_eq_mul_right (show 0 < (r-image L s k).natAbs by omega) tie
  unfold between at a b
  have hit : i*L = j*L := by omega
  exact Int.eq_of_mul_eq_mul_right (by omega : L ≠ 0) hit

-- Reflect an existing image across the original room's low or high wall.
def reflect (upper : Bool) (k : Int) := if upper then 1-k else -1-k

theorem physicalMirror (L s k : Int) (upper : Bool) :
    image L s (reflect upper k) = (if upper then 2*L else 0) - image L s k := by
  have parity : reflect upper k % 2 = 1 - k%2 := by unfold reflect; split <;> omega
  have trans : 2*((reflect upper k+1)/2) =
      (if upper then 2 else 0) - 2*((k+1)/2) := by
    unfold reflect
    split <;> omega
  unfold image
  rw [trans,parity]
  cases upper <;> by_cases h : k%2 = 0 <;> simp [h] <;> grind

-- Reachable in at most n reflections, including paths with cancellations.
inductive Reach : Nat → Order → Prop where
  | origin (n : Nat) : Reach n (0,0,0)
  | x {i j k n} (u : Bool) : Reach n (i,j,k) → Reach (n+1) (reflect u i,j,k)
  | y {i j k n} (u : Bool) : Reach n (i,j,k) → Reach (n+1) (i,reflect u j,k)
  | z {i j k n} (u : Bool) : Reach n (i,j,k) → Reach (n+1) (i,j,reflect u k)

theorem minimum (n : Nat) (k : Order) : Reach n k ↔ degree k ≤ n := by
  constructor
  · intro h
    induction h <;> simp only [degree,reflect] at * <;> grind
  induction n generalizing k with
  | zero =>
    obtain ⟨i,j,k⟩ := k
    simp only [degree]
    intro h
    have : i = 0 := by omega
    have : j = 0 := by omega
    have : k = 0 := by omega
    subst_vars
    exact .origin _
  | succ n ih =>
    obtain ⟨i,j,k⟩ := k
    simp only [degree] at *
    intro h
    have reduce (a : Int) (ha : a ≠ 0) :
        ∃ u b, reflect u b = a ∧ b.natAbs + 1 = a.natAbs := by
      refine ⟨decide (0 < a), reflect (decide (0 < a)) a, ?_⟩
      simp [reflect]
      split <;> omega
    by_cases hi : i ≠ 0
    · obtain ⟨u,b,eq,len⟩ := reduce i hi
      rw [← eq]
      exact .x u (ih (b,j,k) (by dsimp; omega))
    by_cases hj : j ≠ 0
    · obtain ⟨u,b,eq,len⟩ := reduce j hj
      rw [← eq]
      exact .y u (ih (i,b,k) (by dsimp; omega))
    by_cases hk : k ≠ 0
    · obtain ⟨u,b,eq,len⟩ := reduce k hk
      rw [← eq]
      exact .z u (ih (i,j,b) (by dsimp; omega))
    simp at hi hj hk
    subst_vars
    exact .origin _

theorem enumeration (n : Nat) (k : Order) :
    k ∈ reflections n ↔ Reach n k ∧ k ≠ (0,0,0) := by
  rw [complete,minimum]
  obtain ⟨i,j,k⟩ := k
  simp [degree]
  omega

-- Times expressed in common ticks. Strict separation rejects equality
-- at the threshold, matching the exclude policy on sorted parameters.
def separated (eps : Int) : List Int → Prop
  | [] => True
  | [_] => True
  | a::b::rest => a+eps < b ∧ separated eps (b::rest)

theorem allPairs (eps : Int) (he : 0 ≤ eps) (ts : List Int) :
    separated eps ts ↔ ts.Pairwise (fun a b => a+eps < b) := by
  induction ts with
  | nil => simp [separated]
  | cons a xs ih =>
    cases xs with
    | nil => simp [separated]
    | cons b rest =>
      rw [separated,ih]
      conv => rhs; rw [List.pairwise_cons]
      constructor
      · rintro ⟨hab,tail⟩
        refine ⟨?_,tail⟩
        intro c hc
        have h := (List.pairwise_cons.mp tail).1
        simp at hc
        rcases hc with eq | mem
        · subst c; exact hab
        have := h c mem
        omega
      · rintro ⟨h,tail⟩
        exact ⟨h b (by simp),tail⟩

def ordinary (n : Nat) (times : Order → List Int) (eps : Int) :=
  (reflections n).filter fun k => (times k).zip (times k).tail |>.all
    fun ab => decide (ab.1+eps < ab.2)

theorem adjacentCheck (ts : List Int) (eps : Int) :
    ((ts.zip ts.tail).all fun ab => decide (ab.1+eps < ab.2)) = true ↔ separated eps ts := by
  induction ts with
  | nil => simp [separated]
  | cons a xs ih =>
    cases xs with
    | nil => simp [separated]
    | cons b rest =>
      simp only [List.tail_cons,List.zip_cons_cons,List.all_cons,Bool.and_eq_true,
        decide_eq_true_eq,separated] at *
      exact and_congr_right fun _ => ih

theorem physical (n : Nat) (times : Order → List Int) (eps : Int) (he : 0 ≤ eps) :
    (ordinary n times eps).Nodup ∧ ∀ k, k ∈ ordinary n times eps ↔
      Reach n k ∧ k ≠ (0,0,0) ∧ (times k).Pairwise (fun a b => a+eps < b) := by
  constructor
  · exact List.Pairwise.filter _ (noDuplicates n)
  intro k
  simp only [ordinary,List.mem_filter,enumeration,adjacentCheck,allPairs eps he,and_assoc]

-- Read each axis from the receiver backwards. The nearest plane comes
-- first, with side given by parity, even for negative plane indices.
def planeAt (k : Int) (i : Nat) : Int := if k > 0 then i+1 else -(i:Int)
def word (k : Int) := (List.range k.natAbs).map fun i => decide (planeAt k i % 2 ≠ 0)

theorem indexedPlanes (k j : Int) :
    j ∈ planes k ↔ ∃ i : Nat, i < k.natAbs ∧ planeAt k i = j := by
  rw [planeSet]
  by_cases h : k > 0
  · simp only [planeAt,if_pos h]
    constructor
    · intro b
      exact ⟨(j-1).toNat,by omega,by omega⟩
    · rintro ⟨i,hi,eq⟩
      omega
  simp only [planeAt,if_neg h]
  constructor
  · intro b
    exact ⟨(-j).toNat,by omega,by omega⟩
  · rintro ⟨i,hi,eq⟩
    omega

def readWord (w : List Bool) := decode w.length (w.headD false)

theorem inverseWord (k : Int) : readWord (word k) = k := by
  unfold readWord word
  rw [List.length_map]
  cases eq : k.natAbs with
  | zero => simp [decode]; omega
  | succ n =>
    rw [List.range_succ_eq_map]
    by_cases h : k > 0 <;> simp [planeAt,h,decode,List.headD] <;> omega

def signature (k : Order) := (word k.1, word k.2.1, word k.2.2)

theorem uniqueSignature (i j : Order) (h : signature i = signature j) : i = j := by
  have eq := congrArg (fun w => (readWord w.1,readWord w.2.1,readWord w.2.2)) h
  simpa only [signature,inverseWord] using eq

def sorted (ts : List Int) := ts.mergeSort (fun a b => decide (a ≤ b))
def apart (eps a b : Int) := a+eps < b ∨ b+eps < a

theorem sortedCheck (ts : List Int) (eps : Int) (he : 0 ≤ eps) :
    (sorted ts).Pairwise (fun a b => a+eps < b) ↔ ts.Pairwise (apart eps) := by
  have perm : (sorted ts).Perm ts := List.mergeSort_perm _ _
  have order : (sorted ts).Pairwise (fun a b => a ≤ b) := by
    have h := List.sorted_mergeSort (le := fun a b : Int => decide (a ≤ b))
      (by simp; omega) (by simp; omega) ts
    simpa [sorted] using h
  rw [← perm.pairwise_iff (R := apart eps) (by unfold apart; grind)]
  constructor
  · exact List.Pairwise.imp fun h => Or.inl h
  simp only [List.pairwise_iff_getElem] at *
  intro h i j hi hj lt
  have a := order i j hi hj lt
  have b := h i j hi hj lt
  unfold apart at b
  omega

-- Use a common integer time scale per image. Inactive axes have no
-- events, and use denominator one to keep the common scale nonzero.
def ticks (a b : Int) (k L scale : Int) :=
  (planes k).map fun j => ((time a (j*L) b).1 : Int) * scale

def events (L s r k : Order) :=
  let a := image L.1 s.1 k.1
  let b := image L.2.1 s.2.1 k.2.1
  let c := image L.2.2 s.2.2 k.2.2
  let dx : Int := max 1 (time a a r.1).2
  let dy : Int := max 1 (time b b r.2.1).2
  let dz : Int := max 1 (time c c r.2.2).2
  ticks a r.1 k.1 L.1 (dy*dz) ++ ticks b r.2.1 k.2.1 L.2.1 (dx*dz) ++
    ticks c r.2.2 k.2.2 L.2.2 (dx*dy)

theorem eventCount (L s r k : Order) : (events L s r k).length = degree k := by
  simp [events,ticks,planes,degree,Nat.add_assoc]

theorem exactExclusion (n : Nat) (L s r : Order) :
    let paths := ordinary n (fun k => sorted (events L s r k)) 0
    paths.Nodup ∧ ∀ k, k ∈ paths ↔ Reach n k ∧ k ≠ (0,0,0) ∧ (events L s r k).Nodup := by
  have h := physical n (fun k => sorted (events L s r k)) 0 (by omega)
  refine ⟨h.1, fun k => ?_⟩
  rw [h.2 k, sortedCheck _ _ (by omega)]
  have eq : (events L s r k).Pairwise (apart 0) ↔ (events L s r k).Nodup :=
    List.Pairwise.iff (by unfold apart; intro a b; omega)
  rw [eq]

theorem commonScale (u v : Nat × Nat) (w : Nat) (hw : 0 < w) :
    u.1*(v.2*w) = v.1*(u.2*w) ↔ tied u v := by
  rw [← Nat.mul_assoc, ← Nat.mul_assoc]
  exact ⟨Nat.eq_of_mul_eq_mul_right hw, fun h => congrArg (· * w) h⟩

theorem noRepeatedWords (n : Nat) (times : Order → List Int) (eps : Int) :
    ((ordinary n times eps).map signature).Nodup := by
  apply List.pairwise_map.mpr
  have h : (ordinary n times eps).Nodup := List.Pairwise.filter _ (noDuplicates n)
  exact List.Pairwise.imp (fun ne eq => ne (uniqueSignature _ _ eq)) h

#print axioms physicalMirror
#print axioms injective
#print axioms crosses
#print axioms count
#print axioms lastWall
#print axioms sameAxis
#print axioms enumeration
#print axioms noRepeatedWords
#print axioms exactExclusion
end PureSound.ImageLattice
