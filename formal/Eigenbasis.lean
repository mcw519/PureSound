import ImplicitSolver

namespace PureSound.Eigenbasis
open Std Lean.Grind PureSound.GridIndex PureSound.ImplicitSolver
variable {R : Type} [CommRing R] {n : Nat}

structure V (R : Type) where
  a : R
  b : R
  c : R

def inner (u v : V R) := u.a*v.a + u.b*v.b + u.c*v.c
def act (M : V (V R)) (v : V R) : V R := ⟨inner M.a v, inner M.b v, inner M.c v⟩
def scale (k : R) (v : V R) : V R := ⟨k*v.a,k*v.b,k*v.c⟩

-- Rows are mutually orthogonal, with squared norms 334, 13 and 4342.
def w : V R := ⟨15,-10,3⟩
def Q : V (V R) := ⟨w, ⟨2,3,0⟩, ⟨-9,6,65⟩⟩
def back (d : R) : V (V R) :=
  ⟨scale d ⟨195,668,-9⟩, scale d ⟨-130,1002,6⟩, scale d ⟨39,0,65⟩⟩
def outer (k : R) : V (V R) := ⟨scale (15*k) w, scale (-10*k) w, scale (3*k) w⟩

theorem orthogonal :
    inner (Q : V (V R)).a Q.b = 0 ∧ inner (Q : V (V R)).a Q.c = 0 ∧
    inner (Q : V (V R)).b Q.c = 0 ∧ inner (Q : V (V R)).a Q.a = 334 ∧
    inner (Q : V (V R)).b Q.b = 13 ∧ inner (Q : V (V R)).c Q.c = 4342 := by
  simp only [inner,Q,w]
  grind

theorem inverse (d : R) (hd : 4342*d = 1) (v : V R) :
    act (back d) (act Q v) = v ∧ act Q (act (back d) v) = v := by
  have h (x : R) : 4342*d*x = x := by rw [hd]; grind
  have ha := h v.a
  have hb := h v.b
  have hc := h v.c
  cases v
  simp only [act,back,scale,Q,w,inner,V.mk.injEq] at *
  grind

theorem eigen (k : R) (v : V R) :
    act Q (act (outer k) v) = ⟨334*k*(act Q v).a,0,0⟩ := by
  simp only [act,outer,scale,Q,w,inner,V.mk.injEq]
  grind

abbrev Idx (n : Nat) := Fin (n+6)
def lo (n : Nat) : V (Idx n) := ⟨⟨0,by omega⟩,⟨1,by omega⟩,⟨2,by omega⟩⟩
def hi (n : Nat) : V (Idx n) := ⟨⟨n+5,by omega⟩,⟨n+4,by omega⟩,⟨n+3,by omega⟩⟩
def read (s : V (Idx n)) (p : Idx n → R) : V R := ⟨p s.a,p s.b,p s.c⟩
def pad (l r : V R) (p : Idx n → R) (i : Idx n) :=
  if i = (lo n).a then l.a else if i = (lo n).b then l.b else if i = (lo n).c then l.c
  else if i = (hi n).a then r.a else if i = (hi n).b then r.b else if i = (hi n).c then r.c
  else p i

omit [CommRing R] in
theorem low (l r : V R) (p : Idx n → R) : read (lo n) (pad l r p) = l := by
  cases l
  simp [read,pad,lo,Fin.ext_iff]

omit [CommRing R] in
theorem high (l r : V R) (p : Idx n → R) : read (hi n) (pad l r p) = r := by
  cases r
  simp [read,pad,lo,hi,Fin.ext_iff]

def row (s : V (Idx n)) (v : V R) (j : Idx n) :=
  (if j = s.a then v.a else 0) + (if j = s.b then v.b else 0) + (if j = s.c then v.c else 0)

def matrix (n : Nat) (L H : V (V R)) (k : R) : Mat (n+6) R :=
  fun i j => pad
    ⟨row (lo n) L.a j,row (lo n) L.b j,row (lo n) L.c j⟩
    ⟨row (hi n) H.a j,row (hi n) H.b j,row (hi n) H.c j⟩
    (fun t => if j = t then k else 0) i

private theorem unitRow (i : Idx n) (k : R) (p : Idx n → R) :
    sum (List.finRange (n+6)) (fun j => (if j = i then k else 0)*p j) = k*p i := by
  rw [show (fun j => (if j = i then k else 0)*p j) =
    (fun j => if j = i then k*p j else 0) by funext; split <;> grind]
  exact pick i (fun j => k*p j)

theorem rowAction (s : V (Idx n)) (v : V R) (p : Idx n → R) :
    sum (List.finRange (n+6)) (fun j => row s v j * p j) = inner v (read s p) := by
  unfold inner read
  simp only
  rw [← unitRow s.a v.a p, ← unitRow s.b v.b p, ← unitRow s.c v.c p,
      ← GridIndex.split, ← GridIndex.split]
  apply congrArg (sum _)
  funext j
  unfold row
  grind

theorem action (L H : V (V R)) (k : R) (p : Idx n → R) :
    mv (matrix n L H k) p =
      pad (act L (read (lo n) p)) (act H (read (hi n) p)) (fun i => k*p i) := by
  funext i
  unfold mv matrix pad
  unfold act
  by_cases ha : i = (lo n).a <;> simp only [ha, ↓reduceIte, rowAction]
  by_cases hb : i = (lo n).b <;> simp only [hb, ↓reduceIte, rowAction]
  by_cases hc : i = (lo n).c <;> simp only [hc, ↓reduceIte, rowAction]
  by_cases hd : i = (hi n).a <;> simp only [hd, ↓reduceIte, rowAction]
  by_cases he : i = (hi n).b <;> simp only [he, ↓reduceIte, rowAction]
  by_cases hf : i = (hi n).c <;> simp only [hf, ↓reduceIte, rowAction, unitRow]

theorem cancelPad (l r : V R) (p : Idx n → R) :
    pad (read (lo n) p) (read (hi n) p) (fun i => 1 * pad l r (fun j => 1*p j) i) = p := by
  funext i
  unfold pad read
  by_cases h0 : i = (lo n).a
  · simp only [if_pos h0] <;> grind
  by_cases h1 : i = (lo n).b
  · simp only [if_neg h0, if_pos h1] <;> grind
  by_cases h2 : i = (lo n).c
  · simp only [if_neg h0, if_neg h1, if_pos h2] <;> grind
  by_cases h3 : i = (hi n).a
  · simp only [if_neg h0, if_neg h1, if_neg h2, if_pos h3] <;> grind
  by_cases h4 : i = (hi n).b
  · simp only [if_neg h0, if_neg h1, if_neg h2, if_neg h3, if_pos h4] <;> grind
  by_cases h5 : i = (hi n).c
  · simp only [if_neg h0, if_neg h1, if_neg h2, if_neg h3, if_neg h4, if_pos h5] <;> grind
  simp only [h0,h1,h2,h3,h4,h5, ↓reduceIte]
  grind

def values (n : Nat) (l r : R) : Idx n → R :=
  pad ⟨334*l,0,0⟩ ⟨334*r,0,0⟩ (fun _ => 0)

def analytic (n : Nat) (d l r : R) (hd : 4342*d = 1) : Basis (n+6) R where
  load := matrix n (outer l) (outer r) 0
  forward := matrix n Q Q 1
  back := matrix n (back d) (back d) 1
  value := values n l r
  left := by
    intro t
    rw [action,action,low,high,(inverse d hd _).1,(inverse d hd _).1]
    exact cancelPad _ _ _
  right := by
    intro t
    rw [action,action,low,high,(inverse d hd _).2,(inverse d hd _).2]
    exact cancelPad _ _ _
  eigen := by
    intro t i
    rw [action,action,low,high,eigen,eigen,action]
    unfold values pad
    by_cases h0 : i = (lo n).a
    · simp only [if_pos h0] <;> grind
    by_cases h1 : i = (lo n).b
    · simp only [if_neg h0, if_pos h1] <;> grind
    by_cases h2 : i = (lo n).c
    · simp only [if_neg h0, if_neg h1, if_pos h2] <;> grind
    by_cases h3 : i = (hi n).a
    · simp only [if_neg h0, if_neg h1, if_neg h2, if_pos h3] <;> grind
    by_cases h4 : i = (hi n).b
    · simp only [if_neg h0, if_neg h1, if_neg h2, if_neg h3, if_pos h4] <;> grind
    by_cases h5 : i = (hi n).c
    · simp only [if_neg h0, if_neg h1, if_neg h2, if_neg h3, if_neg h4, if_pos h5] <;> grind
    simp only [h0,h1,h2,h3,h4,h5, ↓reduceIte]
    grind

open PureSound.BoundaryAssembly
variable {z y x : Nat}

theorem scatter (l r : V R) (i : Idx n) :
    pad l r (fun _ => 0) i = row (lo n) l i + row (hi n) r i := by
  simp only [pad,row,lo,hi,Fin.ext_iff]
  split <;> grind

theorem rankOne (k e : R) (s : V (Idx n)) (t : Idx n → R) (i : Idx n) :
    row s (act (outer (k*e*e)) (read s t)) i =
      k * ((e*(15*t s.a - 10*t s.b + 3*t s.c)) *
        (e*(15*(if i = s.a then 1 else 0) - 10*(if i = s.b then 1 else 0) +
          3*(if i = s.c then 1 else 0)))) := by
  have h : act (outer (k*e*e)) (read s t) =
      scale (k*e*e*(15*t s.a - 10*t s.b + 3*t s.c)) w := by
    simp only [act,outer,scale,inner,w,read,V.mk.injEq]
    grind
  rw [h]
  generalize 15*t s.a - 10*t s.b + 3*t s.c = u
  have ind (j : Idx n) (v : R) :
      (if i = j then v else 0) = v * (if i = j then 1 else 0) := by split <;> grind
  simp only [row,scale,w]
  rw [ind s.a, ind s.b, ind s.c]
  generalize (if i = s.a then (1:R) else 0) = a
  generalize (if i = s.b then (1:R) else 0) = b
  generalize (if i = s.c then (1:R) else 0) = c
  grind

def nearFace (axis : Axis) (f : Idx n → Cell z y x) : Face z y x :=
  ⟨axis, fun k => f ⟨k.val,by omega⟩⟩
def farFace (axis : Axis) (f : Idx n → Cell z y x) : Face z y x :=
  ⟨axis, fun k => f ⟨n+5-k.val,by omega⟩⟩

theorem line (axis : Axis) (f : Idx n → Cell z y x) (inj : ∀ i j, f i = f j ↔ i = j)
    (e d l r : R) (hd : 4342*d = 1) (g : Port z y x Unit → R)
    (hl : g (nearFace axis f,()) = l) (hr : g (farFace axis f,()) = r)
    (p : Field z y x R) (i : Idx n) :
    mv (analytic n d (l*e*e) (r*e*e) hd).load (fun j => p (f j)) i =
      lineLoad axis f e g p (f i) := by
  have h (a b : Idx n) : basis (f a) (f b) = (if a = b then (1:R) else 0) := by
    simp only [basis,inj]
  change mv (matrix n (outer (l*e*e)) (outer (r*e*e)) 0) _ i =
    contribution e g p (f i) (nearFace axis f) +
      (contribution e g p (f i) (farFace axis f) + 0)
  rw [action, show (fun j => (0:R)*p (f j)) = (fun _ => 0) by funext; grind,
    scatter,rankOne,rankOne]
  unfold contribution
  rw [hl,hr]
  simp only [sample,nearFace,farFace,h,lo,hi]
  rw [show ∀ a : R, a + 0 = a by intro; grind]
  rfl

-- Each wall has one effective gain. False selects the low end.
def gains (z y x : Nat) (g : Axis → Bool → R) : Gains z y x R :=
  fun j => g j.1.axis (match j.1.axis with
    | .X => decide ((j.1.cell 0).2.2.val ≠ 0)
    | .Y => decide ((j.1.cell 0).2.1.val ≠ 0)
    | .Z => decide ((j.1.cell 0).1.val ≠ 0))

theorem uniquePressure {F : Type} [Lean.Grind.Field F] [LE F] [LT F]
    [LawfulOrderLT F] [IsLinearOrder F] [OrderedRing F]
    (g : Axis → Bool → F) (hg : ∀ a b, 0 ≤ g a b)
    (rhs : P z y x F) :
    ∃ solution, gram (six z y x) (gains z y x g) (8:F)⁻¹ solution = rhs ∧
      ∀ p, gram (six z y x) (gains z y x g) (8:F)⁻¹ p = rhs → p = solution := by
  let e := (8:F)⁻¹
  let d := (4342:F)⁻¹
  have hd : 4342*d = 1 := Lean.Grind.Field.mul_inv_cancel (by grind)
  let make := fun n a => analytic n d (g a false*e*e) (g a true*e*e) hd
  refine sixWallSolve (make x .X) (make y .Y) (make z .Z) e (gains z y x g)
    ?_ ?_ ?_ (fun j => hg _ _) rhs
  · intro p k j i
    exact line (n:=x) (z:=z+6) (y:=y+6) (x:=x+6) .X (fun l => (k,j,l))
      (by simp) e d (g .X false) (g .X true) hd (gains z y x g) rfl
      (by simp [gains,farFace]) p i
  · intro p k j i
    exact line (n:=y) (z:=z+6) (y:=y+6) (x:=x+6) .Y (fun l => (k,l,i))
      (by simp) e d (g .Y false) (g .Y true) hd (gains z y x g) rfl
      (by simp [gains,farFace]) p j
  · intro p k j i
    exact line (n:=z) (z:=z+6) (y:=y+6) (x:=x+6) .Z (fun l => (l,j,i))
      (by simp) e d (g .Z false) (g .Z true) hd (gains z y x g) rfl
      (by simp [gains,farFace]) p k

#print axioms orthogonal
#print axioms inverse
#print axioms eigen
#print axioms analytic
#print axioms line
#print axioms uniquePressure
end PureSound.Eigenbasis
