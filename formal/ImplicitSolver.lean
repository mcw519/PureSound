import BoundaryAssembly

namespace PureSound.ImplicitSolver
open Std Lean.Grind PureSound.GridIndex PureSound.BoundaryAssembly
variable {R I : Type} [CommRing R] {z y x : Nat}

abbrev Mat (n : Nat) (R : Type) := Fin n → Fin n → R

def mv {n : Nat} (A : Mat n R) (p : Fin n → R) (i : Fin n) :=
  sum (List.finRange n) fun j => A i j * p j

def Xop (A : Mat x R) (p : Field z y x R) : Field z y x R :=
  fun (k,j,i) => mv A (fun l => p (k,j,l)) i
def Yop (A : Mat y R) (p : Field z y x R) : Field z y x R :=
  fun (k,j,i) => mv A (fun l => p (k,l,i)) j
def Zop (A : Mat z R) (p : Field z y x R) : Field z y x R :=
  fun (k,j,i) => mv A (fun l => p (l,j,i)) k

private theorem factor (l : List I) (k : R) (f : I → R) :
    sum l (fun i => k*f i) = k*sum l f := by
  induction l <;> simp [sum] at * <;> grind

theorem interchange (A : Mat x R) (B : Mat y R) (p : Fin x → Fin y → R)
    (i : Fin x) (j : Fin y) :
    mv A (fun r => mv B (p r) j) i =
      mv B (fun s => mv A (fun r => p r s) i) j := by
  unfold mv
  simp only [← factor]
  rw [swap]
  apply congrArg (sum _)
  funext
  apply congrArg (sum _)
  funext
  grind

theorem xy (A : Mat x R) (B : Mat y R) (p : Field z y x R) :
    Xop A (Yop B p) = Yop B (Xop A p) := by
  funext ⟨k,j,i⟩
  exact interchange A B (fun r s => p (k,s,r)) i j

theorem xz (A : Mat x R) (C : Mat z R) (p : Field z y x R) :
    Xop A (Zop C p) = Zop C (Xop A p) := by
  funext ⟨k,j,i⟩
  exact interchange A C (fun r s => p (s,j,r)) i k

theorem yz (B : Mat y R) (C : Mat z R) (p : Field z y x R) :
    Yop B (Zop C p) = Zop C (Yop B p) := by
  funext ⟨k,j,i⟩
  exact interchange B C (fun r s => p (s,r,i)) j k

def transform (A : Mat x R) (B : Mat y R) (C : Mat z R) (p : Field z y x R) :=
  Zop C (Yop B (Xop A p))

theorem cancel (A D : Mat x R) (B E : Mat y R) (C F : Mat z R)
    (hx : ∀ t, mv D (mv A t) = t) (hy : ∀ t, mv E (mv B t) = t)
    (hz : ∀ t, mv F (mv C t) = t) (p : Field z y x R) :
    transform D E F (transform A B C p) = p := by
  have cx (q : Field z y x R) : Xop D (Xop A q) = q := by
    funext ⟨k,j,i⟩
    exact congrFun (hx (fun r => q (k,j,r))) i
  have cy (q : Field z y x R) : Yop E (Yop B q) = q := by
    funext ⟨k,j,i⟩
    exact congrFun (hy (fun r => q (k,r,i))) j
  have cz (q : Field z y x R) : Zop F (Zop C q) = q := by
    funext ⟨k,j,i⟩
    exact congrFun (hz (fun r => q (r,j,i))) k
  unfold transform
  rw [xz, xy, cx, yz, cy, cz]

def plus (p q : Field z y x R) : Field z y x R := fun j => p j + q j

theorem distribute (A : Mat x R) (B : Mat y R) (C : Mat z R)
    (p q : Field z y x R) :
    transform A B C (plus p q) = plus (transform A B C p) (transform A B C q) := by
  have h {n : Nat} (M : Mat n R) (u v : Fin n → R) (i : Fin n) :
      mv M (fun r => u r + v r) i = mv M u i + mv M v i := by
    unfold mv
    rw [← GridIndex.split]
    apply congrArg (sum _)
    funext
    grind
  funext ⟨k,j,i⟩
  simp only [transform,plus,Xop,Yop,Zop,h]

-- Exact contract of the padded one-dimensional eigendecomposition.
structure Basis (n : Nat) (R : Type) [CommRing R] where
  load : Mat n R
  forward : Mat n R
  back : Mat n R
  value : Fin n → R
  left : ∀ t, mv back (mv forward t) = t
  right : ∀ t, mv forward (mv back t) = t
  eigen : ∀ t i, mv forward (mv load t) i = value i * mv forward t i

variable (A : Basis x R) (B : Basis y R) (C : Basis z R)

def system (p : Field z y x R) :=
  plus (plus (plus p (Xop A.load p)) (Yop B.load p)) (Zop C.load p)

def denom : Field z y x R := fun (k,j,i) => 1+A.value i+B.value j+C.value k
def T := transform A.forward B.forward C.forward
def U := transform A.back B.back C.back

theorem diagonal (p : Field z y x R) (j : Cell z y x) :
    T A B C (system A B C p) j = denom A B C j * T A B C p j := by
  obtain ⟨k,j,i⟩ := j
  have hx : T A B C (Xop A.load p) (k,j,i) = A.value i * T A B C p (k,j,i) := by
    unfold T transform
    rw [← xy A.forward, ← xz A.forward, ← xy A.load, ← xz A.load, ← xy A.forward, ← xz A.forward]
    exact A.eigen (fun r => Zop C.forward (Yop B.forward p) (k,j,r)) i
  have hy : T A B C (Yop B.load p) (k,j,i) = B.value j * T A B C p (k,j,i) := by
    unfold T transform
    rw [xy A.forward B.load, ← yz B.forward, ← yz B.load, ← yz B.forward]
    exact B.eigen (fun r => Zop C.forward (Xop A.forward p) (k,r,i)) j
  have hz : T A B C (Zop C.load p) (k,j,i) = C.value k * T A B C p (k,j,i) := by
    unfold T transform
    rw [xz A.forward C.load, yz B.forward C.load]
    exact C.eigen (fun r => Yop B.forward (Xop A.forward p) (r,j,i)) k
  unfold T at *
  simp only [system, distribute, plus, denom]
  rw [hx,hy,hz]
  grind

theorem undo (p : Field z y x R) : U A B C (T A B C p) = p :=
  cancel _ _ _ _ _ _ A.left B.left C.left p

theorem redo (p : Field z y x R) : T A B C (U A B C p) = p :=
  cancel _ _ _ _ _ _ A.right B.right C.right p

-- Multiplicative reciprocals allow the result to use the same ordered
-- ring interface as the stability proof.
def solve (inv rhs : Field z y x R) :=
  U A B C (fun j => inv j * T A B C rhs j)

theorem uniqueSolve (inv rhs p : Field z y x R)
    (recip : ∀ j, denom A B C j * inv j = 1) :
    system A B C p = rhs ↔ p = solve A B C inv rhs := by
  constructor
  · intro h
    rw [← h]
    unfold solve
    have eq : (fun j => inv j * T A B C (system A B C p) j) = T A B C p := by
      funext j
      rw [diagonal]
      generalize T A B C p j = t
      rw [show inv j * (denom A B C j * t) = (denom A B C j * inv j)*t by grind, recip]
      grind
    rw [eq,undo]
  · intro h
    rw [h]
    suffices eq : T A B C (system A B C (solve A B C inv rhs)) = T A B C rhs by
      exact (undo A B C _).symm.trans ((congrArg (U A B C) eq).trans (undo A B C rhs))
    · funext j
      rw [diagonal,solve,redo]
      generalize T A B C rhs j = t
      rw [show denom A B C j * (inv j * t) = (denom A B C j * inv j)*t by grind, recip]
      grind

def gram {J : Type} (ports : List (Port z y x J)) (g : Port z y x J → R)
    (e : R) (p : Field z y x R) :=
  plus p (lift ports g e (sample e p))

theorem form {J : Type} (ports : List (Port z y x J)) (g : Port z y x J → R)
    (e : R) (p q : Field z y x R) :
    pp p (gram ports g e q) = pp p q + pairing ports g (sample e q) (sample e p) := by
  rw [← transpose]
  unfold pp gram plus
  rw [← GridIndex.split]
  apply congrArg (sum _)
  funext
  grind

theorem symmetricGram {J : Type} (ports : List (Port z y x J)) (g : Port z y x J → R)
    (e : R) (p q : Field z y x R) :
    pp p (gram ports g e q) = pp q (gram ports g e p) := by
  rw [form,form,fieldSymm p q]
  unfold pairing
  congr 1
  apply congrArg (sum _)
  funext
  grind

theorem scalar (d : R) (p : Field z y x R) :
    T A B C (fun j => d*p j) = fun j => d*T A B C p j := by
  have h {n : Nat} (M : Mat n R) (t : Fin n → R) (i : Fin n) :
      mv M (fun r => d*t r) i = d*mv M t i := by
    unfold mv
    rw [← factor]
    apply congrArg (sum _)
    funext
    grind
  funext ⟨k,j,i⟩
  simp only [T,transform,Xop,Yop,Zop,h]

theorem eigenmode (j : Cell z y x) :
    let p := U A B C (basis j)
    system A B C p = fun i => denom A B C j * p i := by
  let p := U A B C (basis j)
  have h : T A B C (system A B C p) = T A B C (fun i => denom A B C j * p i) := by
    rw [scalar]
    funext i
    rw [diagonal]
    unfold p
    rw [redo]
    unfold basis
    split <;> grind
  exact (undo A B C _).symm.trans ((congrArg (U A B C) h).trans (undo A B C _))

-- Collapse the two tangential sums to the line through the output cell.
section Assembly
variable {J : Type}

private theorem gather (l : List I) (f : I → List J) (h : J → R) :
    sum (l.flatMap f) h = sum l (fun i => sum (f i) h) := by
  have app (a b : List J) : sum (a++b) h = sum a h + sum b h := by
    induction a <;> simp [sum] at * <;> grind
  induction l with
  | nil => rfl
  | cons i l ih =>
    rw [List.flatMap_cons,app,ih]
    rfl

def contribution (e : R) (g : Port z y x Unit → R) (p : Field z y x R)
    (i : Cell z y x) (face : Face z y x) :=
  g (face,()) * (sample e p (face,()) * sample e (basis i) (face,()))

def lineLoad {n : Nat} (d : Axis) (f : Fin (n+6) → Cell z y x)
    (e : R) (g : Port z y x Unit → R) (p : Field z y x R) (i : Cell z y x) :=
  sum (ends d f) (contribution e g p i)

theorem collapse {m n r : Nat} (d : Axis)
    (f : Fin m × Fin n → Fin (r+6) → Cell z y x)
    (i : Cell z y x) (t : Fin m × Fin n)
    (disjoint : ∀ j k, i = f j k → j = t)
    (e : R) (g : Port z y x Unit → R) (p : Field z y x R) :
    sum ((pairs (List.finRange m) (List.finRange n)).flatMap
      fun j => ends d (f j)) (contribution e g p i) =
      lineLoad d (f t) e g p i := by
  rw [gather,productSum]
  have eq (a : Fin m) (b : Fin n) :
      sum (ends d (f (a,b))) (contribution e g p i) =
        if b = t.2 then (if a = t.1 then lineLoad d (f (a,b)) e g p i else 0) else 0 := by
    by_cases h : (a,b) = t
    · subst t
      simp [lineLoad]
    have ne (k) : i ≠ f (a,b) k := fun he => h (disjoint _ _ he)
    have zero : sum (ends d (f (a,b))) (contribution e g p i) = 0 := by
      simp [sum,ends,contribution,sample,basis,ne]
      grind
    rw [zero]
    split <;> grind
  simp only [eq,pick]

abbrev Gains (z y x : Nat) (R : Type) := Port (z+6) (y+6) (x+6) Unit → R

def six (z y x : Nat) := ports6 z y x [()]

theorem assemble (D : Basis (x+6) R) (E : Basis (y+6) R) (G : Basis (z+6) R)
    (e : R) (g : Gains z y x R)
    (hx : ∀ (p : P z y x R) k j i, mv D.load (fun l => p (k,j,l)) i =
      lineLoad .X (fun l => (k,j,l)) e g p (k,j,i))
    (hy : ∀ (p : P z y x R) k j i, mv E.load (fun l => p (k,l,i)) j =
      lineLoad .Y (fun l => (k,l,i)) e g p (k,j,i))
    (hz : ∀ (p : P z y x R) k j i, mv G.load (fun l => p (l,j,i)) k =
      lineLoad .Z (fun l => (l,j,i)) e g p (k,j,i))
    (p : P z y x R) :
    system D E G p = gram (six z y x) g e p := by
  funext ⟨k,j,i⟩
  let f := contribution e g p (k,j,i)
  have app (a b : List (Face (z+6) (y+6) (x+6))) :
      sum (a++b) f = sum a f + sum b f := by
    induction a <;> simp [sum] at * <;> grind
  have h : lift (six z y x) g e (sample e p) (k,j,i) = sum (faces6 z y x) f := by
    unfold lift pairing six ports6
    rw [productSum]
    apply congrArg (sum _)
    funext t
    simp [sum,f,contribution]
    grind
  have h1 := collapse (m:=z+6) (n:=y+6) (r:=x) .X
    (fun t l => (t.1,t.2,l)) (k,j,i) (k,j) (by intro t l; simp; grind) e g p
  have h2 := collapse (m:=z+6) (n:=x+6) (r:=y) .Y
    (fun t l => (t.1,l,t.2)) (k,j,i) (k,i) (by intro t l; simp; grind) e g p
  have h3 := collapse (m:=y+6) (n:=x+6) (r:=z) .Z
    (fun t l => (l,t.1,t.2)) (k,j,i) (j,i) (by intro t l; simp; grind) e g p
  simp only [system,gram,plus,Xop,Yop,Zop,hx,hy,hz,h,faces6,app]
  unfold f
  rw [h1,h2,h3]
  grind
end Assembly

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

private theorem sq (r : R) : 0 ≤ r*r := by
  by_cases h : 0 ≤ r
  · exact OrderedRing.mul_nonneg h h
  have hn : 0 ≤ (-r)*(-r) := by apply OrderedRing.mul_nonneg <;> grind
  grind

theorem coercive {J : Type} (ports : List (Port z y x J)) (g : Port z y x J → R)
    (e : R) (hg : ∀ j, 0 ≤ g j) (p : Field z y x R) :
    pp p p ≤ pp p (gram ports g e p) := by
  rw [form]
  have h : 0 ≤ pairing ports g (sample e p) (sample e p) := by
    induction ports with
    | nil => simp [pairing,sum]; grind
    | cons j l ih =>
      have := OrderedRing.mul_nonneg (hg j) (sq (sample e p j))
      simp [pairing,sum] at *
      grind
  grind

theorem definite (p : Field z y x R) (h : p ≠ fun _ => 0) : 0 < pp p p := by
  have aux (l : List (Cell z y x)) :
      0 ≤ sum l (fun j => p j * p j) ∧
      (sum l (fun j => p j * p j) = 0 → ∀ i, sum l (fun j => p j * basis j i) = 0) := by
    induction l with
    | nil => simp [sum]; grind
    | cons j l ih =>
      have hj := sq (p j)
      have hz : p j * p j = 0 → p j = 0 := by
        by_cases hp : 0 < p j
        · have := OrderedRing.mul_pos hp hp
          grind
        by_cases hn : p j < 0
        · have hh : 0 < (-p j)*(-p j) := by apply OrderedRing.mul_pos <;> grind
          grind
        grind
      simp only [sum,List.map_cons,List.sum_cons] at *
      constructor
      · grind
      intro he i
      have hr := ih.2 (by grind) i
      have := hz (by grind)
      grind
  have ha := aux (cells z y x)
  by_cases b : pp p p = 0
  · exfalso
    apply h
    exact (expand p).symm.trans (funext (ha.2 b))
  exact lt_of_le_of_ne ha.1 (Ne.symm b)

theorem lower (bound : ∀ p, pp p p ≤ pp p (system A B C p)) (j : Cell z y x) :
    1 ≤ denom A B C j := by
  let p := U A B C (basis j)
  have hp : p ≠ fun _ => 0 := by
    intro h
    have h1 : T A B C p = basis j := redo A B C _
    have zero := scalar A B C 0 p
    rw [show (fun i => 0*p i) = p by funext i; rw [h]; grind] at zero
    have hj := congrFun zero j
    rw [h1] at hj
    simp [basis] at hj
    grind
  have pos := definite p hp
  have eq : pp p (system A B C p) = denom A B C j * pp p p := by
    rw [show system A B C p = _ from eigenmode A B C j]
    unfold pp
    rw [← factor]
    apply congrArg (sum _)
    funext
    grind
  have b := bound p
  rw [eq] at b
  by_cases h : denom A B C j < 1
  · have bad : 0 < (1-denom A B C j)*pp p p := by
      apply OrderedRing.mul_pos _ pos
      grind
    grind
  grind

section
variable {F : Type} [Lean.Grind.Field F] [LE F] [LT F] [LawfulOrderLT F]
  [IsLinearOrder F] [OrderedRing F]

theorem exactSolve (D : Basis x F) (E : Basis y F) (G : Basis z F)
    {J : Type} (ports : List (Port z y x J)) (g : Port z y x J → F)
    (e : F) (hg : ∀ j, 0 ≤ g j)
    (assembly : ∀ p, system D E G p = gram ports g e p)
    (rhs : Field z y x F) :
    ∃ solution, gram ports g e solution = rhs ∧
      ∀ p, gram ports g e p = rhs → p = solution := by
  have h (j : Cell z y x) : 1 ≤ denom D E G j := by
    apply lower
    intro p
    rw [assembly]
    exact coercive ports g e hg p
  let inv := fun j => (denom D E G j)⁻¹
  have hi (j) : denom D E G j * inv j = 1 := by
    apply Lean.Grind.Field.mul_inv_cancel
    have := h j
    grind
  refine ⟨solve D E G inv rhs, ?_, ?_⟩
  · rw [← assembly]
    exact (uniqueSolve D E G inv rhs _ hi).mpr rfl
  intro p hp
  rw [← assembly] at hp
  exact (uniqueSolve D E G inv rhs p hi).mp hp

theorem sixWallSolve (D : Basis (x+6) F) (E : Basis (y+6) F) (G : Basis (z+6) F)
    (e : F) (g : Gains z y x F)
    (hx : ∀ (p : P z y x F) k j i, mv D.load (fun l => p (k,j,l)) i =
      lineLoad .X (fun l => (k,j,l)) e g p (k,j,i))
    (hy : ∀ (p : P z y x F) k j i, mv E.load (fun l => p (k,l,i)) j =
      lineLoad .Y (fun l => (k,l,i)) e g p (k,j,i))
    (hz : ∀ (p : P z y x F) k j i, mv G.load (fun l => p (l,j,i)) k =
      lineLoad .Z (fun l => (l,j,i)) e g p (k,j,i))
    (hg : ∀ j, 0 ≤ g j) (rhs : P z y x F) :
    ∃ solution, gram (six z y x) g e solution = rhs ∧
      ∀ p, gram (six z y x) g e p = rhs → p = solution :=
  exactSolve D E G _ g e hg (assemble D E G e g hx hy hz) rhs
end

#print axioms sixWallSolve
#print axioms assemble
#print axioms diagonal
#print axioms coercive
#print axioms lower
#print axioms exactSolve
end PureSound.ImplicitSolver
