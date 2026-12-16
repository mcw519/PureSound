import Eigenbasis

namespace PureSound.StateEquivalence
open Std Lean.Grind PureSound.GridIndex PureSound.BoundaryAssembly PureSound.ImplicitSolver
variable {R : Type} [CommRing R]

-- Python stores two previous inputs and scaled outputs per biquad.
structure History (R : Type) where
  u1 : R
  u2 : R
  o1 : R
  o2 : R

def push (h : History R) (u o : R) : History R := ⟨u,h.u1,o,h.o1⟩
def rest : History R := ⟨0,0,0,0⟩

-- b is the reciprocal of 1+d+a². The middle numerator tap is zero.
def tail (a d g b u o : R) := -(g*d*b)*u - ((1-d+a*a)*b)*o
def history (a d g b : R) (h : History R) :=
  -(2*(a*a-1)*b)*h.o1 + tail a d g b h.u2 h.o2

def matchesR (a d g b : R) (h : History R) (x z : R) :=
  history a d g b h = g*b*(x-a*z) ∧ tail a d g b h.u1 h.o1 = g*b*(-x-a*z)

theorem initialR (a d g b : R) : matchesR a d g b rest 0 0 := by
  unfold matchesR history tail rest
  simp only
  grind

theorem resonant (a d g b x z u : R) (h : History R)
    (hb : (1+d+a*a)*b = 1) (state : matchesR a d g b h x z) :
    let y := b*(x-a*z+d*u)
    let o := g*d*b*u + history a d g b h
    PureSound.ResonantBoundary.residual a d x z u y = 0 ∧ o = g*y ∧
      matchesR a d g b (push h u o) (2*y-x) (z+2*a*y) := by
  intro y o
  have step : (1+d+a*a)*y = x-a*z+d*u := by
    unfold y
    generalize x-a*z+d*u = t
    rw [show (1+d+a*a)*(b*t) = (1+d+a*a)*b*t by grind,hb]
    grind
  have out : o = g*y := by unfold o y; unfold matchesR at state; grind
  refine ⟨by unfold PureSound.ResonantBoundary.residual; grind, out, ?_⟩
  obtain ⟨_,ht⟩ := state
  unfold matchesR
  rw [out]
  simp only [history,push,ht]
  constructor
  · grind
  · unfold tail
    have key : g*b*((1+d+a*a)*y) = g*b*(x-a*z+d*u) := by rw [step]
    grind

-- b = 1/(1+a), b0 = b1 = a*b, a1 = (a-1)*b.
def memory (a b prev low : R) := a*b*prev - (a-1)*b*low

theorem initialL (a b : R) : memory a b 0 0 = b*0 := by unfold memory; grind

theorem relax (a b lo hi x prev low u : R)
    (hb : (1+a)*b = 1) (state : memory a b prev low = b*x) :
    let y := a*b*u + memory a b prev low
    let z := 2*y-x
    z-x = 2*a*(u-y) ∧ memory a b u y = b*z ∧
      (lo*(a*b)+hi*(1-a*b))*u + (lo-hi)*memory a b prev low = lo*y+hi*(u-y) := by
  intro y z
  have step : (1+a)*y = x+a*u := by
    have eq : y = b*(x+a*u) := by unfold y; grind
    rw [eq, show (1+a)*(b*(x+a*u)) = (1+a)*b*(x+a*u) by grind,hb]
    grind
  have key : b*((1+a)*y) = b*(x+a*u) := by rw [step]
  unfold z
  refine ⟨by grind, ?_, ?_⟩
  · unfold memory
    grind
  · unfold y
    grind

variable {J : Type} {z y x : Nat}

def gain (k d h : R) := k*d*h
def explicitPart (d h old hist : R) := h*d*old + hist

-- k is c dt / spacing. h is one half. The history is not halved.
theorem unsplit (ports : List (Port z y x J)) (k d hist m : Port z y x J → R)
    (e h : R) (p q : Field z y x R)
    (mid : ∀ j, m j = h*(sample e p j + sample e q j)) (i : Cell z y x) :
    lift ports k e (fun j => d j*m j + hist j) i =
      lift ports k e (fun j => explicitPart (d j) h (sample e p j) (hist j)) i +
      lift ports (fun j => gain (k j) (d j) h) e (sample e q) i := by
  unfold lift pairing explicitPart gain
  rw [← GridIndex.split]
  apply congrArg (sum _)
  funext j
  dsimp only
  rw [mid]
  grind

-- Sum over branch labels before applying the common face lift.
theorem group (branches : List J) (e : R) (k u : U z y x J R) (i : Cell (z+6) (y+6) (x+6)) :
    lift (ports6 z y x branches) k e u i =
      lift (six z y x) (fun _ => 1) e
        (fun f => sum branches fun j => k (f.1,j)*u (f.1,j)) i := by
  unfold lift pairing ports6 six
  simp only [ports6,productSum]
  apply congrArg (sum _)
  funext f
  induction branches with
  | nil => simp [sum]; grind
  | cons j js ih =>
    simp [sum,sample] at *
    grind

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

def Realized (m d hist old next : R) :=
  0 ≤ d ∧ Branch m (d*m+hist) old next

omit [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem staticStep (m g : R) (hg : 0 ≤ g) : Realized m g 0 0 0 := by
  refine ⟨hg, ?_⟩
  rw [show g*m+0 = g*m by grind]
  exact .static m g hg

theorem relaxStep (a b lo hi x prev low u s : R)
    (ha : 0 ≤ a) (hb : (1+a)*b = 1) (hl : 0 ≤ lo) (hh : 0 ≤ hi)
    (hs : 0 ≤ s) (scale : 2*a*s = lo+hi) (state : memory a b prev low = b*x) :
    let y := a*b*u + memory a b prev low
    Realized u (lo*(a*b)+hi*(1-a*b)) ((lo-hi)*memory a b prev low)
      (s*x*x) (s*(2*y-x)*(2*y-x)) := by
  intro y
  obtain ⟨step,_,out⟩ := relax a b lo hi x prev low u hb state
  constructor
  · have pos : 0 ≤ b := by
      by_cases h : b < 0
      · have bad : 0 < (1+a)*(-b) := by apply OrderedRing.mul_pos <;> grind
        grind
      grind
    have h1 := OrderedRing.mul_nonneg hl (OrderedRing.mul_nonneg ha pos)
    have h2 := OrderedRing.mul_nonneg hh pos
    rw [show 1-a*b = b by grind]
    grind
  · rw [out]
    exact .relaxation u y x (2*y-x) a lo hi s hl hh hs scale (by grind) step

theorem resonantStep (a d g b x z u s : R) (h : History R)
    (hd : 0 < d) (hg : 0 ≤ g) (scale : 2*d*s = g)
    (hb : (1+d+a*a)*b = 1) (state : matchesR a d g b h x z) :
    let y := b*(x-a*z+d*u)
    Realized u (g*d*b) (history a d g b h) (PureSound.ResonantBoundary.storage s x z)
      (PureSound.ResonantBoundary.storage s (2*y-x) (z+2*a*y)) := by
  intro y
  obtain ⟨step,out,_⟩ := resonant a d g b x z u h hb state
  constructor
  · have sq : 0 ≤ a*a := by
      by_cases ha : 0 ≤ a
      · exact OrderedRing.mul_nonneg ha ha
      have hn : 0 ≤ (-a)*(-a) := by apply OrderedRing.mul_nonneg <;> grind
      grind
    have pos : 0 ≤ b := by
      by_cases h : b < 0
      · have bad : 0 < (1+d+a*a)*(-b) := by apply OrderedRing.mul_pos <;> grind
        grind
      grind
    exact OrderedRing.mul_nonneg (OrderedRing.mul_nonneg hg (by grind)) pos
  · rw [out]
    exact .resonance u y x z a d g s hd hg scale step

open PureSound.FullGrid PureSound.FDTDBoundary

def combined (branches : List J) (g : U z y x J R) : Gains z y x R :=
  fun f => sum branches fun j => g (f.1,j)

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem groupedGram (branches : List J) (g : U z y x J R) (e : R) (p : P z y x R) :
    gram (ports6 z y x branches) g e p = gram (six z y x) (combined branches g) e p := by
  funext i
  unfold gram plus
  rw [group]
  unfold lift pairing
  congr 1
  apply congrArg (sum _)
  funext f
  induction branches with
  | nil => simp [combined,sum]; grind
  | cons j js ih =>
    simp [combined,sum,sample] at *
    grind

theorem implicitStable (branches : List J) (p : Nat → P z y x R)
    (v : Nat → List R) (d : U z y x J R) (hist m S : Nat → U z y x J R)
    (a b c f h : R) (e : {r : R // 8*r = 1}) (n : Nat)
    (ha : a ≤ 0) (hb : b ≤ 0) (hc : c ≤ 0) (half : 2*h = 1)
    (hf : 0 < f) (strict : f < 1) (cfl : f*f = 784*(a*a+b*b+c*c))
    (velocity : ∀ i, v (i+1) = add (v i) (K a b c (p i)))
    (pressure : ∀ i, gram (six z y x)
        (combined branches (fun j => gain (weight a b c j) (d j) h)) e.val (p (i+1)) =
      fun t => p i t - divergence (z+6) (y+6) (x+6) a b c (v (i+1)) t -
        lift (ports6 z y x branches) (weight a b c) e.val
          (fun j => explicitPart (d j) h (sample e.val (p i) j) (hist i j)) t)
    (mid : ∀ i j, m i j = h*(sample e.val (p i) j + sample e.val (p (i+1)) j))
    (step : ∀ i j, Realized (m i j) (d j) (hist i j) (S i j) (S (i+1) j)) :
    let E := fun i => energy pp dot (K a b c) (p i) (v i) +
      total (ports6 z y x branches) (weight a b c) (S i)
    0 < 1-f ∧ (1-f)*(pp (p n) (p n) + dot (v n) (v n)) ≤ E n ∧ E n ≤ E 0 := by
  refine assembledStable branches p v (fun i j => d j*m i j + hist i j) m S
    a b c f e n ha hb hc hf strict cfl velocity ?_ ?_ (fun i j => (step i j).2)
  · intro i t
    have eq := pressure i
    rw [← groupedGram] at eq
    have point := congrFun eq t
    simp only [gram,plus] at point
    rw [unsplit _ _ _ _ _ _ _ _ _ (mid i)]
    grind
  · intro i j
    rw [mid]
    generalize sample e.val (p i) j + sample e.val (p (i+1)) j = t
    rw [show 2*(h*t) = 2*h*t by grind,half]
    grind

-- Nonnegative branch gains make the Python max(0, feedthrough) inactive.
theorem nonnegative (branches : List J) (k d : U z y x J R) (h : R)
    (hk : ∀ j, 0 ≤ k j) (hd : ∀ j, 0 ≤ d j) (hh : 0 ≤ h) (f) :
    0 ≤ combined branches (fun j => gain (k j) (d j) h) f := by
  induction branches with
  | nil => simp [combined,sum]; grind
  | cons j js ih =>
    have pos := OrderedRing.mul_nonneg
      (OrderedRing.mul_nonneg (hk (f.1,j)) (hd (f.1,j))) hh
    simp only [combined,gain,sum,List.map_cons,List.sum_cons] at *
    grind

-- The gain for each wall is constant across its tangential samples.
theorem pressureExists {F : Type} [Lean.Grind.Field F] [LE F] [LT F]
    [LawfulOrderLT F] [IsLinearOrder F] [OrderedRing F]
    (branches : List J) (k d : Axis → Bool → J → F) (h : F)
    (hk : ∀ a b j, 0 ≤ k a b j) (hd : ∀ a b j, 0 ≤ d a b j) (hh : 0 ≤ h)
    (rhs : P z y x F) :
    let g := fun a b => sum branches fun j => gain (k a b j) (d a b j) h
    ∃ solution, gram (six z y x) (PureSound.Eigenbasis.gains z y x g) (8:F)⁻¹ solution = rhs ∧
      ∀ p, gram (six z y x) (PureSound.Eigenbasis.gains z y x g) (8:F)⁻¹ p = rhs →
        p = solution := by
  intro g
  apply PureSound.Eigenbasis.uniquePressure g _ rhs
  intro a b
  unfold g
  induction branches with
  | nil => simp [sum]; grind
  | cons j js ih =>
    have pos := OrderedRing.mul_nonneg (OrderedRing.mul_nonneg (hk a b j) (hd a b j)) hh
    simp only [gain,sum,List.map_cons,List.sum_cons] at *
    grind

-- The direct-form recurrences alone determine a matching storage trajectory.
def oscillator (a d b : R) (u : Nat → R) : Nat → R × R
  | 0 => (0,0)
  | i+1 =>
    let (x,z) := oscillator a d b u i
    let y := b*(x-a*z+d*u i)
    (2*y-x,z+2*a*y)

theorem resonantRun (a d g b s : R) (u : Nat → R) (h : Nat → History R)
    (hd : 0 < d) (hg : 0 ≤ g) (scale : 2*d*s = g)
    (hb : (1+d+a*a)*b = 1) (init : h 0 = rest)
    (update : ∀ i, h (i+1) = push (h i) (u i) (g*d*b*u i + history a d g b (h i))) :
    let S := fun i => PureSound.ResonantBoundary.storage s
      (oscillator a d b u i).1 (oscillator a d b u i).2
    ∀ i, Realized (u i) (g*d*b) (history a d g b (h i)) (S i) (S (i+1)) := by
  have inv (i : Nat) : matchesR a d g b (h i)
      (oscillator a d b u i).1 (oscillator a d b u i).2 := by
    induction i with
    | zero => rw [init]; exact initialR a d g b
    | succ i ih =>
      rw [update]
      exact (resonant a d g b _ _ (u i) _ hb ih).2.2
  intro S i
  exact resonantStep a d g b _ _ (u i) s _ hd hg scale hb (inv i)

def relaxed (a b : R) (u : Nat → R) : Nat → R
  | 0 => 0
  | i+1 =>
    let x := relaxed a b u i
    2*(a*b*u i + b*x)-x

theorem relaxRun (a b lo hi s : R) (u prev low : Nat → R)
    (ha : 0 ≤ a) (hb : (1+a)*b = 1) (hl : 0 ≤ lo) (hh : 0 ≤ hi)
    (hs : 0 ≤ s) (scale : 2*a*s = lo+hi) (init : prev 0 = 0 ∧ low 0 = 0)
    (update : ∀ i, prev (i+1) = u i ∧
      low (i+1) = a*b*u i + memory a b (prev i) (low i)) :
    let S := fun i => s*relaxed a b u i*relaxed a b u i
    ∀ i, Realized (u i) (lo*(a*b)+hi*(1-a*b))
      ((lo-hi)*memory a b (prev i) (low i)) (S i) (S (i+1)) := by
  have inv (i : Nat) : memory a b (prev i) (low i) = b*relaxed a b u i := by
    induction i with
    | zero => rw [init.1,init.2]; exact initialL a b
    | succ i ih =>
      rw [(update i).1,(update i).2,relaxed,← ih]
      exact (relax a b lo hi _ _ _ (u i) hb ih).2.1
  intro S i
  unfold S
  simp only [relaxed, ← inv i]
  exact relaxStep a b lo hi _ _ _ (u i) s ha hb hl hh hs scale (inv i)

#print axioms resonantRun
#print axioms relaxRun
#print axioms initialL
#print axioms initialR
#print axioms relax
#print axioms resonant
#print axioms relaxStep
#print axioms resonantStep
#print axioms groupedGram
#print axioms pressureExists
#print axioms implicitStable
end PureSound.StateEquivalence
