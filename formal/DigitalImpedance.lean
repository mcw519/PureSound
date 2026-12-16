import Impedance

namespace PureSound.DigitalImpedance
open Std Lean.Grind
variable {R : Type} [CommRing R]

-- z is the forward shift. Clear powers of z and the positive leading
-- denominator. a = omega / bilinear_rate, d = damping / bilinear_rate.
def norm (x y : R) := x*x+y*y

theorem relaxationTaps (a k b c : R) (rate : a*k = 1)
    (num : (1+k)*b = 1) (den : (1+k)*c = 1-k) :
    (1+a)*b = a ∧ (1+a)*c = a-1 := by
  have h : a*(1+k) = 1+a := by grind
  rw [← h]
  have hn := congrArg (a * ·) num
  have hd := congrArg (a * ·) den
  grind

theorem resonantTaps (K w damping peak a d : R)
    (freq : K*a = w) (loss : K*d = damping) :
    K*K + damping*K + w*w = K*K*(1+d+a*a) ∧
    -2*K*K+2*w*w = K*K*(2*(a*a-1)) ∧
    K*K - damping*K + w*w = K*K*(1-d+a*a) ∧
    peak*damping*K = K*K*(peak*d) := by
  rw [← freq,← loss]
  grind

-- Quadratic D(z) = (z-1)^2 + d(z²-1) + a²(z+1)^2.
def reD (a d x y : R) := (1+d+a*a)*(x*x-y*y)+2*(a*a-1)*x+(1-d+a*a)
def imD (a d x y : R) := (1+d+a*a)*(2*x*y)+2*(a*a-1)*y
def crossD (a d x y : R) := reD a d x y * (x*x-y*y-1) + imD a d x y * (2*x*y)

theorem dissipation (a d x y : R) :
    crossD a d x y =
      (norm x y-1)*(norm (x-1) y + a*a*norm (x+1) y) +
      d*norm (x*x-y*y-1) (2*x*y) := by
  unfold crossD reD imD norm
  grind

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

private theorem sq (x : R) : 0 ≤ x*x := by
  by_cases h : 0 ≤ x
  · exact OrderedRing.mul_nonneg h h
  have h' : 0 ≤ (-x)*(-x) := by apply OrderedRing.mul_nonneg <;> grind
  grind

private theorem positive (x : R) (h : x ≠ 0) : 0 < x*x := by
  by_cases hp : 0 < x
  · exact OrderedRing.mul_pos hp hp
  have hn : 0 < (-x)*(-x) := by apply OrderedRing.mul_pos <;> grind
  grind

private theorem nn (x y : R) : 0 ≤ norm x y := by
  unfold norm
  have := sq x
  have hy := sq y
  grind

private theorem definite (x y : R) (h : x ≠ 0 ∨ y ≠ 0) : 0 < norm x y := by
  unfold norm
  cases h with
  | inl hx => have := positive x hx; have hy := sq y; grind
  | inr hy => have := positive y hy; have hx := sq x; grind

theorem outside (a d x y : R) (hd : 0 < d) (hz : 1 ≤ norm x y) :
    0 ≤ crossD a d x y ∧ (crossD a d x y = 0 → x*x-y*y-1 = 0 ∧ 2*x*y = 0) := by
  rw [dissipation]
  have h1 := nn (x-1) y
  have h2 := OrderedRing.mul_nonneg (sq a) (nn (x+1) y)
  have h3 : 0 ≤ (norm x y-1)*(norm (x-1) y + a*a*norm (x+1) y) := by
    apply OrderedRing.mul_nonneg <;> grind
  have h4 := OrderedRing.mul_nonneg (le_of_lt hd) (nn (x*x-y*y-1) (2*x*y))
  constructor
  · grind
  intro h
  by_cases t : x*x-y*y-1 ≠ 0 ∨ 2*x*y ≠ 0
  · have := OrderedRing.mul_pos hd (definite _ _ t)
    grind
  grind

theorem resonantPoles (a d x y : R) (ha : 0 < a) (hd : 0 < d)
    (re : reD a d x y = 0) (im : imD a d x y = 0) : norm x y < 1 := by
  by_cases hz : 1 ≤ norm x y
  · have h := (outside a d x y hd hz).2 (by unfold crossD; rw [re,im]; grind)
    have h1 := sq y
    have h2 := sq x
    have hx : x ≠ 0 := by
      intro zero
      rw [zero] at h
      grind
    have hy : y = 0 := by
      by_cases t : y ≠ 0
      · have bad := OrderedRing.mul_pos (positive x hx) (positive y t)
        have eq := congrArg (fun u => u*u) h.2
        grind
      grind
    have ha2 := OrderedRing.mul_pos ha ha
    have hxx : x*x = 1 := by grind
    have casesX : x = 1 ∨ x = -1 := by
      by_cases hp : x-1 ≠ 0 ∧ x+1 ≠ 0
      · have bad := OrderedRing.mul_pos (positive _ hp.1) (positive _ hp.2)
        have eq := congrArg (fun t => t*t) hxx
        grind
      grind
    unfold reD at re
    rcases casesX with h | h <;> rw [h,hy] at re <;> grind
  grind

-- The low- and high-pass numerators are a(z+1) and z-1 respectively.
def lr (a x : R) := a*(x+1)+(x-1)
def li (a y : R) := a*y+y

theorem relaxationPoles (a x y : R) (ha : 0 < a)
    (re : lr a x = 0) (im : li a y = 0) : norm x y < 1 := by
  unfold lr at re
  unfold li at im
  have eq : (1+a)*(1+a)*(1-norm x y) = 4*a := by
    unfold norm
    have ex : (1+a)*x = 1-a := by grind
    have ey : (1+a)*y = 0 := by grind
    calc
      _ = (1+a)*(1+a) - ((1+a)*x)*((1+a)*x) - ((1+a)*y)*((1+a)*y) := by grind
      _ = _ := by rw [ex,ey]; grind
  by_cases h : 1 ≤ norm x y
  · have := OrderedRing.mul_nonneg (sq (1+a)) (show 0 ≤ norm x y-1 by grind)
    grind
  grind

-- A complex quotient (u+i v)/(r+i s) has real part p.
private theorem quotient (u v r s p q : R) (nz : r ≠ 0 ∨ s ≠ 0)
    (re : p*r-q*s = u) (im : p*s+q*r = v) (dot : 0 ≤ u*r+v*s) : 0 ≤ p := by
  by_cases h : p < 0
  · have bad := OrderedRing.mul_pos (show 0 < -p by grind) (definite _ _ nz)
    unfold norm at bad
    rw [← re,← im] at dot
    grind
  grind

theorem parallel (static : R) (branches : List R) (hs : 0 ≤ static)
    (valid : ∀ p ∈ branches, 0 ≤ p) : 0 ≤ static + branches.sum := by
  induction branches with
  | nil => simp; grind
  | cons p ps ih =>
    have tail := ih (fun x h => valid x (by simp [h]))
    have := valid p (by simp)
    rw [List.sum_cons]
    grind

theorem reflection (static : R) (branches : List R) (c b u v : R)
    (hs : 0 ≤ static) (valid : ∀ p ∈ branches, 0 ≤ p) (hc : 0 < c)
    (re : u*(c+(static+branches.sum))-v*b = c-(static+branches.sum))
    (im : v*(c+(static+branches.sum))+u*b = -b) :
    norm u v ≤ 1 ∧ c+(static+branches.sum) ≠ 0 := by
  have h := parallel static branches hs valid
  exact ⟨(PureSound.Impedance.passive c _ b u v hc h re im).1, by grind⟩

-- At a fixed z, a polynomial pair has numerator u+i v and denominator
-- r+i s. The dot product is the real admittance times denominator power.
structure Pair (R : Type) where
  u : R
  v : R
  r : R
  s : R

def Safe (p : Pair R) := 0 < norm p.r p.s ∧ 0 ≤ p.u*p.r+p.v*p.s

def combine (p q : Pair R) : Pair R :=
  ⟨p.u*q.r-p.v*q.s+q.u*p.r-q.v*p.s, p.u*q.s+p.v*q.r+q.u*p.s+q.v*p.r,
   p.r*q.r-p.s*q.s, p.r*q.s+p.s*q.r⟩

theorem parallelPolynomials (p q : Pair R) (hp : Safe p) (hq : Safe q) :
    Safe (combine p q) := by
  have den := OrderedRing.mul_pos hp.1 hq.1
  have l := OrderedRing.mul_nonneg hp.2 (le_of_lt hq.1)
  have r := OrderedRing.mul_nonneg hq.2 (le_of_lt hp.1)
  have eq : norm (combine p q).r (combine p q).s = norm p.r p.s * norm q.r q.s := by
    simp only [combine,norm]
    grind
  unfold Safe
  rw [eq]
  refine ⟨den, ?_⟩
  simp only [combine]
  unfold norm at l r
  grind

theorem cayley (p : Pair R) (c : R) (hp : Safe p) (hc : 0 < c) :
    0 < norm (c*p.r+p.u) (c*p.s+p.v) ∧
    norm (c*p.r-p.u) (c*p.s-p.v) ≤ norm (c*p.r+p.u) (c*p.s+p.v) := by
  have h := OrderedRing.mul_pos (OrderedRing.mul_pos hc hc) hp.1
  have mixed := OrderedRing.mul_nonneg (le_of_lt hc) hp.2
  have num := nn p.u p.v
  unfold norm at *
  grind

theorem resonantPair (a d g x y : R)
    (ha : 0 < a) (hd : 0 < d) (hg : 0 ≤ g) (hz : 1 ≤ norm x y) :
    Safe ⟨g*d*(x*x-y*y-1), g*d*(2*x*y), reD a d x y, imD a d x y⟩ := by
  constructor
  · apply definite
    have := resonantPoles a d x y ha hd
    simp only
    grind
  · have h := OrderedRing.mul_nonneg (OrderedRing.mul_nonneg hg (le_of_lt hd))
      (outside a d x y hd hz).1
    unfold crossD at h
    simp only
    grind

theorem relaxationPair (a lo hi x y : R)
    (ha : 0 < a) (hl : 0 ≤ lo) (hh : 0 ≤ hi) (hz : 1 ≤ norm x y) :
    Safe ⟨lo*a*(x+1)+hi*(x-1),lo*a*y+hi*y,lr a x,li a y⟩ := by
  refine ⟨definite _ _ ?_, ?_⟩
  · have := relaxationPoles a x y ha
    simp only
    grind
  simp only
  have low := OrderedRing.mul_nonneg (OrderedRing.mul_nonneg hl (sq a)) (nn (x+1) y)
  have high := OrderedRing.mul_nonneg hh (nn (x-1) y)
  have mixed := OrderedRing.mul_nonneg
    (OrderedRing.mul_nonneg (show 0 ≤ lo+hi by grind) (le_of_lt ha))
    (show 0 ≤ norm x y-1 by grind)
  unfold norm at low high mixed
  unfold lr li
  grind

theorem resonantPassive (a d g x y p q : R)
    (ha : 0 < a) (hd : 0 < d) (hg : 0 ≤ g) (hz : 1 ≤ norm x y)
    (re : p*reD a d x y-q*imD a d x y = g*d*(x*x-y*y-1))
    (im : p*imD a d x y+q*reD a d x y = g*d*(2*x*y)) : 0 ≤ p := by
  have h := resonantPair a d g x y ha hd hg hz
  apply quotient _ _ _ _ _ _ _ re im h.2
  have := resonantPoles a d x y ha hd
  grind

theorem relaxationPassive (a lo hi x y p q : R)
    (ha : 0 < a) (hl : 0 ≤ lo) (hh : 0 ≤ hi) (hz : 1 ≤ norm x y)
    (re : p*lr a x-q*li a y = lo*a*(x+1)+hi*(x-1))
    (im : p*li a y+q*lr a x = lo*a*y+hi*y) : 0 ≤ p := by
  have h := relaxationPair a lo hi x y ha hl hh hz
  apply quotient _ _ _ _ _ _ _ re im h.2
  have := relaxationPoles a x y ha
  grind

theorem staticPair (g : R) (hg : 0 ≤ g) : Safe ⟨g,0,1,0⟩ := by
  simp only [Safe,norm]
  grind

theorem rescalePair (p : Pair R) (k : R) (hk : k ≠ 0) (h : Safe p) :
    Safe ⟨k*p.u,k*p.v,k*p.r,k*p.s⟩ := by
  have den := OrderedRing.mul_pos (positive k hk) h.1
  have dot := OrderedRing.mul_nonneg (sq k) h.2
  unfold norm at den
  simp only [Safe,norm]
  grind

theorem assembled (g c : R) (branches : List (Pair R)) (hg : 0 ≤ g) (hc : 0 < c)
    (valid : ∀ p ∈ branches, Safe p) :
    let p := branches.foldl combine ⟨g,0,1,0⟩
    0 < norm (c*p.r+p.u) (c*p.s+p.v) ∧
    norm (c*p.r-p.u) (c*p.s-p.v) ≤ norm (c*p.r+p.u) (c*p.s+p.v) := by
  have loop (p : Pair R) (hp : Safe p) : Safe (branches.foldl combine p) := by
    induction branches generalizing p with
    | nil => exact hp
    | cons q qs ih =>
      exact ih (fun j h => valid j (by simp [h])) _
        (parallelPolynomials p q hp (valid q (by simp)))
  exact cayley _ c (loop _ (staticPair g hg)) hc

-- On the unit circle t = tan(theta/2). No division by z+1 at Nyquist.
section
omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem halfAngle (C S t : R) (unit : C*C+S*S = 1) (tanHalf : S = t*C) :
    let x := C*C-S*S
    let y := 2*S*C
    x-1 = -t*y ∧ y = t*(x+1) := by
  dsimp
  rw [tanHalf] at unit ⊢
  have h : C*C-(t*C)*(t*C)+1 = 2*C*C := by grind
  rw [h]
  grind

theorem relaxationWarp (a lo hi x y t : R) (re : x-1 = -t*y) (im : y = t*(x+1)) :
    lr a x = a*(x+1)-t*y ∧ li a y = a*y+t*(x+1) ∧
    lo*a*(x+1)+hi*(x-1) = lo*a*(x+1)-hi*t*y ∧
    lo*a*y+hi*y = lo*a*y+hi*t*(x+1) := by
  unfold lr li
  rw [re]
  grind

-- Both polynomials share the factor (z+1)^2 = r + i s.
theorem resonantWarp (a d x y t : R) (re : x-1 = -t*y) (im : y = t*(x+1)) :
    let r := (x+1)*(x+1)-y*y
    let s := 2*(x+1)*y
    reD a d x y = (a*a-t*t)*r - d*t*s ∧
    imD a d x y = (a*a-t*t)*s + d*t*r ∧
    x*x-y*y-1 = -t*s ∧ 2*x*y = t*r := by
  dsimp
  have h1 : x*x-y*y-1 = -t*(2*(x+1)*y) := by
    calc
      _ = (x-1)*(x+1)-y*y := by grind
      _ = _ := by rw [re,im]; grind
  have h2 : 2*x*y = t*((x+1)*(x+1)-y*y) := by
    calc
      _ = (x-1)*y + (x+1)*y := by grind
      _ = _ := by rw [re,im]; grind
  have h3 : (x-1)*(x-1)-y*y = -t*t*((x+1)*(x+1)-y*y) := by rw [re,im]; grind
  have h4 : 2*(x-1)*y = -t*t*(2*(x+1)*y) := by rw [re,im]; grind
  unfold reD imD
  refine ⟨?_,?_,h1,h2⟩
  · have := congrArg (d * ·) h1
    grind
  · have := congrArg (d * ·) h2
    grind

theorem prewarp (K omega a d peak x y : R) (inv : R)
    (rate : K = omega*inv) (recip : inv*a = 1)
    (re : x-1 = -a*y) (im : y = a*(x+1)) :
    K*a = omega ∧ peak*reD a d x y = peak*d*(x*x-y*y-1) ∧
      peak*imD a d x y = peak*d*(2*x*y) := by
  obtain ⟨r,s,u,v⟩ := resonantWarp a d x y a re im
  have freq : K*a = omega := by
    rw [rate, show omega*inv*a = omega*(inv*a) by grind, recip]
    grind
  refine ⟨freq, ?_, ?_⟩
  · rw [r,u]; grind
  · rw [s,v]; grind

theorem nyquist (a d : R) :
    reD a d (-1) 0 = 4 ∧ imD a d (-1) 0 = 0 ∧ lr a (-1) = -2 := by
  unfold reD imD lr
  grind
end

#print axioms relaxationTaps
#print axioms resonantTaps
#print axioms relaxationPoles
#print axioms resonantPoles
#print axioms relaxationPassive
#print axioms resonantPassive
#print axioms relaxationPair
#print axioms resonantPair
#print axioms rescalePair
#print axioms parallelPolynomials
#print axioms assembled
#print axioms cayley
#print axioms reflection
#print axioms halfAngle
#print axioms relaxationWarp
#print axioms resonantWarp
#print axioms prewarp
#print axioms nyquist
end PureSound.DigitalImpedance
