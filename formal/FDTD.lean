import Std

/- Source-free staggered pressure / velocity update for one real mode.
   v is impedance-scaled and oriented so the coupling k is nonnegative.
   p is at integer time, v at the preceding half step. -/
namespace PureSound.FDTD
open Std Lean.Grind

variable {R : Type} [CommRing R]

def energy (k p v : R) := p*p + v*v + k*p*v

-- w is the extra pressure decrement during this step.
theorem work (k p v p' v' w : R) (velocity : v' = v + k*p)
    (pressure : p' = p - k*v' - w) :
    energy k p' v' + w*(p+p') = energy k p v := by
  unfold energy
  grind

theorem conserved (k p v : R) :
    energy k (p - k*(v+k*p)) (v+k*p) = energy k p v := by
  unfold energy
  grind

-- At the endpoint k=2, the mode starting at (1,0) grows linearly
-- in amplitude. The two-step map avoids alternating signs.
theorem critical_pair (n : R) :
    let p := 1 + 4*n
    let v := -(4*n)
    let v₁ := v + 2*p
    let p₁ := p - 2*v₁
    let v₂ := v₁ + 2*p₁
    let p₂ := p₁ - 2*v₂
    p₂ = 1 + 4*(n+1) ∧ v₂ = -(4*(n+1)) := by
  dsimp
  grind

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

private theorem square (x : R) : 0 ≤ x*x := by
  by_cases h : 0 ≤ x
  · exact OrderedRing.mul_nonneg h h
  have h' : 0 ≤ (-x)*(-x) := by apply OrderedRing.mul_nonneg <;> grind
  grind

theorem bounds (k p v : R) (hk : 0 ≤ k) :
    (2-k)*(p*p+v*v) ≤ 2*energy k p v ∧
    2*energy k p v ≤ (2+k)*(p*p+v*v) := by
  have plus := OrderedRing.mul_nonneg hk (square (p+v))
  have minus := OrderedRing.mul_nonneg hk (square (p-v))
  unfold energy
  grind

-- A collocated passive midpoint load removes energy. The explicit and
-- memory-bearing wall updates require their own work/storage estimates.
theorem dissipative (k p v p' v' w : R) (velocity : v' = v+k*p)
    (pressure : p' = p-k*v'-w) (passive : 0 ≤ w*(p+p')) :
    energy k p' v' ≤ energy k p v := by
  have h := work k p v p' v' w velocity pressure
  grind

theorem stability (k : R) (p v w : Nat → R) (hk : 0 ≤ k) (strict : k < 2)
    (velocity : ∀ i, v (i+1) = v i + k*p i)
    (pressure : ∀ i, p (i+1) = p i - k*v (i+1) - w i)
    (passive : ∀ i, 0 ≤ w i * (p i + p (i+1))) (n : Nat) :
    0 < 2-k ∧ (2-k)*(p n*p n + v n*v n) ≤ (2+k)*(p 0*p 0 + v 0*v 0) := by
  have decay : energy k (p n) (v n) ≤ energy k (p 0) (v 0) := by
    induction n with
    | zero => grind
    | succ i ih =>
      have step := dissipative k _ _ _ _ _ (velocity i) (pressure i) (passive i)
      grind
  have lower := (bounds k (p n) (v n) hk).1
  have upper := (bounds k (p 0) (v 0) hk).2
  grind

-- s = |sin(half phase)|. The fourth-order symbol has factor 1+s²/6.
-- Compare after multiplying by six to avoid rounded constants.
theorem fourth_symbol (s : R) (lo : 0 ≤ s) (hi : s ≤ 1) :
    0 ≤ s*(6+s*s) ∧ s*(6+s*s) ≤ 7 := by
  have h := OrderedRing.mul_nonneg lo (square s)
  have diff : 0 ≤ (1-s)*(7+s+s*s) := by
    have sq := square s
    apply OrderedRing.mul_nonneg <;> grind
  grind

-- x,y,z are dt*c times the absolute spatial symbols. X,Y,Z are
-- their upper bounds from the three actual (possibly unequal) spacings.
private theorem square_le (x X : R) (hx : 0 ≤ x) (h : x ≤ X) : x*x ≤ X*X := by
  have t : 0 ≤ (X-x)*(X+x) := by apply OrderedRing.mul_nonneg <;> grind
  grind

theorem cfl (x y z X Y Z k : R) (hx : 0 ≤ x) (hy : 0 ≤ y) (hz : 0 ≤ z)
    (bx : x ≤ X) (by' : y ≤ Y) (bz : z ≤ Z)
    (coupling : k*k = 4*(x*x+y*y+z*z))
    (limit : X*X+Y*Y+Z*Z < 1) : k < 2 := by
  have a := square_le x X hx bx
  have b := square_le y Y hy by'
  have c := square_le z Z hz bz
  by_cases h : k < 2
  · exact h
  have d := square_le 2 k (by grind) (by grind)
  grind

-- A memoryless explicit pressure load w = g*p needs a modified energy.
-- Four times the energy is a sum of squares under k² + 2g < 4.
def loaded (k g p v : R) := 4*energy k p v - 2*g*p*p

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem loaded_form (k g p v : R) :
    loaded k g p v = (2*v+k*p)^2 + (4-k*k-2*g)*p*p := by
  unfold loaded energy
  grind

theorem explicit_loss (k g p v p' v' : R) (hg : 0 ≤ g)
    (velocity : v' = v+k*p) (pressure : p' = p-k*v'-g*p) :
    loaded k g p' v' ≤ loaded k g p v := by
  have loss := OrderedRing.mul_nonneg hg (square (p+p'))
  have eq : loaded k g p' v' + 2*(g*((p+p')*(p+p'))) = loaded k g p v := by
    unfold loaded energy
    grind
  grind

-- Above the threshold remove the alternating sign: Pₙ = (-1)^n pₙ,
-- Vₙ = -(-1)^n vₙ. The cone 0 ≤ V ≤ P is invariant and P grows.
theorem supercritical (k p v : R) (hk : 2 < k) (hp : v ≤ p)
    (positive : 0 < p) :
    let nextV := k*p-v
    let nextP := k*nextV-p
    p < nextV ∧ nextV < nextP := by
  have a : 0 < (k-2)*p := by apply OrderedRing.mul_pos <;> grind
  have b : 0 < (k-2)*(k*p-v) := by apply OrderedRing.mul_pos <;> grind
  dsimp
  grind

end PureSound.FDTD

#print axioms PureSound.FDTD.conserved
#print axioms PureSound.FDTD.stability
#print axioms PureSound.FDTD.critical_pair
#print axioms PureSound.FDTD.fourth_symbol
#print axioms PureSound.FDTD.cfl
#print axioms PureSound.FDTD.loaded_form
#print axioms PureSound.FDTD.explicit_loss
#print axioms PureSound.FDTD.supercritical
