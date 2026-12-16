import Std

namespace PureSound.Spatial
open Std Lean.Grind
variable {R : Type} [CommRing R]

-- Each listener rotation uses (c*x+s*y, c*y-s*x).
theorem plane (x y c s : R) (unit : c*c+s*s = 1) :
    (c*x+s*y)^2 + (c*y-s*x)^2 = x^2+y^2 := by
  have := congrArg (fun t => t*(x^2+y^2)) unit
  grind

theorem listener (x y z cy sy cp sp cr sr : R)
    (yaw : cy*cy+sy*sy = 1) (pitch : cp*cp+sp*sp = 1) (roll : cr*cr+sr*sr = 1) :
    let f := cy*x+sy*y
    let l := cy*y-sy*x
    let u := cp*z-sp*f
    (cr*l+sr*u)^2 + (cr*u-sr*l)^2 + (cp*f+sp*z)^2 = x^2+y^2+z^2 := by
  dsimp
  rw [plane _ _ _ _ roll]
  have := plane (cy*x+sy*y) z cp sp pitch
  have := plane x y cy sy yaw
  grind

-- ACN/SN3D demonstration decoder. The lateral component changes sign
-- under reflection in the median plane.
def ear (half w y : R) := half*(w+y)

theorem ears (half w y : R) (h : 2*half = 1) :
    ear half w y + ear half w (-y) = w ∧
    ear half w y - ear half w (-y) = y ∧
    ear half w (-(-y)) = ear half w y := by
  unfold ear
  have := congrArg (fun t => t*w) h
  have := congrArg (fun t => t*y) h
  grind

def tap (x : Nat → R) (h : Nat → R) (n j : Nat) :=
  if j ≤ n then h j * x (n-j) else 0

theorem causal (x h : Nat → R) (a d n : Nat)
    (input : ∀ i < a, x i = 0) (filter : ∀ i < d, h i = 0)
    (early : n < a+d) (js : List Nat) : (js.map (tap x h n)).sum = 0 := by
  induction js with
  | nil => simp
  | cons j js ih =>
    have hz : tap x h n j = 0 := by
      unfold tap
      split
      · by_cases hj : j < d
        · rw [filter j hj]; grind
        rw [input (n-j) (by omega)]
        grind
      · rfl
    simp [hz, ih] <;> grind

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

private theorem sq (x : R) : 0 ≤ x^2 := by
  by_cases h : 0 ≤ x
  · have := OrderedRing.mul_nonneg h h
    grind
  have hn : 0 ≤ -x := by grind
  have := OrderedRing.mul_nonneg hn hn
  grind

theorem projection (x y z a b c r : R) (unit : a^2+b^2+c^2 = 1)
    (radius : x^2+y^2+z^2 ≤ r^2) (hr : 0 ≤ r) :
    -r ≤ x*a+y*b+z*c ∧ x*a+y*b+z*c ≤ r := by
  let p := x*a+y*b+z*c
  have bound : p^2 ≤ r^2 := by
    have := sq (x*b-y*a)
    have := sq (x*c-z*a)
    have := sq (y*c-z*b)
    have := congrArg (fun t => t*(x^2+y^2+z^2)) unit
    unfold p
    grind
  change -r ≤ p ∧ p ≤ r
  constructor
  · by_cases h : -r ≤ p
    · exact h
    have := OrderedRing.mul_pos (show 0 < -p-r by grind) (show 0 < -p+r by grind)
    grind
  · by_cases h : p ≤ r
    · exact h
    have := OrderedRing.mul_pos (show 0 < p-r by grind) (show 0 < p+r by grind)
    grind

theorem delay (p r k : R) (lo : -r ≤ p) (hi : p ≤ r) (hk : 0 ≤ k) :
    0 ≤ (r+p)*k ∧ (r+p)*k ≤ 2*r*k := by
  have := OrderedRing.mul_nonneg (show 0 ≤ r+p by grind) hk
  have := OrderedRing.mul_nonneg (show 0 ≤ r-p by grind) hk
  grind

theorem pattern (a p : R) (ha : 0 ≤ a) (hb : a ≤ 1) (lo : -1 ≤ p) (hi : p ≤ 1) :
    -1 ≤ a+(1-a)*p ∧ a+(1-a)*p ≤ 1 := by
  have h : 0 ≤ 1-a := by grind
  have := OrderedRing.mul_nonneg h (show 0 ≤ 1+p by grind)
  have := OrderedRing.mul_nonneg h (show 0 ≤ 1-p by grind)
  grind

-- Common centroid and aperture terms cancel between two receivers.
theorem pairDelay (x y z u v w a b c center radius k d : R)
    (unit : a^2+b^2+c^2 = 1)
    (spacing : (x-u)^2+(y-v)^2+(z-w)^2 = d^2) (hd : 0 ≤ d) (hk : 0 ≤ k) :
    let delta := (radius+x*a+y*b+z*c-center)*k - (radius+u*a+v*b+w*c-center)*k
    (-d)*k ≤ delta ∧ delta ≤ d*k := by
  have h := projection (x-u) (y-v) (z-w) a b c d unit (by grind) hd
  have := delay _ d k h.1 h.2 hk
  grind

theorem earGain (half y : R) (h : 2*half = 1) (lo : -1 ≤ y) (hi : y ≤ 1) :
    0 ≤ ear half 1 y ∧ ear half 1 y ≤ 1 ∧
    0 ≤ ear half 1 (-y) ∧ ear half 1 (-y) ≤ 1 := by
  unfold ear
  have := congrArg (fun t => t*y) h
  grind

end PureSound.Spatial

#print axioms PureSound.Spatial.plane
#print axioms PureSound.Spatial.listener
#print axioms PureSound.Spatial.ears
#print axioms PureSound.Spatial.causal
#print axioms PureSound.Spatial.projection
#print axioms PureSound.Spatial.delay
#print axioms PureSound.Spatial.pattern
#print axioms PureSound.Spatial.pairDelay
#print axioms PureSound.Spatial.earGain
