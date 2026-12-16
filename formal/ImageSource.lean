import Std

/- Rectangular room, exact arithmetic. Use local coordinates at a face:
   the first axis is normal, the other two are tangent to the face. -/
namespace PureSound.ImageSource
open Std Lean.Grind

variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

def normSq (x y z : R) := x*x + y*y + z*z

-- The image of the source across the plane x = p.
def mirror (p x : R) := 2*p - x

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem mirror_isometry (p x y : R) :
    mirror p (mirror p x) = x ∧ mirror p x - mirror p y = -(x-y) := by
  unfold mirror
  grind

-- Source and receiver are a,b inside the wall. A crossing of the ray
-- from -a to b is interior and unique.
theorem crossing (a b t : R) (ha : 0 < a) (hb : 0 < b)
    (hit : -a + t*(a+b) = 0) :
    0 < t ∧ t < 1 ∧ ∀ u, -a + u*(a+b) = 0 → u = t := by
  have pos : 0 < a+b := by grind
  have increasing : ∀ x y : R, x < y → x*(a+b) < y*(a+b) := by
    intro x y h
    have h' : 0 < (y-x)*(a+b) := by apply OrderedRing.mul_pos <;> grind
    grind
  refine ⟨?_, ?_, ?_⟩
  · by_cases h : 0 < t
    · exact h
    have bad : 0 ≤ (-t)*(a+b) := by apply OrderedRing.mul_nonneg <;> grind
    grind
  · by_cases h : t < 1
    · exact h
    have bad : 0 ≤ (t-1)*(a+b) := by apply OrderedRing.mul_nonneg <;> grind
    grind
  · intro u hu
    have h₁ := increasing t u
    have h₂ := increasing u t
    clear increasing
    by_cases h : t < u <;> by_cases h' : u < t <;> grind

-- Source (a,0,0), receiver (b,y,z), hit (0,t*y,t*z). Dividing the
-- two segment displacements by t and 1-t gives opposite normal velocities
-- and identical tangent velocities, with no division needed in the proof.
omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem specular (a b y z t : R) (hit : -a + t*(a+b) = 0) :
    -a = t * (-(a+b)) ∧ b = (1-t)*(a+b) ∧
    y-t*y = (1-t)*y ∧ z-t*z = (1-t)*z ∧
    normSq (-(a+b)) y z = normSq (a+b) y z := by
  unfold normSq
  grind

-- A non-grazing reflection adds 4ab to the squared direct distance.
theorem later (a b y z c direct reflected : R)
    (ha : 0 < a) (hb : 0 < b) (hc : 0 < c) (hd : 0 ≤ direct) (hr : 0 ≤ reflected)
    (directRay : (c*direct)^2 = normSq (b-a) y z)
    (imageRay : (c*reflected)^2 = normSq (a+b) y z) :
    direct < reflected := by
  unfold normSq at *
  have pos := OrderedRing.mul_pos ha hb
  have sum : 0 ≤ c * (direct + reflected) := by
    apply OrderedRing.mul_nonneg <;> grind
  by_cases h : direct < reflected
  · exact h
  have diff : 0 ≤ c * (direct - reflected) := by
    apply OrderedRing.mul_nonneg <;> grind
  have prod := OrderedRing.mul_nonneg diff sum
  have gap : c * (direct - reflected) * (c * (direct + reflected)) = -(4*(a*b)) := by
    grind
  grind

-- Between crossings each coordinate is either a translation or a mirror
-- of the unfolded ray. A ray interval of width w thus changes coordinate
-- by either w*v or -w*v, where v is the full ray displacement.
def AxisStep (delta w v : R) : Prop := delta = w*v ∨ delta = -(w*v)

-- For an even tile the origin is 2*k*L. For the adjacent odd tile it
-- is (2*k+1)*L. These are the two branches of the modulo-2L fold.
def foldCell (origin L x : R) (odd : Bool) :=
  if odd then L - (x - origin) else x - origin

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem image_roundtrip (k L s : R) :
    foldCell (2*k*L) L (2*k*L + s) false = s ∧
    foldCell ((2*k+1)*L) L (2*(k+1)*L - s) true = s := by
  unfold foldCell
  grind

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem adjacent_faces (o L : R) (odd : Bool) :
    foldCell o L (o+L) odd = foldCell (o+L) L (o+L) (!odd) ∧
    foldCell o L (o+L) odd = (if odd then 0 else L) := by
  cases odd <;> unfold foldCell <;> grind

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem folded_step (o L x v u t : R) (odd : Bool) :
    AxisStep (foldCell o L (x+t*v) odd - foldCell o L (x+u*v) odd) (t-u) v := by
  cases odd <;> unfold AxisStep foldCell <;> grind

private theorem scaled_length (x y z d w dx dy dz len : R)
    (ray : d*d = normSq x y z) (hd : 0 ≤ d) (hw : 0 ≤ w)
    (hx : AxisStep dx w x) (hy : AxisStep dy w y) (hz : AxisStep dz w z)
    (length : len*len = normSq dx dy dz) (hl : 0 ≤ len) :
    len = w*d := by
  have sq : len*len = (w*d)*(w*d) := by
    unfold AxisStep at hx hy hz
    unfold normSq at ray length
    grind
  have pos := OrderedRing.mul_nonneg hw hd
  have same : ∀ a b : R, 0 ≤ a → a < b → a*a < b*b := by
    intro a b ha lt
    have h : 0 < (b-a)*(b+a) := by apply OrderedRing.mul_pos <;> grind
    grind
  have h₁ := same len (w*d) hl
  have h₂ := same (w*d) len pos
  clear same
  by_cases h : len < w*d <;> by_cases h' : w*d < len <;> grind

-- A chain from ray parameter u to v with measured physical length len.
-- The recursive case records the actual displacement and norm of one leg.
inductive FoldedPath (x y z : R) : R → R → R → Prop where
  | stop (u : R) : FoldedPath x y z u u 0
  | leg {u t v dx dy dz len rest : R}
      (ordered : u ≤ t)
      (hx : AxisStep dx (t-u) x) (hy : AxisStep dy (t-u) y) (hz : AxisStep dz (t-u) z)
      (length : len*len = normSq dx dy dz) (hl : 0 ≤ len)
      (tail : FoldedPath x y z t v rest) :
      FoldedPath x y z u v (len + rest)

theorem path_length (x y z d u v len : R) (ray : d*d = normSq x y z)
    (hd : 0 ≤ d) (path : FoldedPath x y z u v len) :
    len = (v-u)*d := by
  induction path with
  | stop => grind
  | leg ordered hx hy hz length hl _ ih =>
    have h := scaled_length _ _ _ _ _ _ _ _ _ ray hd (by grind) hx hy hz length hl
    grind

theorem travel_time (x y z d len c delay : R) (ray : d*d = normSq x y z)
    (hd : 0 ≤ d) (path : FoldedPath x y z 0 1 len)
    (hc : 0 < c) (timing : c * delay = d) :
    len = d ∧ c * delay = len ∧ 0 ≤ delay := by
  have h := path_length _ _ _ _ _ _ _ ray hd path
  by_cases neg : delay < 0
  · have bad : 0 < c * (-delay) := by apply OrderedRing.mul_pos <;> grind
    grind
  grind

end PureSound.ImageSource

#print axioms PureSound.ImageSource.mirror_isometry
#print axioms PureSound.ImageSource.crossing
#print axioms PureSound.ImageSource.specular
#print axioms PureSound.ImageSource.later
#print axioms PureSound.ImageSource.travel_time
#print axioms PureSound.ImageSource.image_roundtrip
#print axioms PureSound.ImageSource.adjacent_faces
#print axioms PureSound.ImageSource.folded_step
