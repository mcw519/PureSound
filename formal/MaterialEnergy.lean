import Std

/- Exact arithmetic specification for SurfaceMaterial in scene/schema.py.
   Each interval of the union grid has one shared log-frequency weight.
   The two spectra need not have the same original frequency centers. -/
namespace PureSound.Material
open Std Lean.Grind

variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

def interpolate (x y w : R) : R := (1 - w) * x + w * y

-- The bound can include validate_energy's tolerance. Constant extensions
-- are covered by using identical left and right endpoint values.
theorem segment_budget (a₀ a₁ t₀ t₁ w bound : R)
    (left : a₀ + t₀ ≤ bound) (right : a₁ + t₁ ≤ bound)
    (lo : 0 ≤ w) (hi : w ≤ 1) :
    interpolate a₀ a₁ w + interpolate t₀ t₁ w ≤ bound := by
  unfold interpolate
  have h₀ : 0 ≤ (1 - w) * (bound - (a₀ + t₀)) := by
    apply OrderedRing.mul_nonneg <;> grind
  have h₁ : 0 ≤ w * (bound - (a₁ + t₁)) := by
    apply OrderedRing.mul_nonneg <;> grind
  grind

private theorem split_reflection (a t r s : R)
    (ha : 0 ≤ a) (ht : 0 ≤ t) (hr : 0 ≤ r) (hb : a + t + r = 1)
    (hs : 0 ≤ s) (hs' : s ≤ 1) :
    0 ≤ a ∧ 0 ≤ t ∧ 0 ≤ r - r * s ∧ 0 ≤ r * s ∧
      a + t + (r - r * s) + r * s = 1 := by
  have hd := OrderedRing.mul_nonneg hr hs
  have hsp : 0 ≤ r * (1 - s) := by
    apply OrderedRing.mul_nonneg <;> grind
  grind

-- energy_at caps transmission even for legacy materials whose raw loss
-- exceeds one. Specular energy is the remainder after diffuse scattering.
theorem partition [DecidableLE R] (a t s : R)
    (ha : 0 ≤ a) (ha' : a ≤ 1) (ht : 0 ≤ t)
    (hs : 0 ≤ s) (hs' : s ≤ 1) :
    let transmitted := if 1 - a ≤ t then 1 - a else t
    let reflected := if 0 ≤ 1 - a - transmitted then 1 - a - transmitted else 0
    let diffuse := reflected * s
    let specular := reflected - diffuse
    0 ≤ a ∧ 0 ≤ transmitted ∧ 0 ≤ specular ∧ 0 ≤ diffuse ∧
      a + transmitted + specular + diffuse = 1 := by
  intro transmitted reflected diffuse specular
  have ht' : 0 ≤ transmitted := by unfold transmitted; split <;> grind
  have hr : 0 ≤ reflected := by unfold reflected; split <;> grind
  have hb : a + transmitted + reflected = 1 := by
    unfold reflected transmitted
    split <;> split <;> grind
  exact split_reflection a transmitted reflected s ha ht' hr hb hs hs'

end PureSound.Material

#print axioms PureSound.Material.segment_budget
#print axioms PureSound.Material.partition
