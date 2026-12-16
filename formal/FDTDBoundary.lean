import Std

namespace PureSound.FDTDBoundary
open Std Lean.Grind

variable {R P V W : Type} [CommRing R]

-- K includes the minus sign and c dt. B stacks all six traces.
-- The two weak updates encode the transposes without choosing a grid size.
def energy (pp : P → P → R) (vv : V → V → R) (K : P → V) (p : P) (v : V) :=
  pp p p + vv v v + vv v (K p)

theorem balance (pp : P → P → R) (vv : V → V → R) (wall : W → W → R)
    (K : P → V) (B : P → W) (p q : P) (v u : V) (w : W)
    (ps : pp p q = pp q p) (vs : vv v u = vv u v)
    (velocity : ∀ t, vv u t = vv v t + vv t (K p))
    (pressure : ∀ t, pp q t = pp p t - vv u (K t) - wall w (B t)) :
    energy pp vv K q u + (wall w (B p) + wall w (B q)) =
      energy pp vv K p v := by
  have hv := velocity v
  have hu := velocity u
  have hp := pressure p
  have hq := pressure q
  clear velocity pressure
  unfold energy
  grind

-- Quadratic trace and its transpose lift, in units of 1/8.
theorem trace_lift (a b c w : R) :
    (15*a - 10*b + 3*c)*w = a*(15*w) + b*(-10*w) + c*(3*w) := by
  grind

-- Zero outer differences give the mirrored rows at either end.
theorem mirrored (a b c : R) :
    (26*(b-a) - (c-b)) = -26*a + 27*b - c := by grind

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

private theorem dissipation (g x : R) (hg : 0 ≤ g) : 0 ≤ g*(x*x) := by
  apply OrderedRing.mul_nonneg hg
  by_cases h : 0 ≤ x
  · exact OrderedRing.mul_nonneg h h
  have hn : 0 ≤ (-x)*(-x) := by apply OrderedRing.mul_nonneg <;> grind
  grind

theorem stencil_bound (l d r : R) :
    (26*d-l-r)*(26*d-l-r) ≤ 28*(26*d*d+l*l+r*r) := by
  have hl := dissipation 1 (d+l) (by grind)
  have hr := dissipation 1 (d+r) (by grind)
  have hd := dissipation 1 (l-r) (by grind)
  grind

-- Bilinear relaxation in midpoint state coordinates. u is face pressure,
-- y the low-pass output, u-y the high-pass output, s = (lo+hi)/(2*a).
theorem relaxation (u y x z a lo hi s : R)
    (hl : 0 ≤ lo) (hh : 0 ≤ hi) (scale : 2*a*s = lo+hi)
    (mid : x+z = 2*y) (step : z-x = 2*a*(u-y)) :
    s*z*z - s*x*x ≤ 2*u*(lo*y + hi*(u-y)) := by
  have h : s*z*z - s*x*x = 2*(lo+hi)*y*(u-y) := by
    calc
      _ = s*(z-x)*(x+z) := by grind
      _ = 2*(2*a*s)*y*(u-y) := by rw [step, mid]; grind
      _ = _ := by rw [scale]
  have := dissipation lo y hl
  have hd := dissipation hi (u-y) hh
  grind

-- kp2 = ‖Kp‖². The second hypothesis expands ‖Kp + 2 f v‖² ≥ 0.
theorem coercivity (p2 v2 kp2 cross f : R) (hf : 0 < f)
    (op : kp2 ≤ 4*f*f*p2)
    (square : 0 ≤ kp2 + 4*f*cross + 4*f*f*v2) :
    (1-f)*(p2+v2) ≤ p2+v2+cross := by
  by_cases h : p2+v2+cross < (1-f)*(p2+v2)
  · have bad : 0 < f*((1-f)*(p2+v2)-(p2+v2+cross)) := by
      apply OrderedRing.mul_pos <;> grind
    grind
  grind

-- E is staggered grid energy, S wall storage, N the squared grid norm.
theorem bounded (E S N work : Nat → R) (margin cap : R) (n : Nat)
    (positive : 0 < margin) (initial : E 0 + S 0 ≤ margin*cap)
    (coercive : ∀ i, margin*N i ≤ E i)
    (stored : ∀ i, 0 ≤ S i)
    (grid : ∀ i, E (i+1) + work i = E i)
    (passive : ∀ i, S (i+1) - S i ≤ work i) :
    N n ≤ cap := by
  have total (i : Nat) : E i + S i ≤ E 0 + S 0 := by
    induction i with
    | zero => exact le_refl _
    | succ j =>
      have hg := grid j
      have hp := passive j
      grind
  have := total n
  have hs := stored n
  have hc := coercive n
  by_cases h : cap < N n
  · have bad : 0 < margin*(N n-cap) := by apply OrderedRing.mul_pos <;> grind
    grind
  grind

#print axioms balance
#print axioms trace_lift
#print axioms mirrored
#print axioms stencil_bound
#print axioms relaxation
#print axioms coercivity
#print axioms bounded
end PureSound.FDTDBoundary
