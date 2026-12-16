import Std

namespace PureSound.Modal
open Std Lean.Grind
variable {R : Type} [CommRing R]

-- x,y,z are n_j/L_j. The separated cosine factors have second
-- derivatives -(pi*x)^2 times their respective values.
def k2 (x y z : R) := x*x+y*y+z*z

theorem rigidFrequency (pi c x y z root f u v w : R)
    (radical : root*root = k2 x y z) (hz : 2*f = c*root) :
    let lap := -(pi*x)*(pi*x)*u*v*w - (pi*y)*(pi*y)*u*v*w - (pi*z)*(pi*z)*u*v*w
    4*f*f = c*c*k2 x y z ∧
    c*c*lap + (2*pi*f)*(2*pi*f)*(u*v*w) = 0 := by
  have h : 4*f*f = c*c*k2 x y z := by
    calc
      _ = (2*f)*(2*f) := by grind
      _ = c*c*(root*root) := by rw [hz]; grind
      _ = _ := by rw [radical]
  refine ⟨h, ?_⟩
  dsimp
  have eq := congrArg (fun a => a*(pi*pi*u*v*w)) h
  unfold k2 at eq
  grind

-- The integral and the midpoint quadrature are distinct. Here sumN
-- is the discrete sum of samples at the N cell centers.
def sumN (f : Nat → R) : Nat → R
  | 0 => 0
  | n+1 => sumN f n + f n

def count (n : Nat) : R := sumN (fun _ => 1) n

theorem telescope (n : Nat) (f g : Nat → R) (a : R)
    (step : ∀ i < n, g (i+1)-g i = a*f i) :
    a * sumN f n = g n - g 0 := by
  induction n with
  | zero => simp [sumN]; grind
  | succ n ih =>
    have h := ih (fun i hi => step i (by omega))
    have last := step n (by omega)
    rw [sumN]
    grind

-- For k in 1..2N-1 take a = 2 sin(k pi/(2N)),
-- g(i) = sin(i k pi/N), f(i) = cos((i+1/2) k pi/N).
def Harmonic (n : Nat) (f : Nat → R) : Prop :=
  ∃ a b : R, ∃ g : Nat → R, b*a = 1 ∧ g n = g 0 ∧
    ∀ i < n, g (i+1)-g i = a*f i

theorem zeroMean (n : Nat) (f : Nat → R) (h : Harmonic n f) : sumN f n = 0 := by
  obtain ⟨a,b,g,inv,edge,step⟩ := h
  have eq := telescope n f g a step
  rw [edge] at eq
  calc
    _ = (b*a)*sumN f n := by rw [inv]; grind
    _ = b*(a*sumN f n) := by grind
    _ = 0 := by rw [eq]; grind

def dot (n : Nat) (u v : Nat → R) := sumN (fun i => u i*v i) n

theorem productSum (n : Nat) (u v diff add : Nat → R)
    (product : ∀ i < n, 2*u i*v i = diff i+add i) :
    2*dot n u v = sumN diff n + sumN add n := by
  unfold dot
  induction n with
  | zero => simp [sumN]; grind
  | succ n ih =>
    have h := ih (fun i hi => product i (by omega))
    have last := product n (by omega)
    simp only [sumN]
    grind

theorem orthogonal (n : Nat) (u v diff add : Nat → R)
    (product : ∀ i < n, 2*u i*v i = diff i+add i)
    (hd : Harmonic n diff) (ha : Harmonic n add) (half : R) (h : half*2 = 1) :
    dot n u v = 0 := by
  have eq := productSum n u v diff add product
  rw [zeroMean n diff hd,zeroMean n add ha] at eq
  calc
    _ = (half*2)*dot n u v := by rw [h]; grind
    _ = half*(2*dot n u v) := by grind
    _ = 0 := by rw [eq]; grind

theorem mass (n : Nat) (u twice : Nat → R)
    (product : ∀ i < n, 2*u i*u i = 1+twice i) (ht : Harmonic n twice) :
    2*dot n u u = count n := by
  have eq := productSum n u u (fun _ => 1) twice product
  rw [zeroMean n twice ht] at eq
  unfold count
  grind

theorem dc (n : Nat) : dot n (fun _ => (1:R)) (fun _ => 1) = count n := by
  unfold dot count
  rw [show (fun _ : Nat => (1:R)*1) = (fun _ => 1) by funext; grind]

theorem separable (n : Nat) (u v : Nat → R) (k : R) :
    sumN (fun i => u i*v i*k) n = dot n u v*k := by
  unfold dot
  induction n <;> simp [sumN] at * <;> grind

theorem tensor (nx ny nz : Nat) (u v w a b c : Nat → R) :
    sumN (fun i => u i*a i*sumN (fun j => v j*b j*
      sumN (fun k => w k*c k) nz) ny) nx =
      dot nx u a * (dot ny v b * dot nz w c) := by
  simp only [separable]
  rfl

-- v2 injects 8 Nx Ny Nz / volume and reads h_j / N_j on each
-- axis (h_j = 1/2 at index zero, 1 elsewhere).
theorem coupling (V scale nx ny nz rx ry rz hx hy hz src mic : R)
    (volume : V*scale = 8*nx*ny*nz)
    (x : nx*rx = hx) (y : ny*ry = hy) (z : nz*rz = hz) :
    V*scale*rx*ry*rz*src*mic = (2*hx)*(2*hy)*(2*hz)*mic*src := by
  rw [volume,← x,← y,← z]
  grind

-- e is squared phase-space amplitude of a single homogeneous mode.
def e (r c x y : R) := x*x - 2*r*c*x*y + r*r*y*y
def next (r c x y : R) := 2*r*c*x - r*r*y

theorem decay (r c x y : R) : e r c (next r c x y) x = r*r*e r c x y := by
  unfold e next
  grind

theorem trajectory (r c : R) (u : Nat → R)
    (step : ∀ i, u (i+2) = next r c (u (i+1)) (u i)) (n : Nat) :
    e r c (u (n+1)) (u n) = (r*r)^n*e r c (u 1) (u 0) := by
  induction n with
  | zero => grind
  | succ n ih =>
    rw [step n,decay,ih,Semiring.pow_succ]
    grind

-- A mode index k uses cos(k*pi*(i+1/2)/N). Supply the sine addition
-- formulas at its two cell edges and the nonzero half-step reciprocal.
theorem harmonicEdges (n : Nat) (f mid edge : Nat → R) (s c inv : R)
    (cancel : inv*(2*s) = 1) (ends : edge n = edge 0)
    (right : ∀ i < n, edge (i+1) = mid i*c+f i*s)
    (left : ∀ i < n, edge i = mid i*c-f i*s) : Harmonic n f := by
  refine ⟨2*s,inv,edge,cancel,ends,?_⟩
  intro i hi
  rw [right i hi,left i hi]
  grind

-- Only harmonics below 2N are required, avoiding the alias at 2N.
theorem cosineGram (n i j : Nat) (u : Nat → Nat → R) (half : R)
    (h : half*2 = 1) (hi : i < n) (hj : j < n)
    (constant : u 0 = fun _ => 1)
    (harm : ∀ k, 0 < k → k < 2*n → Harmonic n (u k))
    (prod : ∀ t < n, 2*u i t*u j t = u (i-j+(j-i)) t + u (i+j) t) :
    dot n (u i) (u j) = if i = j then
      (if i = 0 then count n else half*count n) else 0 := by
  split
  · subst j
    split
    · subst i
      rw [constant,dc]
    · have eq := productSum n _ _ _ _ prod
      rw [show i-i+(i-i) = 0 by omega,constant,zeroMean _ _ (harm (i+i) (by omega) (by omega))] at eq
      unfold count
      calc
        _ = (half*2)*dot n (u i) (u i) := by rw [h]; grind
        _ = half*(2*dot n (u i) (u i)) := by grind
        _ = _ := by rw [eq]; grind
  · exact orthogonal n _ _ _ _ prod (harm _ (by omega) (by omega))
      (harm _ (by omega) (by omega)) half h

-- Each entry already includes its modal coefficient. Distinct modes
-- can have identical frequencies without losing spatial orthogonality.
def fieldSum (xs : List (Nat → R)) (i : Nat) := (xs.map fun f => f i).sum

theorem dotCons (n : Nat) (u v : Nat → R) (vs : List (Nat → R)) :
    dot n u (fieldSum (v::vs)) = dot n u v + dot n u (fieldSum vs) := by
  unfold dot fieldSum
  induction n <;> simp [sumN] at * <;> grind

theorem parsevalTail (n : Nat) (tail : List (Nat → R))
    (orth : tail.Pairwise (fun u v => dot n u v = 0)) :
    dot n (fieldSum tail) (fieldSum tail) = (tail.map fun v => dot n v v).sum := by
  have zero (u : Nat → R) : dot n u (fieldSum []) = 0 := by
    clear orth
    unfold dot fieldSum
    induction n <;> simp [sumN] at * <;> grind
  have sym (u v : Nat → R) : dot n u v = dot n v u := by
    clear orth zero
    unfold dot
    induction n <;> simp [sumN] at * <;> grind
  have cancel (u : Nat → R) (vs : List (Nat → R))
      (h : ∀ v ∈ vs, dot n u v = 0) : dot n u (fieldSum vs) = 0 := by
    induction vs with
    | nil => exact zero _
    | cons v vs ih =>
      rw [dotCons,h v (by simp),ih (fun w hw => h w (by simp [hw]))]
      grind
  induction tail with
  | nil => exact zero _
  | cons u us ih =>
    obtain ⟨first,rest⟩ := List.pairwise_cons.mp orth
    rw [dotCons,sym _ u,dotCons,sym (fieldSum (u::us)) (fieldSum us),dotCons,
      sym (fieldSum us) u,cancel _ _ first,ih rest,List.map_cons,List.sum_cons]
    grind

-- Scaled sine samples: omega_d u[n] = r^n sin(n theta).
-- The sine addition law supplies the two-step identity.
theorem impulse (r c omega : R) (s u : Nat → R)
    (zero : s 0 = 0) (init : u 0 = 0) (gain : omega*u 1 = r*s 1)
    (angle : ∀ n, s (n+2) = 2*c*s (n+1) - s n)
    (step : ∀ n, u (n+2) = next r c (u (n+1)) (u n)) (n : Nat) :
    omega*u n = r^n*s n := by
  have pair (i : Nat) : omega*u i = r^i*s i ∧ omega*u (i+1) = r^(i+1)*s (i+1) := by
    induction i with
    | zero => simp only [init,zero]; grind
    | succ i ih =>
      refine ⟨ih.2, ?_⟩
      rw [step i,angle i]
      unfold next
      calc
        _ = 2*r*c*(omega*u (i+1)) - r*r*(omega*u i) := by grind
        _ = _ := by rw [ih.1,ih.2,Semiring.pow_succ r (i+1),Semiring.pow_succ r i]; grind
  exact (pair n).1

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

private theorem sq (x : R) : 0 ≤ x*x := by
  by_cases h : 0 ≤ x
  · exact OrderedRing.mul_nonneg h h
  have h' : 0 ≤ (-x)*(-x) := by apply OrderedRing.mul_nonneg <;> grind
  grind

theorem energyBound (r c s x y : R) (unit : c*c+s*s = 1) (radius : r*r ≤ 1) :
    (s*x)*(s*x) ≤ e r c x y ∧ e r c (next r c x y) x ≤ e r c x y := by
  have id : e r c x y = (s*x)*(s*x)+(c*x-r*y)*(c*x-r*y) := by
    have h := congrArg (fun a => a*(x*x)) unit
    unfold e
    grind
  have hx := sq (s*x)
  have hv := sq (c*x-r*y)
  have pos : 0 ≤ e r c x y := by grind
  have slack := OrderedRing.mul_nonneg pos (show 0 ≤ 1-r*r by grind)
  rw [decay]
  grind

-- Gamma is capped at 0.95 omega, so omega_d² stays positive.
theorem underdamped (omega gamma : R) (hw : 0 < omega) (hg : 0 ≤ gamma)
    (cap : 20*gamma ≤ 19*omega) : 0 < omega*omega-gamma*gamma := by
  have := OrderedRing.mul_pos (show 0 < omega-gamma by grind)
    (show 0 < omega+gamma by grind)
  grind

-- Finite candidate list in frequency order. Each pair contains a signed
-- sample contribution and an upper bound on its absolute value.
def bounded (p : R × R) := -p.2 ≤ p.1 ∧ p.1 ≤ p.2

theorem truncation (xs : List (R × R)) (n : Nat) (valid : ∀ p ∈ xs, bounded p) :
    let err := (xs.map Prod.fst).sum - ((xs.take n).map Prod.fst).sum
    let tail := ((xs.drop n).map Prod.snd).sum
    (-tail) ≤ err ∧ err ≤ tail := by
  induction xs generalizing n with
  | nil => simp; grind
  | cons x xs ih =>
    have head := valid x (by simp)
    unfold bounded at head
    have rest := fun k => ih k (fun p h => valid p (by simp [h]))
    cases n with
    | zero =>
      have := rest 0
      simp at this ⊢
      grind
    | succ n =>
      have := rest n
      simp at this ⊢
      grind

-- No component of a retained mode can exceed the radial cutoff.
theorem axisLimit (x y z limit : R) (pos : 0 ≤ limit)
    (ball : k2 x y z ≤ limit*limit) : x ≤ limit := by
  unfold k2 at ball
  have hy := sq y
  have hz := sq z
  by_cases h : limit < x
  · have := OrderedRing.mul_pos (show 0 < x-limit by grind) (show 0 < x+limit by grind)
    grind
  grind

-- Bound a damped sine sample by its unsigned modal amplitude times
-- a nonnegative envelope. This supplies the premise of truncation.
theorem sampleBound (amp magnitude decayFactor sine : R)
    (a : -magnitude ≤ amp) (b : amp ≤ magnitude) (d : 0 ≤ decayFactor)
    (l : -1 ≤ sine) (u : sine ≤ 1) :
    bounded (amp*decayFactor*sine,magnitude*decayFactor) := by
  have ha := OrderedRing.mul_nonneg d (show 0 ≤ magnitude+amp by grind)
  have hb := OrderedRing.mul_nonneg d (show 0 ≤ magnitude-amp by grind)
  simp only [bounded]
  by_cases h : 0 ≤ amp*decayFactor
  · have h1 := OrderedRing.mul_nonneg h (show 0 ≤ 1-sine by grind)
    have h2 := OrderedRing.mul_nonneg h (show 0 ≤ 1+sine by grind)
    grind
  have neg : 0 ≤ -(amp*decayFactor) := by grind
  have h1 := OrderedRing.mul_nonneg neg (show 0 ≤ 1-sine by grind)
  have h2 := OrderedRing.mul_nonneg neg (show 0 ≤ 1+sine by grind)
  grind

#print axioms rigidFrequency
#print axioms axisLimit
#print axioms orthogonal
#print axioms mass
#print axioms harmonicEdges
#print axioms cosineGram
#print axioms parsevalTail
#print axioms tensor
#print axioms coupling
#print axioms impulse
#print axioms trajectory
#print axioms energyBound
#print axioms underdamped
#print axioms sampleBound
#print axioms truncation
end PureSound.Modal
