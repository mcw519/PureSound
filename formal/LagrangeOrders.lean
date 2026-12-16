import Std

namespace PureSound.LagrangeOrders

-- Coefficients in ascending powers of the fractional delay t.
def plus (a b : List Int) := List.zipWith (· + ·) a b
def scale (k : Int) (p : List Int) := p.map (k * ·)
def factor (j : Int) (p : List Int) := plus (0::p) (scale (-j) (p ++ [0]))

-- For each node i, expand the numerator and compute the signed denominator
-- in the same order as causal_fractional_delay_kernel.
def basis (n i : Nat) : List Int × Int :=
  (List.range (n+1)).foldl (fun (p,d) j =>
    if j = i then (p,d) else (factor j p, d*((i:Int)-j))) ([1],1)

def check (n : Nat) : Bool :=
  let nodes := List.range (n+1)
  let common := (List.range n).foldl (fun (v : Int) (i : Nat) => v*((i:Int)+1)) 1
  let polys := nodes.map fun i => basis n i
  polys.all (fun (p,d) => p.length == n+1 && d != 0 && common % d == 0) &&
    nodes.all fun k =>
      let terms := polys.zipWith (fun (p,d) (i : Nat) => scale ((common/d)*(i:Int)^k) p) nodes
      let coeffs := terms.foldl plus (List.replicate (n+1) 0)
      coeffs == nodes.map (fun i => if i = k then common else 0)

set_option maxHeartbeats 3000000 in
theorem allOrders : (List.range 8).all (fun i => check (i+1)) = true := by
  decide +kernel

#print axioms allOrders
end PureSound.LagrangeOrders
