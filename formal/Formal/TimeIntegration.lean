/-!
# Exact Order Conditions for FERK4 and FE-LSRK54 Cubic Field Extrapolation

Matches `src/genejax/timestep/extrapolation.py` and `tests/test_lsrk54.py`:
- `FERK4_HALF_STEP_WEIGHTS = (-5/16, 21/16, -35/16, 35/16)` at nodes `t ∈ {-3, -2, -1, 0}`
- `FERK4_ENDPOINT_WEIGHTS  = (-1, 4, -6, 4)` at nodes `t ∈ {-3, -2, -1, 0}`
- `AB4_WEIGHTS             = (-9/24, 37/24, -59/24, 55/24)` for `∫_0^1 p(t) dt`
- `ck54FieldWeights6(c)`   = `6 * (-c(c+1)(c+2)/6, c(c+1)(c+3)/2, -c(c+2)(c+3)/2, (c+1)(c+2)(c+3)/6)`

Pure Lean 4 (`Init` only, zero `sorry`, zero external dependencies).
-/

namespace GeneJAX.Formal.TimeIntegration

/-- Cubic polynomial `p(t) = c0 + c1*t + c2*t^2 + c3*t^3`. -/
def evalCubic (c0 c1 c2 c3 t : Int) : Int :=
  c0 + c1 * t + c2 * t * t + c3 * t * t * t

/-- Scaled `16 * FERK4_HALF_STEP_WEIGHTS` applied to history at `(-3, -2, -1, 0)`. -/
def ferk4HalfScaled16 (vM3 vM2 vM1 v0 : Int) : Int :=
  (-5) * vM3 + 21 * vM2 + (-35) * vM1 + 35 * v0

/-- Exact `FERK4_ENDPOINT_WEIGHTS` applied to history at `(-3, -2, -1, 0)`. -/
def ferk4Endpoint (vM3 vM2 vM1 v0 : Int) : Int :=
  (-1) * vM3 + 4 * vM2 + (-6) * vM1 + 4 * v0

/-- Scaled `24 * AB4_WEIGHTS` applied to history at `(-3, -2, -1, 0)`. -/
def ab4Scaled24 (vM3 vM2 vM1 v0 : Int) : Int :=
  (-9) * vM3 + 37 * vM2 + (-59) * vM1 + 55 * v0

/-- Exact 4th-order (cubic) reproduction at `t = 1/2`:
    `8 * (16 * p_hat(1/2)) = 128 * p(1/2) = 128*c0 + 64*c1 + 32*c2 + 16*c3`. -/
theorem ferk4_half_cubic_exact (c0 c1 c2 c3 : Int) :
    8 * ferk4HalfScaled16
      (evalCubic c0 c1 c2 c3 (-3))
      (evalCubic c0 c1 c2 c3 (-2))
      (evalCubic c0 c1 c2 c3 (-1))
      (evalCubic c0 c1 c2 c3 0)
    = 128 * c0 + 64 * c1 + 32 * c2 + 16 * c3 := by
  unfold ferk4HalfScaled16 evalCubic
  omega

/-- Exact 4th-order (cubic) reproduction at endpoint `t = 1`: `p_hat(1) = p(1)`. -/
theorem ferk4_endpoint_cubic_exact (c0 c1 c2 c3 : Int) :
    ferk4Endpoint
      (evalCubic c0 c1 c2 c3 (-3))
      (evalCubic c0 c1 c2 c3 (-2))
      (evalCubic c0 c1 c2 c3 (-1))
      (evalCubic c0 c1 c2 c3 0)
    = evalCubic c0 c1 c2 c3 1 := by
  unfold ferk4Endpoint evalCubic
  omega

/-- Exact 4th-order Adams--Bashforth quadrature identity for hybrid FE-LSRK54 stability:
    `24 * ∫_0^1 (c0 + c1*t + c2*t^2 + c3*t^3) dt = 24*c0 + 12*c1 + 8*c2 + 6*c3`. -/
theorem ab4_quadrature_cubic_exact (c0 c1 c2 c3 : Int) :
    ab4Scaled24
      (evalCubic c0 c1 c2 c3 (-3))
      (evalCubic c0 c1 c2 c3 (-2))
      (evalCubic c0 c1 c2 c3 (-1))
      (evalCubic c0 c1 c2 c3 0)
    = 24 * c0 + 12 * c1 + 8 * c2 + 6 * c3 := by
  unfold ab4Scaled24 evalCubic
  omega

/-- Scaled `6 * ck54_field_weights(c)` at integer stage coordinate `c`. -/
def ck54WeightsScaled6 (c : Int) : Int × Int × Int × Int :=
  ( -(c * (c + 1) * (c + 2)),
    3 * (c * (c + 1) * (c + 3)),
    -(3 * (c * (c + 2) * (c + 3))),
    (c + 1) * (c + 2) * (c + 3) )

/-- Lagrange interpolation Kronecker-delta property at all 4 history nodes `{-3, -2, -1, 0}`
    and consistency with `FERK4_ENDPOINT_WEIGHTS` at `c = 1`. -/
theorem ck54_weights_lagrange_nodes :
    ck54WeightsScaled6 (-3) = (6, 0, 0, 0) ∧
    ck54WeightsScaled6 (-2) = (0, 6, 0, 0) ∧
    ck54WeightsScaled6 (-1) = (0, 0, 6, 0) ∧
    ck54WeightsScaled6 0    = (0, 0, 0, 6) ∧
    ck54WeightsScaled6 1    = (-6, 24, -36, 24) := by
  decide

/-- Exact rational scaling check: at `c = 1/2` (numerator 1, denom 2 → scale by `6 * 8 = 48`),
    `ck54_field_weights(1/2)` matches `FERK4_HALF_STEP_WEIGHTS = (-5/16, 21/16, -35/16, 35/16)`. -/
def ck54WeightsAtHalfScaled48 : Int × Int × Int × Int :=
  ( -(1 * 3 * 5),
    3 * (1 * 3 * 7),
    -(3 * (1 * 5 * 7)),
    3 * 5 * 7 )

theorem ck54_half_matches_ferk4_half :
    ck54WeightsAtHalfScaled48 = (3 * (-5), 3 * 21, 3 * (-35), 3 * 35) := by
  decide

end GeneJAX.Formal.TimeIntegration
