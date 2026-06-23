# Field Solver Acceleration Notes

Date: 2026-06-23

This note records the current exploration around reducing the cost of field
solves in `genejax_refactor`. It is intended as a handoff note so the same line
of work can continue on another machine.

## Objective

The original motivation is to reduce the fraction of runtime spent in the field
solver during RK stages. The preferred replacement should be GPU-friendly and
theoretically defensible. In particular:

- Keep RK4 accuracy and stability. Do not silently downgrade to low-order time
  integration.
- Avoid returning to a full multigrid solve at every RK stage as the only
  reliable path.
- Prefer batched matvecs, small dense solves, and fixed-depth iterations over
  irregular multigrid iteration.
- Treat the field solve approximation as an inexact RK function evaluation, with
  residual/error diagnostics that can become a usable tolerance rule.

## Current Code State

Relevant files:

- `tools/probe_rk438_field_extrapolation.py`
  - Main diagnostic script for RK4 3/8 stage field extrapolation and approximate
    Ampere solves.
  - It does not feed approximate fields back into the timestep unless explicitly
    wired elsewhere. Most results below are shadow diagnostics against direct
    solves.
- `refactor/src/genejax_refactor/field_solver/predictor.py`
  - Low-rank recycled initial guess predictor infrastructure.
  - Production default is off.
- `refactor/src/genejax_refactor/timestep/sectioned_runner.py`
  - Can use field recycle predictor in the sectioned GMG RK path.
- `refactor/src/genejax_refactor/workflows/request.py`
  - Has recycle-rank request fields. Defaults are zero/off.
- `refactor/src/genejax_refactor/field_solver/gmg/solver.py`
  - Default iterative tolerance was relaxed to `1e-8`.

Use this environment for local CPU diagnostics:

```bash
env PYTHONPATH=refactor/src JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 \
  python tools/probe_rk438_field_extrapolation.py ...
```

Most recent diagnostics used:

```text
params:      case/genejax_tcv_gmg_3layer/params_in.txt
mesh:        case/genejax_tcv_gmg_3layer/mesh.nc
equilibrium: case/genejax_tcv_gmg_3layer/TCV-X21.nc
time scheme: direct RK4 3/8 reference
dt:          4e-4
steps:       5 for diagnostics
```

## What We Tried

### Endpoint/Galerkin Field Reconstruction

We tested endpoint-history, cubic extrapolation, Galerkin correction, PECE
endpoint anchoring, damped extrapolation, and variants that only apply Galerkin
to selected field channels.

Main observation:

- Pure reconstruction can look plausible in simplified 1d1v tests, but in
  `genejax` it became unstable when fed back.
- The problematic level is the field/kinetic coupling, not just interpolation
  error. RK4 solves fields from the actual stage state; reconstruction changes
  the stage force evaluation in a way that can amplify Maxwell/Ampere/Ohm
  feedback.
- Ampere is the safest channel to isolate because it is closest to a weighted
  Poisson problem. Maxwell/Ampere projection still showed instability when
  directly fed back.

Practical conclusion:

- Do not pursue pure field reconstruction as the main solver replacement.
- If reconstruction is used, it should be part of a residual-controlled solver
  step, not accepted as a field value by itself.

### Loosen Field Solver Tolerance

The default GMG tolerance was moved to `1e-8`. This is theoretically consistent
with inexact RK thinking, but it is not enough for a large speedup.

Observation:

- Relaxing tolerance from machine precision to `1e-8` does not reduce iteration
  count enough to get the desired factor.
- This is useful as a default engineering cleanup, but not the main acceleration
  path.

### Low-Rank Recycled Initial Guess

We implemented a recycled predictor using recent solved correction vectors.
The idea was to project the current residual into a low-dimensional history
space and use the result as a better initial guess.

Diagnostic results were promising for some channels:

- Ohm-law diagnostic, 5 steps:
  - rank 3: iterations `38 -> 26`
  - rank 4: iterations `38 -> 24`
  - rank 8: iterations `38 -> 23`

But production feedback was not reliable:

- Baseline rank `0/0/0`, GMG RK 10 steps:
  - about `34.29s`
  - `all_finite=true`
- Ohm-only rank 4:
  - finite, but slower in that run
- qn+Ampere rank 4:
  - `all_finite=false`
- Ampere-only rank 4:
  - `all_finite=false`

Practical conclusion:

- Low-rank projection is useful as a solver component, but unsafe as a naked
  field replacement.
- It should be combined with residual checks and smoothing.

## Ampere Polynomial Smoother Diagnostics

We added Ampere-only polynomial diagnostics in
`tools/probe_rk438_field_extrapolation.py`.

Useful flags:

```text
--probe-ampere-polynomial
--polynomial-method jacobi|chebyshev
--polynomial-spectrum gershgorin|ritz|both
--polynomial-steps ...
--polynomial-damping ...
--polynomial-lambda-min-fraction ...
--polynomial-ritz-dim ...
--polynomial-deflate-rank ...
```

The Ampere diagnostic constructs the exact Ampere operator/RHS for each direct
RK4 3/8 stage, starts from `previous_field_guess.apar`, applies the approximate
method, and compares against the direct Ampere solution. It does not feed the
approximation back into the timestep.

### Pure Jacobi/Chebyshev

On 5 RK steps, 20 stages:

| method | matvecs | mean max residual | mean `apar` rel L2 | max `apar` rel L2 |
|---|---:|---:|---:|---:|
| Jacobi | 1 | `5.14e-2` | `3.14e-2` | `7.90e-2` |
| Jacobi | 8 | `1.29e-2` | `2.97e-2` | `7.53e-2` |
| Jacobi | 16 | `9.93e-3` | `2.81e-2` | `7.16e-2` |
| Jacobi | 32 | `7.74e-3` | `2.55e-2` | `6.51e-2` |
| Chebyshev | 8 | `2.51e-2` | `1.93e-2` | `4.91e-2` |
| Chebyshev | 16 | `6.15e-3` | `1.16e-2` | `2.97e-2` |
| Chebyshev | 32 | `1.04e-3` | `5.15e-3` | `1.32e-2` |

Conclusion:

- Pure Jacobi is too slow.
- Pure Chebyshev is better but still needs around 32 matvecs for a good residual.
- This means the error has low-frequency or small-eigenvalue content. A smoother
  alone is not the right complete solver.

### Ritz Spectrum Estimate

We added residual-start Lanczos on the symmetrically preconditioned operator

```text
D^{-1/2} A D^{-1/2}
```

to estimate a more realistic Chebyshev interval.

Result:

| interval | matvecs | mean max residual | mean `apar` rel L2 | lambda min/max |
|---|---:|---:|---:|---|
| Gershgorin | 8 | `2.51e-2` | `1.93e-2` | `0.02 / 2.0` |
| Ritz true-ish | 8 | `3.09e-2` | `1.80e-2` | `0.0097 / 2.089` |
| Gershgorin | 16 | `6.15e-3` | `1.16e-2` | `0.02 / 2.0` |
| Ritz true-ish | 16 | `9.39e-3` | `8.88e-3` | `0.0097 / 2.089` |
| Gershgorin | 32 | `1.04e-3` | `5.15e-3` | `0.02 / 2.0` |
| Ritz true-ish | 32 | `8.82e-4` | `2.97e-3` | `0.0097 / 2.089` |

The true lower end was around `0.012`, lower than the previous hand-picked
`0.02`. So the true Ritz interval is not a shortcut to fewer Chebyshev steps.

We also tested an aggressive lower bound by raising the Ritz lower safety:

| interval | matvecs | mean max residual | mean `apar` rel L2 |
|---|---:|---:|---:|
| aggressive Ritz | 8 | `1.60e-2` | `2.11e-2` |
| aggressive Ritz | 16 | `3.91e-3` | `1.47e-2` |

Residual improves, but field error does not. This is a warning that tuning the
Chebyshev interval alone is not enough.

## Most Promising Direction: Small Deflation + 4-8 Chebyshev

The current best diagnostic result is:

```text
small residual projection/coarse correction
+ a few Chebyshev smoothing steps
```

Algorithm for Ampere:

```text
A x = b
x0 = previous-stage apar
r0 = b - A x0

V = recent correction basis
    V_i = x_exact_old - x_guess_old

W = A V
c = argmin ||r0 - W c||
x_c = x0 + V c

x_final = ChebyshevSmooth(A, b, x_c, steps=4..8)
```

This is different from naked extrapolation/projection. The coarse correction is
chosen by a residual least-squares problem, so it is residual-controlled. The
Chebyshev step then damps the remaining high-frequency error.

Rank-4 diagnostic, after warmup when full rank is available:

| method | count | mean max residual | mean `apar` rel L2 | max `apar` rel L2 |
|---|---:|---:|---:|---:|
| no deflation + Cheb 4 | 20 | `4.50e-2` | `2.63e-2` | `6.65e-2` |
| no deflation + Cheb 8 | 20 | `2.51e-2` | `1.93e-2` | `4.91e-2` |
| no deflation + Cheb 16 | 20 | `6.15e-3` | `1.16e-2` | `2.97e-2` |
| rank 4 deflation + Cheb 4 | 14 | `4.16e-5` | `2.55e-5` | `1.58e-4` |
| rank 4 deflation + Cheb 8 | 14 | `2.19e-5` | `1.87e-5` | `1.16e-4` |
| rank 4 deflation + Cheb 16 | 14 | `5.25e-6` | `1.12e-5` | `7.03e-5` |

Important caveat:

- The rank-4 rows only include stages where four historical correction vectors
  already exist. Earlier warmup rows appear as rank 1/2/3.
- This is still a diagnostic against direct solves. It has not yet been fed back
  into the RK trajectory.
- The result is strong enough to justify a real controlled experiment, but it is
  not yet a production algorithm.

## Reproduction Commands

Pure Chebyshev with Gershgorin and Ritz intervals:

```bash
env PYTHONPATH=refactor/src JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 \
python tools/probe_rk438_field_extrapolation.py \
  --params case/genejax_tcv_gmg_3layer/params_in.txt \
  --mesh case/genejax_tcv_gmg_3layer/mesh.nc \
  --equilibrium case/genejax_tcv_gmg_3layer/TCV-X21.nc \
  --steps 5 \
  --degrees 0 \
  --no-rolling-linear \
  --probe-ampere-polynomial \
  --polynomial-method chebyshev \
  --polynomial-spectrum both \
  --polynomial-steps 4 8 16 32 \
  --polynomial-damping 0.8 \
  --polynomial-lambda-min-fraction 0.01 \
  --polynomial-ritz-dim 16 \
  --output /private/tmp/rk438_ampere_polynomial_ritz_5step.json \
  --summary-only
```

Deflated Chebyshev rank 4:

```bash
env PYTHONPATH=refactor/src JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 \
python tools/probe_rk438_field_extrapolation.py \
  --params case/genejax_tcv_gmg_3layer/params_in.txt \
  --mesh case/genejax_tcv_gmg_3layer/mesh.nc \
  --equilibrium case/genejax_tcv_gmg_3layer/TCV-X21.nc \
  --steps 5 \
  --degrees 0 \
  --no-rolling-linear \
  --probe-ampere-polynomial \
  --polynomial-method chebyshev \
  --polynomial-spectrum gershgorin \
  --polynomial-steps 4 8 16 \
  --polynomial-damping 0.8 \
  --polynomial-deflate-rank 4 \
  --output /private/tmp/rk438_ampere_deflated_cheb_rank4_5step.json \
  --summary-only
```

Quick summary extraction:

```bash
python - <<'PY'
import json
path = "/private/tmp/rk438_ampere_deflated_cheb_rank4_5step.json"
data = json.load(open(path))
for key, value in data["ampere_polynomial_summary"].items():
    print(
        key,
        "count", value["count"],
        "res", f"{value['max_relative_residual_mean']:.6g}",
        "field", f"{value['field_rel_l2_mean']:.6g}",
        "field_max", f"{value['field_rel_l2_max']:.6g}",
    )
PY
```

## Recommended Next Steps

1. Keep Ampere-only as the first controlled target.

2. Convert the diagnostic deflated Chebyshev into a shadow-mode field solver:
   compute approximate Ampere and exact Ampere in the same run, log residual and
   field error, but keep exact fields for dynamics.

3. Add safeguards before feedback:
   - Accept coarse correction only if `||b - A x_c|| <= ||b - A x0||`.
   - Accept final polynomial result only if residual falls below a configured
     inexact RK tolerance.
   - Fall back to GMG if residual grows, basis is ill-conditioned, or field norm
     jumps.

4. First feedback experiment:
   - Ampere only.
   - Exact qn and Ohm.
   - Rank 4 deflation plus 4 or 8 Chebyshev steps.
   - Periodic full Ampere solve refresh, e.g. every endpoint or every few stages,
     so the correction basis does not drift.

5. Only after Ampere is stable, repeat the same pattern for qn and Ohm separately.
   Do not enable qn+Ampere projection together without channel-wise stability
   evidence.

6. Production implementation should not use the current Python/NumPy least
   squares loop from the probe. It should use batched JAX:
   - `V`: shape `[batch, n, rank]`
   - `W = A V`: batched matvec
   - solve `(W^T W)c = W^T r` with small dense batched Cholesky/QR
   - apply `x + V c`
   - 4-8 fixed Chebyshev matvecs

## Theory Handle

This path has a cleaner theoretical story than pure extrapolation:

- Coarse correction is a Petrov/Galerkin residual minimization in a small space:

  ```text
  c = argmin ||r0 - A V c||
  ```

  so residual cannot increase in exact arithmetic.

- Chebyshev smoothing has a standard polynomial error bound on the
  preconditioned SPD operator, once a spectral interval is specified.

- The combined field error can be treated as an inexact function evaluation in
  RK4:

  ```text
  F_h(y) = F(y) + delta F
  ```

  and the solver tolerance can be chosen so accumulated RK perturbation remains
  below the intended temporal error scale.

Open issue:

- Need map Ampere residual norm to the actual force perturbation norm used by
  the kinetic update. Residual alone was not always aligned with `apar` error
  under aggressive Chebyshev intervals.

## Current Bottom Line

Pure reconstruction is not stable enough. Pure Chebyshev is too slow. The first
approach that looks both GPU-friendly and numerically plausible is:

```text
Ampere residual deflation, rank 4
+ 4-8 fixed Chebyshev smoothing steps
+ residual safeguard
+ periodic exact refresh
```

This should be the next method to test on another machine.
