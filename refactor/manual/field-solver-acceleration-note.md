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

## Local GPU Continuation, 2026-06-23

The Ampere polynomial diagnostic was restored in
`tools/probe_rk438_field_extrapolation.py` and run locally on:

```text
GPU: NVIDIA GeForce RTX 3070
case: case/genex_tcv_gmg_3layer
dt: 4e-4
steps: 5
reference: exact direct RK4 3/8 stage solves
diagnostic: shadow only, no approximate fields fed back
```

Command:

```bash
env PYTHONPATH=refactor/src JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 \
  XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.45 \
  /home/moulin/anaconda3/envs/jaxcuda/bin/python \
  tools/probe_rk438_field_extrapolation.py \
  --params case/genex_tcv_gmg_3layer/params_in.txt \
  --mesh case/genex_tcv_gmg_3layer/mesh.nc \
  --equilibrium case/genex_tcv_gmg_3layer/TCV-X21.nc \
  --steps 5 \
  --degrees 0 \
  --no-rolling-linear \
  --probe-ampere-polynomial \
  --polynomial-method chebyshev \
  --polynomial-steps 4 8 16 \
  --polynomial-damping 0.8 \
  --polynomial-deflate-rank 4 \
  --output /tmp/rk438_ampere_deflated_cheb_rank4_gpu_5step.json \
  --summary-only
```

Aggregate result including rank warmup:

| method | count | mean max residual | mean `apar` rel L2 | max `apar` rel L2 |
|---|---:|---:|---:|---:|
| no deflation + Cheb 4 | 20 | `4.50e-2` | `2.66e-2` | `6.68e-2` |
| no deflation + Cheb 8 | 20 | `2.51e-2` | `1.95e-2` | `4.93e-2` |
| no deflation + Cheb 16 | 20 | `6.15e-3` | `1.18e-2` | `2.98e-2` |
| deflated + Cheb 4 | 19 | `6.69e-3` | `1.31e-3` | `1.65e-2` |
| deflated + Cheb 8 | 19 | `3.70e-3` | `9.34e-4` | `1.22e-2` |
| deflated + Cheb 16 | 19 | `8.98e-4` | `5.49e-4` | `7.40e-3` |

Mature rank-4-only result, excluding rank 1/2/3 warmup:

| method | count | mean max residual | mean `apar` rel L2 | max `apar` rel L2 |
|---|---:|---:|---:|---:|
| rank 4 deflation + Cheb 4 | 16 | `6.12e-5` | `6.56e-5` | `2.87e-4` |
| rank 4 deflation + Cheb 8 | 16 | `3.41e-5` | `4.83e-5` | `2.12e-4` |
| rank 4 deflation + Cheb 16 | 16 | `9.41e-6` | `2.92e-5` | `1.29e-4` |

This confirms the earlier conclusion on the local GPU setup: pure Chebyshev is
not enough at 4-8 steps, but rank-4 residual deflation makes 4-8 Chebyshev
steps a plausible Ampere-only shadow solver candidate. The result is still not
a feedback experiment.

### First On-The-Fly Feedback Check

An experimental feedback path was added behind:

```bash
GENEJAX_EXPERIMENTAL_AMPERE_CHEB=1
GENEJAX_AMPERE_CHEB_RANK=4
GENEJAX_AMPERE_CHEB_STEPS=4
GENEJAX_AMPERE_CHEB_ACCEPT_TOL=1e-2
```

Implementation detail:

- Quasineutrality remains exact GMG every stage.
- Ohm remains exact GMG every stage.
- Ampere uses exact GMG for rank warmup.
- After rank 4 is available, Ampere uses residual deflation plus 4 Chebyshev
  steps.
- The approximate Ampere result is accepted only when its residual improves on
  the initial guess and stays below the configured tolerance; otherwise it falls
  back to exact GMG.
- The final endpoint field solve remains exact GMG and refreshes the correction
  history.

The first implementation was much too slow because it bypassed the model-bound
JIT field runner and assembled/solved from Python every stage:

| mode | mean step time |
|---|---:|
| exact GMG RK4 3/8 baseline | `~0.275s` |
| un-jitted feedback path | `~6.6s` |

After moving quasineutrality GMG, Ampere refresh GMG, and Ampere
deflation/Chebyshev into model-bound JIT kernels:

| mode | mean step time | notes |
|---|---:|---|
| exact GMG RK4 3/8 baseline | `~0.275s` | prior local timing |
| Ampere Cheb feedback, no residual gate | `0.263s` | performance diagnostic only |
| Ampere Cheb feedback, `1e-2` residual gate | `0.277s` | safe path; later steps `0.264-0.267s` |

Five-step GPU A/B against exact GMG RK4 3/8 with the residual gate:

```text
all_finite: true
distribution relative L2 drift: 1.45e-8
distribution max abs drift:     3.03e-9
Ampere stats: exact=4, approx_accepted=16, fallback=0
```

Current interpretation:

- On-the-fly Ampere replacement is now mechanically viable.
- The first stable configuration is not yet a clear speedup once the residual
  gate is enabled, but it is no longer catastrophically slow.
- The no-gate timing shows the approximate path itself can be cheaper than full
  GMG; the next optimization target is a device-side accept/fallback policy that
  avoids host synchronization while preserving residual safeguards.

### Chebyshev As A GMG Initial Guess

A safer variant was added:

```bash
GENEJAX_EXPERIMENTAL_AMPERE_CHEB=1
GENEJAX_AMPERE_CHEB_MODE=initial_guess
GENEJAX_AMPERE_CHEB_RANK=4
GENEJAX_AMPERE_CHEB_STEPS=4
```

In this mode, rank-4 residual deflation plus Cheb-4 is not used as the accepted
field. It is used only as the initial guess for the Ampere GMG solve. The RK
stage still receives the exact GMG Ampere field, so this preserves the existing
field residual contract.

Three-step GPU iteration comparison, using split exact Ampere GMG as the
baseline:

| mode | Ampere stage iterations | mean after first 4 warmup solves |
|---|---|---:|
| split exact Ampere GMG | `0, 9, 8, 9, 0, 8, 9, 8, 0, 9, 9, 8` | `6.38` |
| Cheb-4 as GMG initial guess | `0, 9, 8, 9, 0, 7, 8, 8, 0, 8, 8, 8` | `5.88` |

Ignoring the stage-1 zero-iteration entries, the post-warmup Ampere solves
drop from mostly `8-9` iterations to mostly `7-8`. This confirms the idea does
reduce Ampere GMG iterations, but only modestly on this case.

Timing:

| mode | mean step time |
|---|---:|
| exact GMG RK4 3/8 baseline | `~0.275s` |
| Cheb-4 as Ampere GMG initial guess | `0.284s` |

Current interpretation:

- This is the cleanest numerically: GMG still owns the final field tolerance.
- It does reduce Ampere iterations.
- It is not a speedup yet because the saved GMG iterations do not pay for the
  extra deflation/Chebyshev work on this case.

### Stronger Chebyshev Initial Guess

We tested stronger Chebyshev smoothing before the Ampere GMG solve, still using
the result only as the initial guess:

```bash
GENEJAX_EXPERIMENTAL_AMPERE_CHEB=1
GENEJAX_AMPERE_CHEB_MODE=initial_guess
GENEJAX_AMPERE_CHEB_RANK=4
GENEJAX_AMPERE_CHEB_STEPS=4|8|16
```

Four-step GPU iteration comparison, reporting post-warmup nonzero Ampere GMG
iterations:

| mode | post-warmup nonzero Ampere GMG mean | max |
|---|---:|---:|
| split exact Ampere GMG | `8.67` | `9` |
| Cheb-4 initial guess | `7.78` | `9` |
| Cheb-8 initial guess | `6.78` | `8` |
| Cheb-16 initial guess | `6.56` | `8` |

Standard timing samples:

| mode | mean step time |
|---|---:|
| exact GMG RK4 3/8 baseline | `~0.275s` |
| Cheb-4 initial guess | `0.284s` |
| Cheb-8 initial guess | `0.291s` |
| Cheb-16 initial guess | `0.288s` |

Conclusion:

- Stronger Chebyshev does reduce Ampere GMG iterations further.
- Cheb-8 and Cheb-16 save about two Ampere GMG iterations after warmup.
- The added Chebyshev work still costs more than the saved GMG iterations on
  this local RTX 3070 case.
- Cheb-16 is slightly better than Cheb-8 in timing here, but neither beats the
  exact GMG baseline.

## 1D1V Galerkin Storage Check

Question: does the stable Vlasov-Poisson Galerkin prototype need to keep full
distribution copies?

Experiment: rerun the 1D1V Vlasov-Poisson Galerkin corrector with endpoint
histories trimmed to the cubic predictor window. The modified loop keeps:

- the active distribution `f` only;
- `order + 1 = 4` endpoint copies of `phi`;
- `order + 1 = 4` endpoint copies of charge/source;
- rank-4 field defects;
- rank-4 source defects.

It does not keep any distribution history. The current code path already only
uses `stage_f` to compute the current stage charge, so old distribution states
are not needed by the Galerkin corrector.

Local check, `nx=24`, `nv=36`, `dt=0.024`, cubic predictor, rank 4:

| final time | original Galerkin `rel_f` | trimmed-history `rel_f` | `rel_E` delta | peak retained storage |
|---:|---:|---:|---:|---|
| `0.384` | `8.195082e-09` | `8.195082e-09` | `0.0` | `16` field-sized arrays, `0` distribution-history arrays |
| `2.4` | `9.807096e-09` | `9.807096e-09` | `0.0` | `16` field-sized arrays, `0` distribution-history arrays |

For the `24 x 36` test, this means the retained history/basis storage is
`16 * nx = 384` scalar field values, while a single active distribution is
`nx * nv = 864` values. The method still creates temporary RK stage
distributions, but it does not need persistent full distribution copies.

Implication for GeneJAX:

- A residual-minimizing Galerkin field corrector should be implementable with a
  fixed small ring buffer of field/source arrays.
- We should not store old distribution states for this path.
- The stage source should be recomputed from the current stage distribution,
  exactly as the 1D1V prototype recomputes stage charge from `stage_f`.

## GeneJAX Direct Galerkin Replacement

The Ampere experiment was corrected to follow the 1D1V structure more closely:

- keep a cubic endpoint history of `apar`;
- keep a cubic endpoint history of the Ampere source `b_amps_law`;
- predict `apar` from endpoint field history at each RK stage;
- compute the current stage source from the current stage distribution;
- build the low-rank basis from endpoint defects
  `apar_exact_endpoint - apar_pred_endpoint`;
- use the corrected field directly at the RK stage in `replace` mode, with GMG
  only for startup/refresh/fallback.

This keeps old distribution states out of the method. The only persistent
history is field/source sized.

Corrected direct replacement timings on local RTX 3070, GMG RK4 3/8, 5 warmup
steps plus 5 timed steps:

| mode | mean step time | notes |
|---|---:|---|
| exact GMG baseline | `0.276s` | full Ampere GMG at stages |
| direct Galerkin replacement, Cheb disabled | `0.337s` | closest to 1D1V residual correction only |
| direct Galerkin replacement, Cheb-4 residual gate `1e-2` | `0.281s` | uses Galerkin correction directly, then Cheb smoothing |

Short 7-step A/B against exact GMG:

| mode | distribution rel L2 drift | max abs drift | Ampere stats |
|---|---:|---:|---|
| direct Galerkin, Cheb disabled | `2.54e-10` | `1.07e-10` | `exact=16`, `accepted=12`, `fallback=0` |
| direct Galerkin + Cheb-4, residual gate `1e-2` | `1.70e-10` | `7.13e-11` | `exact=16`, `accepted=12`, `fallback=0` |

Interpretation:

- Direct use is mechanically viable: accepted stages receive the reconstructed
  Ampere field directly, not as a GMG initial guess.
- Pure residual Galerkin is not fast enough in this GeneJAX case.
- Cheb-4 after the Galerkin correction is still useful for this larger field
  system; it makes direct replacement close to exact GMG timing but not yet a
  clear speedup.

### Pure Chebyshev Direct Replacement

We also tested Chebyshev without the rank-4 Galerkin defect basis. This is
configured as:

```bash
GENEJAX_EXPERIMENTAL_AMPERE_CHEB=1
GENEJAX_AMPERE_CHEB_MODE=replace
GENEJAX_AMPERE_CHEB_RANK=0
GENEJAX_AMPERE_CHEB_STEPS=4
GENEJAX_AMPERE_GALERKIN_ORDER=3
```

Rank 0 means: predict `apar` from endpoint history, then run Cheb-4 directly
from that prediction with no low-rank Galerkin residual-defect correction.

Timings on local RTX 3070, GMG RK4 3/8:

| mode | mean step time |
|---|---:|
| exact GMG baseline | `0.276s` |
| pure Cheb-4, residual gate `1e-2` | `0.307s` |
| pure Cheb-4, no residual gate | `0.309s` |
| Galerkin + Cheb-4, residual gate `1e-2` | `0.281s` |

Short 7-step A/B against exact GMG:

| mode | distribution rel L2 drift | max abs drift | Ampere stats |
|---|---:|---:|---|
| pure Cheb-4, residual gate `1e-2` | `4.98e-9` | `1.06e-9` | `exact=0`, `accepted=23`, `fallback=5` |
| pure Cheb-4, no residual gate | `6.74e-8` | `3.38e-8` | `exact=0`, `accepted=28`, `fallback=0` |

Conclusion:

- Pure Cheb-4 is worse than Galerkin + Cheb-4 here.
- With the residual gate, it needs fallbacks.
- Without the residual gate, it accepts all stages but the drift is about two
  orders of magnitude larger than Galerkin + Cheb-4.
- The rank-4 Galerkin basis is doing useful low-mode correction; Cheb-4 alone
  is not enough for this Ampere stage replacement.

### 100-Step Direct Replacement Check

We ran a longer A/B check for the best direct variant so far:

```bash
GENEJAX_EXPERIMENTAL_AMPERE_CHEB=1
GENEJAX_AMPERE_CHEB_MODE=replace
GENEJAX_AMPERE_CHEB_ACCEPT_TOL=1e-2
GENEJAX_AMPERE_CHEB_RANK=4
GENEJAX_AMPERE_CHEB_STEPS=4
GENEJAX_AMPERE_GALERKIN_ORDER=3
```

The reference trajectory used exact GMG RK4 3/8. The approximate trajectory
used direct Galerkin + Cheb-4 at accepted Ampere stages.

100-step GPU A/B result:

```text
all_finite:       true
exact ||f||_2:    17.17924448642638
approx ||f||_2:   17.179244486579936
relative L2 drift: 9.84e-10
max abs drift:     3.67e-10
Ampere stats: exact=16, accepted=384, fallback=0
```

Interpretation:

- The direct Galerkin + Cheb-4 path can run 100 steps stably on this case.
- The residual gate accepted all post-startup Ampere stage replacements in this
  100-step window.
- The trajectory remains very close to exact GMG over 100 steps, but this is
  still a local A/B check, not a long-time nonlinear stability proof.

Pure Galerkin direct replacement, with Cheb disabled but the same rank-4 basis
and `1e-2` residual gate, also ran 100 steps:

```text
all_finite:       true
exact ||f||_2:    17.17924448642638
approx ||f||_2:   17.179244486648663
relative L2 drift: 1.44e-9
max abs drift:     5.53e-10
Ampere stats: exact=16, accepted=384, fallback=0
```

Compared with Galerkin + Cheb-4, pure Galerkin has slightly larger drift
(`1.44e-9` versus `9.84e-10`) but remains close to exact GMG in this 100-step
window.

### Classic RK4 Direct Galerkin Check

The same pure Galerkin direct Ampere replacement was also applied to classic
RK4, not only RK4 3/8:

```bash
GENEJAX_EXPERIMENTAL_AMPERE_CHEB=1
GENEJAX_AMPERE_CHEB_MODE=replace
GENEJAX_AMPERE_CHEB_ACCEPT_TOL=1e-2
GENEJAX_AMPERE_CHEB_RANK=4
GENEJAX_AMPERE_CHEB_STEPS=0
GENEJAX_AMPERE_GALERKIN_ORDER=3
--time-scheme rk4
```

Timing on local RTX 3070, 5 warmup steps plus 5 timed steps:

| mode | mean step time |
|---|---:|
| exact GMG classic RK4 | `0.291s` |
| pure Galerkin direct replacement, classic RK4 | `0.306s` |

100-step A/B against exact GMG classic RK4:

```text
all_finite:       true
exact ||f||_2:    17.179244481989702
approx ||f||_2:   17.179244482207455
relative L2 drift: 1.42e-9
max abs drift:     5.59e-10
Ampere stats: exact=16, accepted=384, fallback=0
```

Interpretation:

- The direct Galerkin Ampere replacement also works mechanically for classic
  RK4.
- It is stable over this 100-step A/B window and accepts all post-startup
  Ampere replacements.
- It is slower than exact GMG on this local timing sample, so it is not yet a
  performance win for classic RK4.

## Quasineutrality And Ohm Galerkin Trial

The direct residual-Galerkin replacement was extended experimentally beyond
Ampere:

- qn: endpoint history of `phi` and `b_qn`, rank-4 field defects, current-stage
  qn operator/source;
- Ohm: stage history of `epar` and `b_ohm`, rank-4 field defects,
  current-stage Ohm operator/source.

The qn path is structurally similar to Ampere because the timestep already does
an exact endpoint Maxwell solve. The Ohm path is weaker: the existing
`solve_fields_for_state` endpoint refresh does not solve Ohm, so the Ohm basis
is only refreshed on exact startup/fallback stage solves.

Configuration for pure Galerkin direct replacement:

```bash
GENEJAX_EXPERIMENTAL_AMPERE_CHEB=1
GENEJAX_AMPERE_CHEB_MODE=replace
GENEJAX_AMPERE_CHEB_ACCEPT_TOL=1e-2
GENEJAX_AMPERE_CHEB_RANK=4
GENEJAX_AMPERE_CHEB_STEPS=0
GENEJAX_EXPERIMENTAL_QN_GALERKIN=1
GENEJAX_QN_GALERKIN_RANK=4
GENEJAX_QN_GALERKIN_ACCEPT_TOL=1e-2
GENEJAX_EXPERIMENTAL_OHM_GALERKIN=1
GENEJAX_OHM_GALERKIN_RANK=4
GENEJAX_OHM_GALERKIN_ACCEPT_TOL=1e-2
```

Short GPU A/B checks against exact GMG RK4 3/8:

| enabled direct replacements | steps | relative L2 drift | max abs drift | stats |
|---|---:|---:|---:|---|
| qn + Ampere | `20` | `1.88e-9` | `8.05e-10` | qn `exact=16 accepted=64 fallback=0`; Ampere `exact=16 accepted=64 fallback=0` |
| Ampere + Ohm | `20` | `5.06e-4` | `3.83e-4` | Ampere `exact=16 accepted=38 fallback=26`; Ohm `exact=6 accepted=72 fallback=2` |
| qn + Ampere + Ohm | `20` | `1.81e-4` | `1.05e-4` | qn `exact=16 accepted=64 fallback=0`; Ampere `exact=16 accepted=18 fallback=46`; Ohm `exact=6 accepted=56 fallback=18` |

Longer checks:

| enabled direct replacements | steps | all finite | relative L2 drift | max abs drift | stats |
|---|---:|---|---:|---:|---|
| qn + Ampere | `100` | true | `1.43e-8` | `1.39e-8` | qn `exact=16 accepted=384 fallback=0`; Ampere `exact=16 accepted=384 fallback=0` |
| qn + Ampere + Ohm | `100` | true | `2.12e-3` | `1.26e-3` | qn `exact=16 accepted=384 fallback=0`; Ampere `exact=16 accepted=136 fallback=248`; Ohm `exact=6 accepted=226 fallback=168` |

Timing on local RTX 3070:

| mode | mean step time |
|---|---:|
| exact GMG RK4 3/8 baseline | `0.276s` |
| Ampere-only pure Galerkin | `0.337s` |
| qn + Ampere pure Galerkin | `0.302s` |
| qn + Ampere + Ohm pure Galerkin, short smoke | `0.331s` |

Interpretation:

- qn direct Galerkin is mechanically viable together with Ampere over 100
  steps, but it is not a speedup in this implementation.
- Ohm direct Galerkin is not acceptable as implemented. It remains finite over
  100 steps, but the trajectory drift is much larger and it triggers many
  Ampere/Ohm fallbacks.
- The likely issue is that Ohm lacks the same exact endpoint anchoring that qn
  and Ampere get from the final Maxwell solve. Treating Ohm with this approach
  probably needs either an explicit endpoint Ohm refresh or a different response
  basis tied to the stage Ohm operator/source.

### Endpoint Ohm Refresh

We then added an exact endpoint Ohm refresh when Ohm Galerkin is enabled:

1. After the final endpoint Maxwell GMG solve, recompute the endpoint
   pre-dynamic RHS using the endpoint `phi`, `apar`, and `bpar`.
2. Build endpoint `OhmInputs(lambda_ohm, b_ohm)` from the endpoint
   distribution and endpoint pre-dynamic RHS.
3. Solve exact endpoint Ohm with GMG.
4. Replace `final_state.fields.epar` with this exact endpoint `epar`.
5. Update the Ohm endpoint history and defect basis from that exact endpoint
   solve.

This gives Ohm the same endpoint anchoring pattern as qn/Ampere.

All-fields direct Galerkin A/B after endpoint Ohm refresh:

| enabled direct replacements | steps | all finite | relative L2 drift | max abs drift | stats |
|---|---:|---|---:|---:|---|
| qn + Ampere + Ohm | `20` | true | `7.35e-7` | `7.51e-7` | qn `exact=16 accepted=64 fallback=0`; Ampere `exact=16 accepted=64 fallback=0`; Ohm `exact=6 accepted=74 fallback=0` |
| qn + Ampere + Ohm | `100` | true | `4.08e-6` | `1.94e-6` | qn `exact=16 accepted=384 fallback=0`; Ampere `exact=16 accepted=384 fallback=0`; Ohm `exact=6 accepted=394 fallback=0` |

Timing with endpoint Ohm refresh:

| mode | mean step time |
|---|---:|
| exact GMG RK4 3/8 baseline | `0.276s` |
| qn + Ampere + Ohm Galerkin with endpoint Ohm refresh | `0.361s` |

Interpretation:

- Endpoint Ohm refresh fixes the major instability/drift problem. The 100-step
  all-fields drift drops from `2.12e-3` to `4.08e-6`, and fallbacks disappear.
- It is still much less accurate than qn+Ampere-only (`1.43e-8` drift over
  100 steps).
- It is also slower because it adds one exact Ohm GMG solve at every endpoint.
- The next Ohm-specific improvement should target a better Ohm response basis
  or a stricter direct-accept gate before trying to make it a performance path.

## GENE-X Rolling-Anchor Galerkin Trial

We also tried the stricter rolling-anchor version in the local GENE-X
`rk4_galerkin` implementation:

1. RK evaluation points still use the same Galerkin reconstruction and residual
   gate.
2. Rejected stages still fall back to the full field solve.
3. Durable endpoint history is updated only from the explicit full endpoint
   solves.
4. Stage-side Ohm fallbacks no longer update the Ohm endpoint history.

The implementation change is intentionally small: remove the stage-fallback
`remember_ohm_endpoint` call in `solve_ohms_law_galerkin`. The existing
`galerkin_endpoint_refresh` path already performs full endpoint Maxwells and
full endpoint Ohm solves and records those endpoint fields.

GPU/AMGX smoke runs with the local `audit/genex` checkout completed. This
checkout does not support the `deterministic_noise` input extension, so the
temporary run input used `initial_perturbation = "noise"` and removed the
`noise_level`/`noise_seed` lines. The source case file was not changed.

| run | result | qn stats | Ampere stats | Ohm stats |
|---|---|---|---|---|
| 10 steps | finished | `exact=16 accepted=24 fallback=0`, max candidate `3.25e-4` | `exact=16 accepted=24 fallback=0`, max candidate `3.06e-3` | `exact=20 accepted=20 fallback=0`, max candidate `1.18e-4` |
| 100 steps | finished | `exact=16 accepted=384 fallback=0`, max candidate `3.25e-4` | `exact=16 accepted=384 fallback=0`, max candidate `3.06e-3` | `exact=20 accepted=380 fallback=0`, max candidate `1.18e-4` |

Profiler counts from the 100-step run:

| full solve | calls inside timestep region |
|---|---:|
| `op_solve_qn_eq` | `115` |
| `op_solve_amps_law` | `115` |
| `op_solve_ohms_law` | `119` |

Interpretation:

- Rolling-anchor is stable over this 100-step GPU/AMGX smoke test.
- It does not introduce any Galerkin rejections.
- Ohm needs more exact startup/anchor solves than the more aggressive
  stage-history version (`exact=20` here), which is expected because stage
  fallbacks no longer seed durable history.
- The next useful comparison is a side-by-side trajectory drift check against
  exact RK4 using the same accepted input format, so we can separate algorithmic
  drift from the temporary noise-parameter workaround.
