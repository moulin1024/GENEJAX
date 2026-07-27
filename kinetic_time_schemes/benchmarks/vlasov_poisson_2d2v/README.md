# 2D2V Vlasov--Poisson benchmarks

Pseudo-spectral (Fourier in `x, y, vx, vy`) periodic 2D2V Vlasov--Poisson,
used to exercise the field-extrapolated Runge--Kutta (FERK) time integrators of
the manuscript in a genuinely multidimensional, self-consistent nonlinear
regime.

## Nonlinear Landau damping

Two numerically identical implementations of the same solver and experiment:

| file | backend | use |
|---|---|---|
| `nonlinear_landau_2d2v.py` | NumPy | reference / paper figure at modest resolution |
| `nonlinear_landau_2d2v_jax.py` | JAX (`jit` + `lax.scan`) | GPU, high resolution |

Both discretize charge `1 - int f dv`, the diagonal Fourier Poisson solve
`phi_hat = charge_hat / k^2`, `E = -grad phi`, and
`d_t f = -(v . grad_x f - E . grad_v f)`.  Both methods share the four-stage
3/8-rule RK4 tableau and differ only in the stage field:

* `full-rk4-38` -- each stage solves its own Poisson field (4 solves / step);
* `cubic-ferk4` -- stage fields reconstructed by four-endpoint cubic
  extrapolation, one endpoint solve / production step.

The NumPy and JAX solvers agree to floating-point precision in `float64`
(`poisson`, `rhs`, and single `full-rk4-38`/`cubic-ferk4` steps match to
`~1e-15`; the
full-trajectory fidelity metrics match to the sampling density).

### Running

NumPy (paper-resolution run that produces the committed figure data):

```bash
python3 -B nonlinear_landau_2d2v.py \
  --nx 16 --ny 16 --nvx 32 --nvy 32 --tfinal 20 --dt 0.025 \
  --reference-refine 4 --output results.json
```

JAX, same problem (dispatches to the available accelerator automatically):

```bash
python3 -B nonlinear_landau_2d2v_jax.py \
  --nx 16 --ny 16 --nvx 32 --nvy 32 --tfinal 20 --dt 0.025 --reference-refine 4
```

High resolution on a GPU (double precision by default; `--no-x64` selects
float32, which is much faster on consumer GPUs):

```bash
JAX_PLATFORMS=cuda python3 -B nonlinear_landau_2d2v_jax.py \
  --nx 64 --ny 64 --nvx 128 --nvy 128 --tfinal 20 --dt 0.0125 \
  --reference-refine 4
```

The JAX trajectory advances in compiled `lax.scan` chunks (about fifty per
run) so that a per-run progress bar with elapsed time and ETA can be printed
on the host between chunks, without breaking the compiled step loop; the NumPy
solver prints the same bar from its Python loop.  Both are on by default and
disabled with `--no-progress` (e.g. for batch logs).  The candidate step size
must stay below the RK4 spectral advection limit, which tightens as the
grid is refined (roughly `dt < C / (v_max * (k_x^max + k_y^max))`).

### Stability note

The `dt` limit is set by the pseudo-spectral advection: in 2D the maximum
imaginary eigenvalue is about `v_max (k_x^max + k_y^max)`, and RK4 is
stable to about `2.83` in `dt` times that. Refining the spatial grid or
raising `v_max` requires a proportionally smaller `dt`.
