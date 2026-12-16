# Circular electromagnetic manufactured solution

`tests/test_circular_mms_gpu.py` runs the production `run_case` workflow on a
self-contained circular equilibrium. The `gpu` marker skips the test when JAX
has no GPU device (including when `JAX_PLATFORMS=cpu`). Run it on an allocated
single-GPU compute node:

```bash
JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python -m pytest -v -s -m gpu tests/test_circular_mms_gpu.py
```

The case writes an analytic circular flux, `psi=((R-1)^2+Z^2)/2`, into the
numerical-equilibrium schema and runs the normal mesh generator. It retains
toroidal and poloidal magnetic fields, magnetic gradients, curvature, metric
factors, and interpolated field-line maps. It uses two species with masses 2
and 1 and charges +1 and -1, with electromagnetic flutter, B-parallel, and
production BGK collisions enabled. Nonlinear polarization, artificial
hyperdiffusion, and buffer diffusion are disabled for this configuration.

## Independent continuous reference

The reference in `tests/circular_mms.py` differentiates analytic functions with
pointwise automatic differentiation. It does not call production kinetic
kernels, velocity-moment builders, spatial stencils, or field matrix-vector
products to generate forcing.

Writing `Bstar_s=B+p_s*v*curl(b)_y`, the manufactured distribution is

```text
f_s = B/Bstar_s * exp(-v^2-B*mu) / pi^(3/2)
      * [n_s + c_s*v + d_s*(v^2-1/2)].
```

The factor `B/Bstar_s` gives simple analytic moments in the guiding-centre
phase-space measure. Density is `n_s`, parallel flow is `c_s/(2*n_s)`, and
temperature is `1+d_s/(3*n_s)-2*flow_s^2/3`. These moments independently define
the BGK relaxation targets, collision frequencies, and fixed-initial Coulomb
logarithm. Species-dependent, time-dependent poloidal/toroidal perturbations
of `n_s`, `c_s`, and `d_s` produce density, current, and pressure evolution.
The distribution remains positive on the chosen finite velocity grid.

The spatial perturbation envelope is
`max(1-((R-1)^2+Z^2)/0.32^2,0)^6`. It vanishes smoothly inside the outer
circular boundary. The fields have distinct spatial and temporal dependence;
the envelope also avoids requiring time-dependent nonzero boundary data.
The finite parallel-velocity interval is chosen so the Maxwellian tails are
negligible at the solver's zero-ghost boundaries.

The prescribed kinetic source is the continuous residual
`S_f=partial_t(f*)-K(f*,fields*)`, including production-model streaming,
perpendicular transport, curvature, mirror force, flutter, BGK, and induction.
During the numerical run, `K` is always evaluated on the **numerical** state.
Only `S_f` uses the analytic state. Maxwell sources similarly add the residuals
of the continuous quasineutrality, Ampere, and B-parallel equations; the
numerical distribution still determines their moments and coefficients.

The code's induction variable `epar` is manufactured as `partial_t(apar)`.
The kinetic source enters **before** constructing the pre-dynamic Ohm moment.
The additional Ohm source is the time derivative of the manufactured Ampere
source. This follows by differentiating Ampere and moving the induction
moment into the Ohm reaction coefficient; the reaction term therefore
cancels from the independent source formula, but remains active in the
numerical equation.

## Regular test size and coverage

The regular test uses one single-layer mesh (`n_levels = 1`) with spacing
0.01, 16 toroidal planes, two species, 64 parallel-velocity points, and eight
magnetic-moment points. It takes four RK4 steps of 0.025 to time 0.1, then resumes
from its step-two checkpoint for two further steps. No separate first-half
run is needed. Runs retain only the final state. The generated mesh has 8959
points, giving a distribution of shape `(16, 2, 8959, 64, 8)` (about 1.17 GB in
FP64). Both poloidal and toroidal spatial grids are refined; the short
time interval keeps the test cost bounded. The complete test, including JIT
compilation, output validation, and restart, took 159 seconds on the validation
A100. Measured field L2 errors were 0.202% (phi), 0.130% (apar), 0.027%
(bpar), and 0.093% (epar); field maximum errors were all below 0.21%.

Both species and all four fields are compared independently with the analytic
state using phase-space-volume-weighted relative L2 and maximum errors.
Each field must have relative L2 error below 1% and relative maximum error
below 2%. Each species distribution must have relative L2 error below
`1e-5` and relative maximum error below `2e-5`. The maximum error is
normalized by the maximum absolute analytic value, not pointwise. These are
absolute accuracy checks; the regular test does not assert convergence order.
The checkpoint distribution and all three serialized Maxwell fields are checked
against the returned state. The induction field is checked in memory; the
existing output schema does not serialize it. Restart must reproduce the
uninterrupted run, including source timing and the original initial collision
logarithm. Earlier development checks on the coarser configuration that
disabled induction or froze kinetic-source time exceeded its analytic error
bounds.

Generated equilibrium files, meshes, checkpoints, and `mms-results.json` are
stored in a unique directory under `.validation/circular-mms/` in the repository,
including when pytest's ordinary temporary directory is on `/tmp`.

## Optional convergence study

The larger spatial and temporal studies are outside the regular test:

```bash
JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python tools/run_circular_mms_study.py
```

This developer tool uses meshes with spacings 0.08, 0.04, and 0.02 and 32, 64,
and 128 parallel-velocity points. It uses 16 toroidal planes and 12
magnetic-moment points. The middle mesh is also run with time steps 0.02,
0.01, and 0.005 to isolate RK4 self-convergence from spatial truncation error.
Its cases and JSON report default to `.validation/circular-mms-study/`.
Pilot measurements showed approximately second-order spatial convergence and
RK4 difference ratios of 15.7–16.2. These large runs are not repeated by pytest.

`run_case(..., source_factory=...)` binds `PrescribedSources` to the loaded
model. This optional interface is currently limited to single-layout HYPRE
runs. The same factory must be supplied on restart; executable callbacks are
not serialized. Initial and final Maxwell solves include their sources, and
the prepared runner evaluates the forced Ohm equation at those endpoints as
well as at the RK stages. Ordinary runs keep their existing behavior.
