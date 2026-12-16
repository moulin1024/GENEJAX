# Skew-symmetric parallel stencil (exploration, 2026-10-02/03)

Status: implemented as an opt-in option and unit-verified; full-run validation is pending and
moves to a GPU node.

## Motivation

On the FCI mesh, the five-point field-line stencil for ∂/∂s uses the forward and backward
field-line distances `fll_*` of each point. These distances differ, so the discrete first
derivative `D` is not skew-adjoint. Its local symbol has a real part, and the streaming operator
`-v∥ D` has eigenvalues with positive real part for one sign of `v∥`. This anti-diffusion exists
before any time integrator acts. The parallel hyperdiffusion `hyp_y` currently suppresses it.

The exploration came from the FERK4 stability study (`kinetic_time_schemes/paper`). The aim was
to test FERK4-specific instabilities in a canonical case, which needs a background in which RK4
is neutral.

## Evidence

**Canonical circular case.**
- Setup: `tools/create_canonical_circular_case.py`, 32 planes, `spacing_RZ = 0.05`, 32 × 4
  velocity points, `length_vp = 5`, uniform n and T, BGK off.
- RK4 without `hyp_y` grows at the parallel grid scale.
  - The growth rate in physical time does not depend on Δt: about 44 per t_ref at
    `n_ref = 0.05`, for both Δt = 1e-4 and 2e-4.
  - At `n_ref = 4`, Δt = 6e-4, the grid-scale energy of φ grew by a factor of about 10³ over
    500 steps, with amplitude growth of about 7e-3 per step.
- The assembled global operator `D` (all planes, field-line maps) has max Re(eig(±D)) of
  0.35 / L_ref for `btor_axis = 1` and 0.073 / L_ref for `btor_axis = 5`.

**Pointwise estimate of the `hyp_y` needed to cancel the anti-diffusion.** Computed from the
local symbol of `-v_max D - hyp_y D4`:

| mesh | max Re(S1)·Δz | max Re at `hyp_y = 0` | `hyp_y` needed |
|---|---|---|---|
| TCV-X21 production (32 planes, 0.004) | 0.106 | 253 / t_ref | about 0.031 (production uses 0.06) |
| canonical, `btor_axis = 1` | 0.08 | 142 / t_ref | about 0.02 or more |
| canonical, `btor_axis = 3` | 0.026 | 47 / t_ref | 0.0069 |
| canonical, `btor_axis = 5` | 0.016 | 28 / t_ref | 0.0042 |

If confirmed, the production `hyp_y` mainly stabilizes the parallel stencil, for any time
integrator. The FERK4-specific weak instability needs only `hyp_y ~ 1e-4`.

**Side findings in the canonical case (updated after HYPRE & canonical Maxwellian work).**
- `n_ref = 0.05` (β̂ ≈ 0.007) is unusable because of the growth above.
- `buf_zone_strength = 1` caused fast growth at the outer boundary; use 200 as in production.
- Historically `ferk4` required GMG (`n_levels > 1`); GMG has since been retired and `ferk4` runs directly on single-layer HYPRE meshes (`n_levels = 1`).
- Canonical Maxwellian initialization (`use_canonical_maxw = .true.`) has since been implemented in `genejax.workflows.initial_state`.

## Implementation

Enable it with `GENEJAX_PARALLEL_STENCIL=skew`. The default `native` behaves exactly as before.

```
D_s = (D - W^{-1} D^T W) / 2,   W = jacobian * |B|
```

- **Choice of W.** `W = J|B|` is the phase-space weight for which the continuous b·∇ is
  skew-adjoint (∇·B = 0). With this weight, D_s had the same interior error as D on a smooth test
  field (6.65e-3 vs 6.63e-3). With `W = J` the error was larger (7.8e-3).
- **Transposed term.** `D^T W f` is applied as the transposed field-line maps acting on
  `c_k W f` from planes `p - o`. The centre coefficient cancels. Rows outside the computational
  domain stay zero.
- **Scope.** D_s is used in the parallel streaming of f (`y_first_hyper_toroidal`) and in the
  parallel field gradients ∂φ/∂y, ∂A∥/∂y, ∂B∥/∂y and ∂h2/∂y (`prepare_field_terms_toroidal`).
  Ohm's law takes its parallel derivatives from these field terms. The parallel hyperdiffusion
  keeps the native fourth-derivative stencil.
- **Not supported.** These paths raise `NotImplementedError` when the option is set: the fused
  tile path (`GENEJAX_FUSE_Y_MAPS=1`), the non-toroidal `y_first_hyper`, and
  `prepare_field_terms`.
- **Files.**
  - `kinetic/static_operator.py` & `kinetic/static_geometry.py`: switch, transposed maps, `skw_pre_*` and `skw_post`
    coefficients.
  - `kinetic/_stencils.py`: skew combination and `skew_parallel_derivative`.
  - `workflows/static_model.py`: Jacobian added to the operator context.
  - `formal/`: machine-checked Lean 4 proof of the `W`-skew-adjointness identity.

## Verification so far

`tools/check_skew_parallel_stencil.py <case>` compares genejax against the assembled matrix D_s
on a random field. On the canonical mesh:
- the streaming path matches D_s to 6e-16;
- the field-gradient path matches D_s to 6e-16;
- `W D_s` is antisymmetric on the computational points to 7e-17.

The discrete parallel streaming therefore has purely imaginary eigenvalues.

A 300-step RK4 run without `hyp_y`, with D_s used only in the streaming term, behaved
differently from native. The grid-scale energy rose during an initial adjustment and then
levelled off, while native accelerated exponentially. The run is too short to be conclusive.

## Open items (to run on a GPU node)

1. **RK4 without `hyp_y`, native vs skew.** Canonical case, 1000 or more steps. Check that the
   skew run has no exponential grid-scale growth. Then repeat on the TCV-X21 production mesh with
   `hyp_y` reduced below about 0.031.
2. **Accuracy order of D_s.** Refinement study with 16, 32 and 64 planes on a smooth manufactured
   field, or MMS.
3. **Conservation and turbulence.** Effect on conservation properties and on turbulence
   observables compared with native.
4. **FERK4 study.** If RK4 is neutral, rerun the canonical FERK4 matrix in
   `tools/skew_exploration/matrix.csv`: weak instability and threshold, Δt⁶ scaling, shared
   limit.

## Scripts

`tools/skew_exploration/` holds the scripts used locally. They were run from
`kinetic_time_schemes/mech/`, so adjust the relative paths before reuse.

| script | purpose |
|---|---|
| `canon_pred.py`, `canon_weak.py` | predictions from the slab model on a given mesh |
| `stencil_test2.py` | global operator: skewness and accuracy, native vs D_s |
| `mkcase.py`, `make_run.py`, `run_all.sh`, `check.sh` | case generation and sequential runs |
| `analyze.py`, `gs.py` | grid-scale energy from the field-line fourth-derivative stencil |
