# Merge Request Description for Development GENEX

## Summary

This MR fixes two consistency issues in the C++ GPU-offload static Vlasov RHS
implementation so that it matches the Fortran CPU reference path for the same
mesh, initial condition, and direct field solver setup.

The audit showed that CPU and GPU paths agreed through mesh generation, initial
condition generation, field solves, and the RK4 stage input state. The
discrepancy appeared immediately at the first static RHS evaluation, isolating
the problem to the C++ GPU static RHS operator.

## Changes

- Apply `mesh.is_compute` to the full RHS expression, including
  hyperdiffusion and diffusion terms.
- Add missing `prefac_H2` device mapping in the OpenMP target wrapper.
- Add missing `prefac_H2` device mapping in the OpenACC wrapper.

Note: the `hyp_y` sign issue seen in the older public audit checkout is already
correct in this development branch, so this MR does not change `hyp_y`.

## Validation

The combined static RHS fix was validated with deterministic initial
conditions, one MPI rank, RK4, and the direct field solver path.

Before the fix:

- `stage_state_s1`: roundoff-level agreement.
- `static_rhs_s1`: `max_abs = 5.354e-02`.
- one-step checkpoint: `max_abs ~= 2e-05`.
- ten-step checkpoint: `max_abs ~= 1e-04`.

After the fix:

- `static_rhs_s1`: `max_abs = 3.789e-15`.
- one-step checkpoint: `max_abs = 1.388e-17`.
- ten-step GENEX GPU direct vs GeneJAX GPU direct final-electron difference:
  `max_abs = 1.861e-13`.

## Impact

This is a correctness fix for the C++ GPU-offload static RHS path. The previous
behavior was not just floating-point drift: the first static RHS evaluation
differed at `O(1e-2)`, and the error propagated into checkpoints.

With the already-correct `hyp_y` sign plus the two changes in this MR, the C++
GPU path agrees with the Fortran CPU reference to roundoff in the audited setup.

---

# Issue Report: C++ GPU Static RHS Is Inconsistent With Fortran CPU Static RHS

## Summary

The GENEX C++ GPU-offload implementation of the static Vlasov RHS does not
match the Fortran CPU implementation for the same mesh, initial condition, and
direct field solver path.

The discrepancy appears immediately in the first RK4 stage at the static RHS
evaluation. This points to the C++ GPU static RHS operator itself, rather than
mesh generation, initial condition generation, field solves, or RK4
accumulation.

## Affected Area

Observed in the public GENEX C++ static RHS GPU path:

- `src/cxx/operators/op_rhs_vlasov_eq_static.cxx`
- `src/cxx/operators/op_rhs_vlasov_eq_static_ompx.hxx`
- `src/cxx/operators/op_rhs_vlasov_eq_static_acc.hxx`

## Expected Behavior

For equivalent input data and the direct field solver path, the Fortran CPU
static RHS and C++ GPU static RHS should agree to roundoff, modulo normal
floating-point ordering differences.

Outside the valid compute region, the complete RHS should be masked by
`mesh.is_compute`.

## Actual Behavior

With deterministic initial conditions and the direct field solver:

- The initial state/checkpoint agrees to roundoff.
- The first RK4 stage state agrees to roundoff before static RHS evaluation.
- The static RHS differs immediately.

Measured before the fix:

- `stage_state_s1`: roundoff-level agreement.
- `static_rhs_s1`: `max_abs = 5.354e-02`.
- one-step checkpoint: `max_abs ~= 2e-05`.
- ten-step checkpoint: `max_abs ~= 1e-04`.

Measured after the fix:

- `static_rhs_s1`: `max_abs = 3.789e-15`.
- one-step checkpoint: `max_abs = 1.388e-17`.
- ten-step GENEX GPU direct vs GeneJAX GPU direct final-electron difference:
  `max_abs = 1.861e-13`.

## Suspected Root Causes

Three issues were identified in the public C++ GPU static RHS path.

1. `hyp_y` sign mismatch

   In `op_rhs_vlasov_eq_static.cxx`, the first `hyp_y` contribution uses the
   opposite sign from the Fortran implementation.

   Current public behavior:

   ```cpp
   hyp_y = this->prefac_hyp_y_mm(i, k) * f_mm
   ```

   Expected behavior:

   ```cpp
   hyp_y = -this->prefac_hyp_y_mm(i, k) * f_mm
   ```

2. Incomplete `is_compute` masking

   In `op_rhs_vlasov_eq_static.cxx`, the mask is applied only to the advective
   contribution:

   ```cpp
   f_out(i, k, l, m, n) = mesh.is_compute(i, k)
                        * (bs_adv + bx_adv + vp_adv) / bps
                        + hyp_xz + hyp_vp + hyp_y + dif_xz;
   ```

   This leaves hyperdiffusion and diffusion active outside the compute region.
   The Fortran behavior masks the complete RHS:

   ```cpp
   f_out(i, k, l, m, n) = mesh.is_compute(i, k)
                        * ((bs_adv + bx_adv + vp_adv) / bps
                           + hyp_xz + hyp_vp + hyp_y + dif_xz);
   ```

3. Missing `prefac_H2` device mapping

   `prefac_H2` is used by the C++ static RHS kernel but is not mapped in the
   OpenMP target and OpenACC wrapper classes. This can produce incorrect GPU
   behavior when nonlinear polarization is enabled.

   The scalar should be included in both enter-data/copyin and exit-data/delete
   clauses in:

   - `op_rhs_vlasov_eq_static_ompx.hxx`
   - `op_rhs_vlasov_eq_static_acc.hxx`

## Reproduction Notes

The discrepancy was isolated with:

- deterministic initial perturbation,
- direct field solver,
- one MPI rank,
- one RK4 step with stage audit enabled,
- comparison of CPU Fortran stage dumps against GPU C++ stage dumps.

The important observation is that the state entering the first RHS evaluation is
already consistent, but the static RHS output is not.

## Proposed Fix

Apply the equivalent of the following local audit patch:

- `cmake/genex_static_rhs_gpu_consistency.patch`

The patch:

- fixes the `hyp_y` sign in `op_rhs_vlasov_eq_static.cxx`,
- applies `mesh.is_compute` to the full static RHS expression,
- maps `prefac_H2` in OpenMP target and OpenACC GPU wrappers.

## Impact

This is a correctness issue for the C++ GPU-offload static RHS path. It is not
just floating-point noise: before the fix, the first static RHS evaluation
differs at `O(1e-2)`, and that error propagates into checkpoints.

The Fortran CPU implementation appears physically consistent for this audit:
the complete RHS is masked outside the valid compute region, and the corrected
C++ GPU path agrees with it to roundoff.
