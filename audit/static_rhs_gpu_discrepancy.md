# GENEX Static RHS GPU Consistency Note

## Summary

The audit found a correctness discrepancy between the GENEX Fortran CPU static
Vlasov RHS and the C++ GPU-offload static Vlasov RHS.

With the direct field solver and deterministic initial condition, the initial
checkpoint matched, but the first RK4 stage diverged at `static_rhs`. This
isolated the issue to the C++ GPU static RHS implementation, not to mesh
generation, initial condition generation, field solves, or RK4 accumulation.

## Observed Evidence

- GENEX CPU Fortran direct path and GeneJAX direct path matched through ten
  steps to near roundoff.
- Before the fix, GENEX CPU Fortran vs GENEX GPU/C++ differed immediately at
  one-step stage audit:
  - `stage_state_s1`: roundoff-level agreement.
  - `static_rhs_s1`: `max_abs = 5.354e-02`.
  - one-step checkpoint: `max_abs ~= 2e-05`.
  - ten-step checkpoint: `max_abs ~= 1e-04`.
- After the C++ static RHS fix:
  - `static_rhs_s1`: `max_abs = 3.789e-15`.
  - one-step checkpoint: `max_abs = 1.388e-17`.
  - ten-step GENEX GPU direct vs GeneJAX GPU direct passed with final
    electrons `max_abs = 1.861e-13`.

## Root Cause

Two active C++ GPU static RHS issues were identified:

1. The `is_compute` mask was applied only to the advective contribution,
   leaving hyperdiffusion and diffusion terms active outside the compute
   region. The Fortran implementation masks the full RHS.
2. `prefac_H2` was not mapped to device memory in the OpenMP target and
   OpenACC static RHS operator wrappers. This matters when nonlinear
   polarization is enabled.

The older `audit/genex-public` checkout also had a `hyp_y` sign mismatch in the
C++ static RHS. The newer development checkout under `audit/genex` already had
that sign corrected.

## Fix Locations

- Development checkout, patched directly:
  - `audit/genex/src/cxx/operators/op_rhs_vlasov_eq_static.hxx`
  - `audit/genex/src/cxx/operators/op_rhs_vlasov_eq_static_ompx.hxx`
  - `audit/genex/src/cxx/operators/op_rhs_vlasov_eq_static_acc.hxx`
- Public audit checkout, patched externally:
  - `cmake/genex_static_rhs_gpu_consistency.patch`
  - applied by `audit/cmake/use_audit_repositories.cmake`

## Physical Interpretation

The Fortran behavior is the reference for this audit. Outside the valid compute
region, the complete RHS should be zero. Letting diffusion-like terms survive
outside that mask changes the discrete operator and produces a real
CPU/GPU-consistency error rather than harmless floating-point drift.
