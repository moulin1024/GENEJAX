# timestep

Owns time integration composition.

Allowed responsibilities:

- RK stage structure
- state update formulas
- step diagnostics aggregation vocabulary
- fusion policy names without backend lowering

Forbidden responsibilities:

- field solver implementations
- collision kernels
- output/profile/memory observers
- sharding-specific algorithm copies
- importing legacy `genejax`

## FERK4

Set `time_stepping_scheme = 'ferk4'` in `params_time_loop`. All production HYPRE
runs (`rk4`, `ferk4`, `fe-lsrk54`) share one unified `LoweredStageBundle` path across
single-device (1-partition layout) and multi-device `phi_species` / `rz` meshes,
with `--profile` and `GENEJAX_TIMING=1` attached as observers (`ProfilingObserver` /
`TimingObserver`).

The implementation follows `genex/src/timestep/ferk4_s.f90` on `BoundedRkRunner`
(storing only field history and recomputing RHS tiles by default, with optional
endpoint RHS caching via `--cache-endpoint-rhs`; see
`docs/parallelism/bounded_memory_execution.md`):

- Complete the initial endpoint Ohm solve, then take three conventional RK4 startup
  steps to obtain four solved field endpoints.
- Extrapolate the fields from nodes `(-3, -2, -1, 0)` using cubic weights
  `(-5, 21, -35, 35)/16` at the half step and `(-1, 4, -6, 4)` at the full step
  (machine-verified in `formal/Formal/TimeIntegration.lean`).
- Evaluate stages 1–4 with predicted fields (or reuse the optional cached endpoint
  RHS at stage 1). Reconstruct `B_parallel` moments at internal stages when enabled.
- Solve Maxwell and Ohm once at the new endpoint, using the previous solved fields
  as the initial guess (the GENEX default).

History belongs to the prepared runner. Cold restarts rebuild it through three
RK4 startup steps, as GENEX does. A changed timestep or unrelated input state
also resets it; restart trajectories can differ from uninterrupted FERK4.
Benchmarks must warm up past the startup and first extrapolated step; five
warmup steps are used by the GPU validation.

## FE-LSRK54

Select `time_stepping_scheme = 'fe-lsrk54'` with `memory_mode='minimum'`
or explicit `memory_mode='bounded'`
and no endpoint RHS cache. `FeLsrk54Runner` uses the Carpenter--Kennedy
five-stage, fourth-order two-register recurrence (`FeLsrk54Integrator`), including
its three startup steps. Intermediate fields are extrapolated at the CK54 stage
times once four solved endpoints are available. This is a distinct integrator,
not a storage-only transformation of FERK4.

The runner consumes its input distribution through linear buffer ownership
(`donate_argnums` and `consumes_distribution=True`). Retaining past step results
is rejected by `run_steps`; synchronous snapshots can be written in the step
callback. The optional `GENEJAX_LSRK_RESIDUAL_STORAGE=pinned_host` keeps the 2N
residual register in JAX pinned host memory (`PallasHostResidualStage`) and streams
bounded device planes without C++/CUDA FFI. See `docs/parallelism/fe_lsrk54.md`
for ownership, stability, validation, memory measurements, and launch instructions.
