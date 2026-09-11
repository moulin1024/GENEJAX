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

Set `time_stepping_scheme = 'ferk4'` in `params_time_loop`. The prepared
runner supports GMG with single execution, JAX phi sharding, or the bounded
one-host phi/species mesh. The built-in
`--profile` observer currently supports RK4 only; external kernel timing can
instrument FERK4's shared callables.

The implementation follows `genex/src/timestep/ferk4_s.f90`:

The schedule below describes the legacy cached-RHS runner. Production single
and phi/species runs now default to a bounded runner that stores only field
history and recomputes RHS tiles. Its buffer budget, shared halo contract,
two-pass Ohm calculation, and optional endpoint cache are documented in
`docs/parallelism/bounded_memory_execution.md`.

- Complete the initial endpoint Ohm solve and RHS, then take three conventional
  RK4 startup steps to obtain four solved field endpoints.
- Extrapolate the fields from nodes `(-3, -2, -1, 0)` using cubic weights
  `(-5, 21, -35, 35)/16` at the half step and `(-1, 4, -6, 4)` at the full step.
- Reuse the cached endpoint RHS for stage 1; evaluate stages 2–4 with predicted
  fields. Reconstruct B_parallel moments at those stages when enabled.
- Solve Maxwell and Ohm once at the new endpoint and cache the completed RHS.
  Thus steady steps use four kinetic RHS evaluations and one solve of each
  field equation. Endpoint solves use the previous solved fields as the initial
  guess (the GENEX default).

History belongs to the prepared runner. Cold restarts rebuild it through three
RK4 startup steps, as GENEX does. A changed timestep or unrelated input state
also resets it; restart trajectories can differ from uninterrupted FERK4.
FERK4 uses the same owned-slice kernels and halo exchange as distributed RK4.
Benchmarks must warm up past the startup and first extrapolated step; five
warmup steps are used by the GPU validation.
