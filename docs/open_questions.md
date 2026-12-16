# Open Questions

This page tracks genuinely open design decisions for post-v1 evolution.

## Parallelism & Sharding

- **Combined `vp + rz` sharding**: `RZSharding` currently rejects combined
  `vp_partitions > 1` and `rz_partitions > 1`. What halo-scheduling and
  field-team layout makes joint velocity + spatial partitioning worthwhile on
  large multi-node runs?
- **Sharded checkpoint I/O for `RZSharding` and multi-host `phi_species`**:
  how should packed RZ ownership metadata be encoded cleanly in NetCDF
  checkpoints so `run_case` output/restart works transparently across arbitrary
  multi-host `phi_species` and `rz` partitions?
- **Production launcher integration**: should Slurm/MPI coordinator setup remain
  strictly in CLI/launch scripts or expose a dedicated cluster-harness helper
  alongside `backend.jax_process.initialize_jax_distributed`?

## Operators & Solvers

- **Skew-symmetric parallel stencil (`GENEJAX_PARALLEL_STENCIL=skew`)**:
  what long-time turbulence conservation and convergence benchmarks are needed
  before deciding whether `skew` should be supported in the Pallas-Triton GPU
  fused path?
- **Common solver diagnostics**: which diagnostic fields should be guaranteed
  identical across HYPRE (`BoomerAMG/PCG`) and `direct` field solvers in
  runtime reports?

## Runtime & Observers

- **Failure reporting in observers**: what minimal failure-event payload should
  observers record on mid-run divergence or non-finite steps without taking
  control of execution flow?
- **Prescribed sources on sharded layouts**: should `source_factory` remain
  single-layout only or accept sharded coordinate callbacks for distributed MMS
  verification?
