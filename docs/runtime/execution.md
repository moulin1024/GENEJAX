# Runtime Execution Handoff

Runtime preparation connects immutable case/model configuration to lowered
backend execution bundles without leaking backend or physics internals into
`runtime.step` and `runtime.loop`.

## Preparation Sequence

```text
StaticModel + RunConfig + ExecutionSpec
  -> prepare_solver_resources            (genejax.timestep.preparation)
       -> SolverResources (field solver policy, caches, HYPRE/direct handles)
  -> lower_gyrokinetic_stage_bundle      (genejax.backend.jax.stage_bundle)
       -> GyrokineticRhsOperator + ShardingLayout + ExecutionPolicies
       -> JaxLoweredStageBundle (tiles, field_bridge, residual_register, comm schedule)
  -> BoundedRkRunner / FeLsrk54Runner / DirectRkRunner
  -> PreparedRun (RuntimePlan + SolverResources + reusable step callable)
```

## Key Records

- `ExecutionSpec` (`genejax.runtime.resources`): immutable specification of
  field solver, time-stepping scheme, sharding layout, memory mode, and
  observer/profiling switches.
- `SolverResources` (`genejax.runtime.resources`): run-owned field-solver
  handles and compiled caches scoped to one `PreparedRun` (no hidden global
  mutable state across runs).
- `PreparedRun` (`genejax.runtime.prepared_run`): pairs a `RuntimePlan`,
  `SolverResources`, and the prepared step callable; rejects stale models or
  mismatched collision inputs if reused improperly.
- `RunRetention` (`genejax.runtime.types`): controls whether intermediate
  states or events are kept in memory (defaults to streaming/no retained
  history to keep memory bounded).

## Layering Boundary

- `runtime.step` and `runtime.loop` remain backend-free: they invoke the
  injected step callable, emit `RuntimeEvent` records, and dispatch them to
  observers (`ProfilingObserver`, `TimingObserver`, output sinks).
- `timestep.preparation` and `backend.jax.stage_bundle` own resource assembly
  and lowering into `LoweredStageBundle`.
- Workflow entry points (`genejax.workflows.run_case`) wire `PreparedRun`
  together with file sinks and report serialization.
