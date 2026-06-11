# Sharded RK Lifecycle

The sharded RK lifecycle is the first end-to-end runtime proof that communication
is triggered at every RK stage boundary.

## Current Flow

```text
stage state
  -> prepared rank executions
  -> local communication actions
  -> AppliedCommunicationContext
  -> StageCommunicationReport
  -> stage evaluator
  -> RK state update
```

`runtime.step_sharded_kinetic_field_rk(...)` keeps backend communication in the
runtime layer. It accepts an injectable communication runner; the default is
the local runner, while tests can inject the JAX runner. Timestep and physics
code receive typed stage-facing context and do not import backend adapters.

Each RK stage record keeps both the applied communication context consumed by
the stage evaluator and a compact audit report. The report answers:

- which actions were required
- which actions were executed
- what output storage/shape each adapter result produced
- which stage-facing communication slots were populated

## Current Support

- local backend is the default proof runner
- JAX runner can be injected for backend-array communication smoke tests
- one communication application per RK stage
- per-stage communication audit reports
- local sharded RK4 result is checked against a single-process RK4 reference on
  deterministic fixtures, including uneven `phi` splits
- the same reference check also runs through `RuntimePlan`, `ShardingSpec`,
  `ProcessInfo`, `prepare_execution(...)`, and the real stage input builder
- static Vlasov and collision plans can declare halo/reduction requirements
- gather/halo/reduction results represented by `AppliedCommunicationContext`
- stage input builder applies the context before physics terms consume data
- `run_case(..., sharding="phi"|"vp"|"mu"|"sp")` now uses single-axis
  splitting, per-stage gather or source-reduce, primary-writer materialization,
  and the same output/report path as single-process runs. GMG is the default
  sharded field solver; direct remains an explicit audit/debug option.
- `run_case(..., distributed_backend="jax")` uses the same stage lifecycle with
  JAX-backed communication payloads
- `RunRequest.jax_mode="distributed"` records real JAX process index/count and
  primary-writer status in the runtime report; only process `0` writes outputs
- `RunRequest.jax_mode="distributed"` now enters a process-local field-solve runtime
  branch: the loop state stores only this process's shard, and output
  materialization rebuilds a global primary-writer state
- prepared reference tests can call the real `evaluate_kinetic_field_stage`
  orchestration with fake field-solver hooks
- a real-field-stage smoke test runs the sharded RK lifecycle with the migrated
  Ohm adapter and GMG field stage while keeping kinetic RHS terms simplified
- the real-field-stage smoke now includes a nonzero collision relaxation variant,
  the first nonzero kinetic subterm in the sharded RK path
- the same smoke path also includes a nonzero static Vlasov `vp_advection`
  variant with precomputed `dfdvp`, avoiding halo exchange for this step
- a static Vlasov `phi_advection` variant now exercises clipped halo exchange
  before the field-solver gathers, then feeds the halo-visible distribution into
  the static Vlasov inputs consumed by the real stage evaluator

## Reference Slice

The first vertical slice uses a deterministic injected RHS rather than full
physics. The sharded path gathers rank-local `phi` shards before every RK stage,
the injected stage evaluates the RHS from the gathered global input, and the
final state is compared with a single-process RK4 reference using the same RHS
and state-update rule.

This proves the communication lifecycle preserves RK4 state semantics before
real kinetic-field terms are wired into the sharded path.

The prepared-execution reference slice removes hand-written executable fixtures.
Each RK stage builds rank executions through runtime preparation, lets the stage
input builder aggregate field-solver communication requirements, and then runs
the same deterministic RHS from the gathered field-solver input. This keeps the
physics fake while exercising the real orchestration path.

The prepared stage-evaluation slice then replaces the hand-written stage output
with `evaluate_kinetic_field_stage(...)`. Static Vlasov and collision are wired
to produce zero RHS, fake Ohm/field-solver hooks provide a deterministic `epar`,
and the real induction/full-RHS composition produces the same RK4 reference
answer. This proves runtime communication can feed the real stage orchestration
boundary before full field-solver physics is enabled.

The real-field-stage smoke slice keeps the same runtime and communication path
but uses the default Ohm adapter and `solve_field_stage(...)` on a small annulus
GMG fixture. It checks finite field outputs, Ohm diagnostics, finite RK state,
and per-stage gather reports. This is a smoke test for the field-solver bridge,
not a full sharded physics validation.

The collision relaxation variant sets
`collision_target = distribution + constant` and a nonzero collision frequency.
It verifies that `pre_dynamic.collision` is nonzero and equal to the relaxation
contribution, and that `full.total = pre_dynamic.pre_dynamic + dynamic.dynamic`
while the real field stage still runs.

The static Vlasov `vp_advection` variant supplies a known `dfdvp` and constant
advection coefficient. It verifies that `pre_dynamic.static` is nonzero and
equal to `-vp_advection * dfdvp`, while preserving the same field-stage and full
RHS composition checks. This deliberately does not exercise halo exchange yet.

The static Vlasov `phi_advection` variant supplies a known `dfdphi`, constant
phi-advection coefficient, and
`StaticVlasovPlan(include_phi_advection=True, phi_halo_width=2,
phi_halo_boundary="none")`. That plan adds `halo_exchange` to the stage
communication actions before the field-solver gathers. The test verifies halo
outputs are present, the stage's static Vlasov inputs consume the halo-visible
distribution, the static RHS equals `-phi_advection * dfdphi`, and full-RHS
composition remains intact.

## Pending Work

- single-process reference comparison on larger fixtures and longer runs
- fully local RHS term evaluation without compatibility full-distribution
  materialization
- R-Z domain decomposition for the field mesh
- distributed field solve instead of owner/global solve
- periodic halo exchange in sharded RK tests
