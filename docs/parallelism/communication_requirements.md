# Communication Requirements

Communication requirements are backend-neutral declarations. They describe what
an operator needs, not how a backend executes it.

## Requirement Records

Current records:

- `HaloRequirement`: axis, halo width, and boundary mode
- `ReductionRequirement`: axis and reduction operation
- `GatherRequirement`: axis and gather target
- `CommunicationPlan`: ordered tuple of requirements

Helper constructors:

- `requires_halo(axis, width, boundary="periodic")`
- `requires_reduction(axis, operation="sum")`
- `requires_gather(axis, target="all")`
- `combine_requirements(...)`

`combine_requirements` preserves first occurrence order and removes duplicate
requirements.

## Boundary

This layer does not exchange halos, run collectives, allocate communication
buffers, or import backend libraries.

Physics, math, kinetic, and field-solver code may eventually declare
requirements. Backend lowering is responsible for deciding whether and how to
execute them.

The first implemented declaration channel is kinetic term communication:

```text
kinetic subterm contract
  -> CommunicationPlan
  -> combine_kinetic_term_communication
  -> KineticFieldStageInputs.communication_plan
  -> KineticFieldStageDiagnostics.communication_plan
  -> backend lowering in a future phase
```

Stage input construction aggregates kinetic term plans, field-solver placement,
runtime shard context requirements, and per-stage overlays before producing
`KineticFieldStageInputs.communication_plan`.

Runtime preparation can also attach a communication plan to
`RuntimeShardContext`; this is one of the aggregation inputs.

Field-solver placement has its own declaration helper:

```text
FieldSolverPlacement + ShardingLayout
  -> field_solver_communication_plan
  -> GatherRequirement(...)
```

This is used to describe the current single-GPU field-solver path: sharded
field axes must be gathered to the solver process, and returned global fields
must be made visible to shards.

## Supported Values

Halo boundary modes:

- `periodic`
- `clamped`
- `none`

The local data-movement harness currently supports clipped halo exchange for
`clamped` and `none`. `periodic` remains unsupported in the local v1 adapter and
must fail fast.

The sharded RK real-field-stage smoke tests exercise clipped halo exchange via
static Vlasov `phi_advection`. This verifies the vertical path:

```text
StaticVlasovPlan
  -> HaloRequirement
  -> lowered halo_exchange action
  -> local data movement
  -> AppliedCommunicationContext.halo_distribution_by_rank
  -> static_inputs.distribution
  -> build_static_vlasov_rhs(...)
```

The tested halo is clipped with `boundary="none"` and width 2. Periodic halo
exchange is intentionally still a pending backend feature.

Reduction operations:

- `sum`
- `max`
- `min`

The local data-movement harness currently supports these operations by
gathering rank-local shards into a global payload and reducing over the declared
axis. This is a contract proof, not a real distributed collective.

Gather targets:

- `all`
- `process`
- `root`
