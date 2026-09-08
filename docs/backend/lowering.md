# Backend Lowering

Backend lowering turns validated backend-neutral contracts into backend-facing
records. The current implementation is still fake: it does not import JAX,
allocate devices, compile kernels, or execute communication.

## Current Records

- `BackendCapabilities`: declared backend support
- `LoweredArray`: payload, storage mode, axes, global shape, and local shape
- `LoweredState`: lowered distribution and fields
- `LoweredCommunicationAction`: halo, reduction, or gather action declaration
- `CommunicationSchedule`: ordered action steps for one stage
- `CommunicationTrace`: fake execution trace for scheduled actions
- `LoweredRuntimePlan`: backend-facing runtime metadata
- `ExecutableStage`: fake executable boundary

## Lowering Functions

- `lower_array_view(...)`
- `lower_dynamic_state(...)`
- `lower_runtime_plan(...)`
- `lower_communication_plan(...)`
- `schedule_communication_actions(...)`

`lower_communication_plan(...)` maps requirements to action records:

```text
HaloRequirement      -> halo_exchange
ReductionRequirement -> reduction
GatherRequirement    -> gather
```

## Boundary

Backend lowering owns backend-facing representation. Physics operators should
not know about JIT, device meshes, partition specs, or backend kernels.

The runtime handoff calls lowering only after stage boundary validation has
passed.
