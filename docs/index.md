# GeneJAX Solver Documentation

This site documents the GeneJAX solver in `src/genejax`. Install the repository
root and use `from genejax import RunRequest, run_case`, or the `genejax mesh`
and `genejax run` commands.

## Architecture Summary

GeneJAX is organized around a single unified lowering and execution pipeline:

- single-layer FCI mesh generation (`genejax.mesh`, `mesh_lvl_001`)
- immutable physics operators (`GyrokineticRhsOperator`) separated from
  sharding, memory policy, and backend lowering
- unified JAX lowering (`lower_gyrokinetic_stage_bundle` ->
  `JaxLoweredStageBundle`) over `PhiSpeciesSharding` (with single-device as a
  1-partition layout) and `RZSharding`
- HYPRE BoomerAMG/PCG field solves via XLA FFI (single-device and distributed
  MPI R–Z) with `direct` retained as a small-mesh verification oracle
- native JAX Pallas-Triton GPU kinetic kernels and 2N low-storage `fe-lsrk54`
  residual staging
- machine-checked Lean 4 proofs of discrete numerical invariants in `formal/`

## Core Runtime Shape

```text
CaseSpec
  -> ShardingSpec / ShardingLayout
  -> StaticModel
  -> GyrokineticRhsOperator -> LoweredStageBundle
  -> DynamicState
  -> Integrator / Runtime
  -> RuntimeEvent stream
  -> Observer
```

Production runs, profiling, memory measurement, and output writing share this
one runtime path. They differ by observers, not by duplicated execution flows.

## Main Design Constraint

The solver avoids expanding this product into copied function families:

```text
operator x solver x sharding x fusion x diagnostics
```

Physics operators, sharding layouts, solver policies, backend lowering,
steppers, and observers are separate variation axes.

## Reading Order

1. [Goals](overview/goals.md)
2. [Documentation Standard](overview/documentation_standard.md)
3. [Solver v1 Completion Plan](overview/solver_v1_completion_plan.md)
4. [Roadmap](overview/roadmap.md)
5. [Architecture](architecture/architecture.md)
6. [Package Map](architecture/package_map.md)
7. [Design Rules](architecture/design_rules.md)
8. [Data Model](model/data_model.md)
9. [Sharding](parallelism/sharding.md)
10. [Mesh Generation](mesh/overview.md)
11. [Field Solver](field_solver/overview.md)
12. [Backend Lowering](backend/lowering.md)
13. [Runtime Events](runtime/runtime_events.md)
14. [Open Questions](open_questions.md)

## Site Sections

- `overview/`: goals, v1 completion contract, runtime hardening, and roadmap
- `architecture/`: layering, package ownership, design rules, and formal
  verification bridge
- `model/`: case, static model, state, axes, storage, and policies
- `mesh/`: single-layer FCI mesh generation, artifact schema, and validation
- `field_solver/`: HYPRE XLA FFI field solves, direct oracle, and validation
- `parallelism/`: multi-axis sharding, bounded/minimum memory execution,
  collectives, and halos
- `operators/` & `kinetic/`: physics operator contracts, FCI stencils, and
  solver policies
- `timestep/`: coupled stage boundaries, RK4, FERK4, and FE-LSRK54 integration
- `runtime/`: lifecycle, events, observers, and reports
- `io/`: event and report serialization
- `backend/`: lowering protocols, communication lowering, and JAX/Pallas/HYPRE
  implementation
- `validation/`: GENEX audit oracles, circular MMS, fixtures, and architecture
  tests
- `manual/book/`: long-form bilingual design manual (English and Chinese)

```{toctree}
:maxdepth: 2
:caption: Overview

overview/goals
overview/documentation_standard
overview/solver_v1_completion_plan
overview/runtime_hardening
overview/roadmap
open_questions
```

```{toctree}
:maxdepth: 2
:caption: Architecture

architecture/architecture
architecture/package_map
architecture/design_rules
architecture/sutrax_verification_bridge
```

```{toctree}
:maxdepth: 2
:caption: Data Model

model/data_model
model/static_model
model/state_axes
model/state_storage
model/policies
```

```{toctree}
:maxdepth: 2
:caption: Mesh Generation

mesh/overview
mesh/pipeline
mesh/schema
mesh/validation
```

```{toctree}
:maxdepth: 2
:caption: Parallelism

parallelism/sharding
parallelism/data_ownership
parallelism/layout_resolution
parallelism/runtime_layout
parallelism/array_views
parallelism/communication_requirements
parallelism/collectives
parallelism/bounded_memory_execution
parallelism/fe_lsrk54
parallelism/minimum_memory
parallelism/rz_sharding
parallelism/vp_sharding
parallelism/mu_sharding
parallelism/redundant_field_solves
parallelism/grace_memory
```

```{toctree}
:maxdepth: 2
:caption: Operators And Solvers

math_ops/overview
math_ops/primitives
kinetic/overview
kinetic/rhs_contract
kinetic/terms
kinetic/communication
kinetic/skew_parallel_stencil
operators/operator_contracts
operators/field_equations
operators/solver_policies
field_solver/overview
field_solver/inputs
field_solver/ohm
field_solver/equations
field_solver/hypre
field_solver/native_direct
field_solver/stage
field_solver/placement
field_solver/validation
```

```{toctree}
:maxdepth: 2
:caption: Runtime

timestep/stage
timestep/stage_inputs
timestep/stage_boundary
timestep/rk
runtime/step_runner
runtime/execution
runtime/sharded_rk_lifecycle
runtime/lifecycle
runtime/runtime_events
runtime/observers
runtime/reports
```

```{toctree}
:maxdepth: 2
:caption: IO

io/events
io/reports
```

```{toctree}
:maxdepth: 2
:caption: Backend

backend/lowering
backend/communication
backend/jax
```

```{toctree}
:maxdepth: 2
:caption: Validation

validation/audit_oracles
validation/circular_mms
validation/fixtures
validation/architecture_tests
validation/ci
```

```{toctree}
:maxdepth: 1
:caption: Design Manual

manual/book/index.en
manual/book/index
```
