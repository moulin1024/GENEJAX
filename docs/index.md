# GeneJAX Solver Documentation

This site documents the GeneJAX solver in `src/genejax`. Install the repository
root and use `from genejax import RunRequest, run_case`, or the `genejax mesh`
and `genejax run` commands.

## Current Phase

The solver is in an incremental implementation phase:

- documentation remains the contract before code grows
- independently validated slices are implemented behind narrow package
  boundaries
- GENEX fixtures are the production audit oracle
- GENEX fixtures and manufactured solutions are the numerical oracles
- sharding remains part of the top-level design from day one

## Core Runtime Shape

```text
CaseSpec
  -> ShardingSpec
  -> StaticModel
  -> State
  -> Runtime
  -> RuntimeEvent stream
  -> Observer
```

Production runs, profiling, memory measurement, and output writing must share
this one runtime path. They differ by observers, not by duplicated execution
flows.

## Main Design Constraint

The solver must not expand this product into copied function families:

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
12. [Runtime Events](runtime/runtime_events.md)
13. [Open Questions](open_questions.md)

## Site Sections

- `overview/`: goals, project phase, and documentation bar
- `architecture/`: layering, package ownership, and design rules
- `model/`: case, static model, state, axes, and policies
- `mesh/`: mesh generation design, artifact schema, and validation
- `field_solver/`: HYPRE field-equation solves, direct oracle, and validation
- `parallelism/`: sharding, layouts, collectives, and halos
- `operators/`: physics operator contracts and solver policies
- `timestep/`: coupled stage orchestration and future stepper integration
- `runtime/`: lifecycle, events, and observers
- `io/`: serialization and future external sinks
- `backend/`: lowering boundaries and JAX-specific design
- `validation/`: GENEX audit policy, migration-regression fixtures, and
  architecture tests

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
```

```{toctree}
:maxdepth: 2
:caption: Data Model

model/data_model
model/static_model
model/state_axes
model/state_storage
model/state_allocation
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
operators/operator_contracts
operators/field_equations
operators/solver_policies
field_solver/overview
field_solver/inputs
field_solver/ohm
field_solver/equations
field_solver/hypre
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
backend/adapter
backend/communication
backend/local_adapter
backend/local_execution
backend/executable
backend/jax
```

```{toctree}
:maxdepth: 2
:caption: Validation

validation/audit_oracles
validation/circular_mms
validation/fixtures
validation/architecture_tests
```
