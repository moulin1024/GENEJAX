# Architecture

The solver is organized around one runtime pipeline and a small event surface.
Execution modes such as running, profiling, and memory measurement are observers
of the same pipeline rather than separate implementations.

## Runtime Boundary

```text
CaseSpec
    resolves input files and user intent

StaticModel
    owns immutable geometry, velocity, species, numerical configuration, and
    requested sharding

State
    owns global-shape dynamic arrays and scalar time metadata

Runtime
    resolves sharding, builds the executable stepper, and advances State

RuntimeEvent
    reports lifecycle and step progress to observers
```

## Layering Rules

- `io` modules parse external file formats into typed records.
- `model` modules hold backend-neutral physics data.
- `sharding` modules define global axes, requested partitioning, and resolved
  runtime layouts.
- `runtime` lowers backend-neutral data into executable arrays and steppers.
- `observers` consume events and may write output, timing reports, or memory
  reports.
- CLI modules only parse arguments and connect these pieces.

## Parallelism Boundary

Sharding is part of the top-level runtime contract. A one-process run is a
`ShardingSpec` with one partition, not a different serial architecture.

The initial public state axes are:

```text
distribution: phi, species, mesh, v_parallel, mu
fields:       phi, mesh
```

The runtime must receive and report a resolved `RuntimeLayout` before state
allocation, compilation, stepping, output, or profiling.

## Operator And Lowering Boundary

The solver separates physical meaning from execution strategy:

```text
Physics Operator
    describes mathematical intent and named inputs/outputs

RuntimeLayout
    describes global axes, local shards, halo needs, and collectives

Backend Lowering
    turns operator + layout + policies into executable code
```

Physics APIs should not grow execution-specific suffixes such as `sharded`,
`spmd`, `window`, `chunk`, or backend names. Those variants belong in
`RuntimeLayout`, policies, and backend lowering.

The intended shape is:

```text
operator = build_gyrokinetic_rhs_operator(model)
layout = PhiSpeciesSharding.single_device(...) | PhiSpeciesSharding.build(...) | RZSharding.from_request(...)
lowered = lower_gyrokinetic_stage_bundle(model, resources=resources, layout=layout, operator=operator, policies=policies)
state = integrator.step(plan, state)
```

Low-storage integrators (`BoundedRkRunner`, 2N `FeLsrk54Runner`) use linear buffer
ownership (`donate_argnums` + `consumes_distribution=True`, guarded by `run_steps`)
so GPU memory remains bounded without violating referential transparency or layout
naturality.

This keeps the runtime from expanding the product of:

```text
operator x solver x sharding x fusion x diagnostics
```

into separate hand-written function families.

## Package Shape

The implementation is organized into focused responsibility packages:

```text
case          input intent and path resolution
equilibrium   2D numerical equilibrium splines and vessel polygons
mesh          single-layer FCI mesh generation and NetCDF schema
numerics      velocity quadrature, B-splines, and RK integrators
model         backend-neutral physics records and execution policies
state         dynamic global-state contract
math_ops      pure array stencils, interpolation, and quadrature
kinetic       kinetic physics terms, Vlasov, and BGK collision operators
field_solver  field-equation adapters, single-layer assembly, and direct oracle
operators     backend-neutral physics operators (GyrokineticRhsOperator)
timestep      time integration (RK4, FERK4, FE-LSRK54) and stage boundaries
sharding      axes, shard ranges, RZ graph partitions, layouts, collectives
backend       lowering protocols and JAX/Pallas-Triton/HYPRE XLA FFI backend
runtime       planning, execution lifecycle, prepared runs, event stream
observers     event consumers for timing, profiling, and memory
io            parameter files, NetCDF/HDF5 state I/O, and report serializers
workflows     high-level run_case and mesh-generation orchestration
cli           argument parsing only
```

Files are allowed to be small, but packages should not be created merely to
hide uncontrolled growth. A package must represent one responsibility or one
variation axis.

Package README files document their implementation contracts.

## Validation boundary

Production correctness is checked against GENEX reference artifacts and
manufactured solutions. Validation code may read fixtures; runtime code must
not depend on retired solver modules.
