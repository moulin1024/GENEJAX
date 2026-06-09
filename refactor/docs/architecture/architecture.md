# Architecture

The refactor is organized around one runtime pipeline and a small event surface.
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

The refactor separates physical meaning from execution strategy:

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
operator = StaticRhs(model)
layout = RuntimeLayout(sharding)
lowered = backend.lower(operator, layout, policies)
state = stepper.apply(lowered, state)
```

This keeps the runtime from expanding the product of:

```text
operator x solver x sharding x fusion x diagnostics
```

into separate hand-written function families.

## Package Shape

The top-level implementation starts as placeholder packages for these
responsibility groups:

```text
case        input intent and path resolution
model       backend-neutral physics and numerics records
state       dynamic global-state contract
operators   backend-neutral physics operators
timestep    time integration composition
sharding    axes, shard ranges, layouts, collectives
backend     lowering to executable implementations
runtime     planning, execution lifecycle, event stream
observers   event consumers for output, profile, memory
io          external file formats
cli         argument parsing only
```

Files are allowed to be small, but packages should not be created merely to
hide uncontrolled growth. A package must represent one responsibility or one
variation axis.

During the design-only phase, package README files are the source of truth. Code
inside those packages should remain absent or placeholder-only until the design
is reviewed.

## Legacy Boundary

The legacy implementation may be used to generate fixture data and reference
reports. The refactor source package must not import it. Validation against
legacy behavior should happen through files, subprocesses, or checked-in
fixtures.
