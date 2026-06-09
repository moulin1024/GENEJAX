# Mesh Generation

Mesh generation is the first design domain for the standalone refactor. This
domain corresponds to the legacy `genejax.mesh` / `genejax.workflows.build_mesh`
path, but the new design should not copy the legacy module shape.

## Goal

Produce a runtime mesh artifact from:

- case parameters
- numerical equilibrium data
- mesh topology settings
- velocity grid settings
- geometry product policies

The output is a documented mesh product consumed by runtime initialization and
field solvers.

## Non-Goals

- No runtime stepping.
- No kinetic state initialization.
- No field solve execution.
- No direct dependency on legacy `genejax`.
- No hidden dependence on a previous serial-only architecture.

## First Design Boundary

```text
MeshRequest
  -> EquilibriumReference
  -> MeshTopology
  -> GeometryProducts
  -> MeshArtifact
  -> MeshValidationReport
```

The exact record names are placeholders. The important boundary is that mesh
generation produces a stable artifact and validation report before runtime code
exists.

## Relation To Runtime Sharding

Mesh generation is not itself the runtime sharding implementation, but it must
preserve enough global axis and topology metadata for runtime layout planning.

In particular, the mesh artifact should make these facts explicit:

- number of phi planes
- R-Z point indexing and structured sidecar metadata
- velocity grid sizes and quadrature metadata
- multigrid hierarchy metadata
- field-map sparsity and interpolation metadata

Runtime sharding should consume this metadata instead of rediscovering it from
ad hoc NetCDF group conventions.
