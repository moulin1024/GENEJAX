# Mesh Artifact Schema

The mesh artifact schema is the contract between preprocessing and runtime.

## Schema Goals

- preserve enough compatibility to validate against legacy `mesh.nc`
- expose structured metadata for future runtime layouts
- avoid making runtime code depend on implicit NetCDF group conventions
- keep generated products deterministic and auditable

## Initial Artifact Groups

The exact names remain open, but the first design should cover:

- global metadata
- R-Z topology
- structured R-Z topology sidecar
- phi grid
- velocity grids
- multigrid hierarchy
- magnetic field products
- field-line products
- interpolation maps
- parcon masks

## Compatibility Layer

The refactor may need to write a legacy-compatible `mesh.nc` during validation.
That compatibility writer is a boundary layer. Runtime design should consume
the documented artifact contract, not accidental legacy layout details.

## Runtime Metadata

The artifact should include explicit metadata needed by runtime planning:

- global axis sizes
- available structured views
- sparse map dimensions
- multigrid levels
- topology masks
- normalization attributes
- schema version

## Open Questions

- Is the first artifact exactly NetCDF, or a documented product model plus a
  NetCDF writer?
- Which legacy groups are compatibility-only?
- Which structured sidecar groups become first-class runtime inputs?
- How should schema versions be represented?
