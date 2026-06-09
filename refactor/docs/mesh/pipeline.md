# Mesh Generation Pipeline

This page defines the mesh generation pipeline.

## Pipeline

```text
resolve request
  -> read parameters
  -> read equilibrium
  -> build equilibrium reference
  -> build R-Z topology
  -> build phi and velocity grids
  -> build multigrid hierarchy
  -> build per-plane geometry products
  -> build map matrices and parcon masks
  -> write mesh artifact
  -> write validation report
```

## Stage Responsibilities

### Resolve Request

Owns user intent and path resolution:

- parameters path
- equilibrium path
- output mesh path
- selected phi planes
- backend policy for geometry product generation

This belongs to `mesh` request design, not CLI argument parsing.

### Read Parameters

Reads only the parts of the input configuration required for mesh generation:

- geometry dimensions
- velocity grid dimensions
- normalization references
- equilibrium case/path
- topology and multigrid settings

### Read Equilibrium

Produces a backend-neutral equilibrium reference. It should isolate file-format
details from geometry product construction.

### Build Topology

Produces the R-Z mesh topology and masks:

- R/Z point coordinates
- active, boundary, ghost, and filler masks
- Cartesian sidecar indexing
- buffer-zone metadata

### Build Geometry Products

Produces deterministic geometry products per phi plane:

- magnetic field products
- field-line lengths
- field interpolation maps
- parcon masks
- map CSR data

### Write Artifact

Writes the mesh artifact using the documented schema. The writer should not own
the physics algorithms that produced the data.

## Design Rule

Each stage should have a contract that can be validated independently. The
pipeline should not become one large function that mixes path resolution,
equilibrium parsing, topology generation, product construction, NetCDF writes,
progress reporting, and validation.

## Current Implementation Boundary

The first implementation lives under `genejax_refactor.mesh`:

- `pipeline.py`: orchestration only
- `topology.py`: R-Z topology
- `products.py`: geometry product bundle
- `artifact/schema.py`: NetCDF schema creation
- `artifact/writers.py`: NetCDF product writes
- `validation/compare.py`: oracle NetCDF comparison

This is intentionally split along the pipeline stages above, rather than kept
as a single build-mesh workflow module.
