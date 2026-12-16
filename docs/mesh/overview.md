# Mesh Generation

Mesh generation builds single-layer, GENEX-compatible FCI geometry artifacts
through `genejax.mesh.pipeline.generate_mesh_nc` and the `genejax mesh`
command.

## Goal

Produce a deterministic, auditable NetCDF mesh artifact (`mesh.nc`) from:

- case parameters (`params_in.txt`)
- 2D numerical magnetic equilibrium data (NetCDF)
- R–Z Cartesian spacing and domain masks
- velocity grid and quadrature settings (`vp`, `mu`)
- geometry backend policy (`numpy` or `cupy`)

The resulting artifact is consumed by runtime initialization, kinetic FCI
stencils, and the HYPRE / direct field solvers.

## Non-Goals

- No runtime time stepping or kinetic state initialization.
- No field solve execution or multi-level GMG hierarchy construction (GeneJAX
  generates only the single finest R–Z layer `mesh_lvl_001`).
- No dependence on external Fortran/PARALLAX executables at runtime.

## Pipeline Boundary

```text
params_in.txt + equilibrium.nc
  -> NumericalEquilibriumReference   (genejax.equilibrium.reference)
  -> mesh_cart_topology              (genejax.mesh.topology)
  -> EquilibriumMeshProducts         (genejax.mesh.products)
  -> mesh.nc                         (genejax.mesh.artifact.{schema,writers})
  -> MeshComparison                  (genejax.mesh.validation.compare)
```

## Relation To Runtime Sharding

The mesh artifact exposes global axis sizes and geometry metadata needed by
runtime layout resolution (`PhiSpeciesSharding` and `RZSharding`):

- number of toroidal planes (`dim_phi`) and R–Z points (`dim_RZ`)
- compressed R–Z point indexing (`RZ_grid`) and dense Cartesian sidecar
  metadata (`RZ_grid_structured`)
- velocity grid coordinates (`vp_grid`, `mu_grid`)
- single-layer point classification (`pinfo`, `district`, `index_neighbor`)
  under `multigrid/multigrid_plane001/mesh_lvl_001`
- sparse 1-based CSR field-line interpolation maps (`map_matrices/`) and
  parallel-connection masks (`parcon/`)
