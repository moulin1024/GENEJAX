# Mesh Generation Pipeline

`genejax.mesh.pipeline.generate_mesh_nc` orchestrates preprocessing in modular
stages so topology, field-line tracing, map construction, NetCDF I/O, and
validation remain independently testable.

## Pipeline

```text
resolve inputs & geometry backend (numpy | cupy)
  -> read RunConfig (genejax.io.params)
  -> read 2D equilibrium & build B-spline reference (genejax.equilibrium.reference)
  -> build single-layer R-Z Cartesian topology & masks (genejax.mesh.topology)
  -> create base mesh.nc schema & grids (genejax.mesh.artifact.schema)
  -> trace field lines & build CSR maps / derived geometry (genejax.mesh.products)
  -> write per-plane / axisymmetric products & buffer zones (genejax.mesh.artifact.writers)
  -> optional oracle comparison (genejax.mesh.validation.compare)
```

## Stage Responsibilities

### Request & Backend Resolution (`cli/mesh.py`, `mesh/backend.py`)

Resolves parameters, equilibrium, output mesh paths, selected phi planes, and
the geometry backend (`numpy` or `cupy`) via `resolve_geometry_backend`.

### Equilibrium Reference (`equilibrium/reference.py`, `numerics/bspline.py`)

Loads the 2D numerical equilibrium NetCDF file, applies `flip_z` conventions,
and builds a 2D B-spline interpolant (`scipy`, `parallax-numpy`, or
`parallax-cupy`) with divertor/vessel polygons and local flux regions.

### Single-Layer R–Z Topology (`mesh/topology.py`)

Selects active Cartesian points inside the plasma domain, classifies inner
(`pinfo=1`), boundary (`pinfo=2`), and ghost (`pinfo=3`) points, corrects
boundary districts, builds the 5×5 `index_neighbor` stencil table, and orders
points consistently for both compressed and structured sidecar views. No coarse
multigrid levels are built.

### Geometry Products & Field-Line Maps (`mesh/tracing.py`, `mesh/mapping.py`, `mesh/products.py`)

For each unique plane (once and broadcast for axisymmetric equilibria):

- evaluates magnetic fields (`absB`, `normb_R`, `normb_Z`, `normb_tor`, `psi`,
  `rho`, `theta`) and finite-difference curvature/metric derivatives
- traces magnetic field lines by `+/- dphi` and `+/- 2*dphi` using
  fixed-step classical RK4
- builds cubic Lagrange interpolation maps in 1-based CSR form (`map_matrices/`)
- constructs `not_in_target`, `maps_on_mesh`, and `parcon_*` masks

### Artifact Writing (`mesh/artifact/schema.py`, `mesh/artifact/writers.py`)

Creates the NetCDF groups (`RZ_grid`, `RZ_grid_structured`, `phi_grid`,
`vp_grid`, `mu_grid`, `multigrid/multigrid_plane001/mesh_lvl_001`,
`magnetic_field`, `parcon`, `map_matrices`), writes plane products and
`buf_zone` masks, and sets flux normalization attributes (`psi_norm_fac`,
`psi_lo`, `psi_up`, `absB_max`).

### Validation (`mesh/validation/compare.py`, `cli/mesh_audit.py`)

`compare_mesh_files` recursively verifies dimensions, attributes, groups, and
numerical tolerances against a reference `mesh.nc` artifact.
