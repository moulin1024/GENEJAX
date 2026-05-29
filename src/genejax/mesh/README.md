# Refactor Geometry

This package implements geometry products derived from magnetic equilibria.
Equilibrium file parsing and magnetic-field evaluation live in
`genejax.equilibrium`; geometry consumes those objects to build domains, metric
fields, field-line products, maps, masks, and PARALLAX-compatible mesh
products.

The supported data flow is:

```text
genejax.equilibrium.NumericalEquilibrium2D
        |
        v
NumericalEquilibrium2D
        |
        v
DomainGrid
        |
        v
GeometryFields
```

Example:

```bash
python - <<'PY'
from pathlib import Path
from genejax.equilibrium import read_numerical_equilibrium_2d
from genejax.mesh import build_domain_grid, sample_domain_geometry

eq = read_numerical_equilibrium_2d(Path("data/tcv/TCV-X21.nc"))
domain = build_domain_grid(eq, spacing=0.05, ghost_layers=2)
geometry = sample_domain_geometry(eq, domain)
print(eq.psi_zr.shape, domain.active_mask.sum(), geometry.abs_b_max)
PY
```

This package intentionally does not try to be a generic EFIT abstraction yet.
It treats the current NetCDF groups `Magnetic_geometry`, `Psi_limits`,
`Grid_limits`, `divertor_polygon`, and `exclusion_polygon` as the input
contract.

## Mesh Generation

Generate a GENEX/PARALLAX-compatible `mesh.nc` from a case namelist:

```bash
python -m genejax.mesh params_in.txt
```

The command reads `equi_numerical_params.path_to_netcdf` from the namelist,
resolves it relative to the namelist directory, and writes `mesh.nc` next to
the namelist by default. For GENEX-style cases where `path_to_netcdf = "."`,
the equilibrium file is inferred as `<equilibrium_case>.nc` in that directory.

Equivalent installed console scripts are available:

```bash
genejax.mesh params_in.txt
genejax-mesh params_in.txt
```

Useful overrides:

```bash
python -m genejax.mesh params_in.txt \
  --equilibrium TCV-X21.nc \
  --output-mesh mesh.nc \
  --backend numpy
```

## Precision Audit

Compare the refactor initialization against the historical
`equilibria/domain.py` implementation:

```bash
python -m genejax.mesh.audit \
  --input data/tcv/TCV-X21.nc \
  --spacing 0.05 \
  --ghost-layers 2 \
  --output-dir /tmp/tcv_equilibria_audit
```

The command writes `precision_audit.json` with per-field `max_abs`, `max_rel`,
and `allclose` results. Integer and boolean fields are checked for exact
equality. Use `--atol` and `--rtol` to change the default `1e-12` tolerance.

To also write the refactor arrays for manual inspection:

```bash
python -m genejax.mesh.audit \
  --input data/iter/ITER_q10.nc \
  --spacing 0.05 \
  --ghost-layers 2 \
  --output-dir /tmp/iter_equilibria_audit \
  --write-arrays
```

## PARALLAX Alignment

The package also owns the end-to-end audit from a numerical equilibrium file to
the equilibrium-derived products dumped in a GENEX/PARALLAX `mesh.nc`:

```text
TCV-X21.nc / ITER_q10.nc
        |
        v
NumericalEquilibriumReference
        |
        v
PARALLAX-compatible fields, field-line traces, map CSR, and parcon masks
        |
        v
machine-precision comparison against mesh.nc
```

The implementation lives in the geometry package, not in the audit script:

- `parallax_bspline.py`: JAX implementation aligned with PARALLAX
  `bspline-fortran` knot/evaluation behavior.
- `mesh_products.py`: canonical `EquilibriumMeshProducts` bundle for downstream
  solver initialization.
- `parallax_mapping.py`: one-plane mesh lookup and PARALLAX-compatible
  interpolation map CSR construction.
- `tracing.py`: fixed-step field-line tracing over equilibrium fields.
- `audit.py`: package-level `parallax_mesh_audit()` API that compares fields,
  derived geometry, field-line lengths, mapping matrices, `not_in_target`,
  `maps_on_mesh`, and `parcon_*`.

`tools/genex_parallax_audit.py` is only a CLI wrapper around this API.  It reads
`mesh.nc`, compares dumped arrays, and writes JSON statistics.

Canonical TCV-X21 audit command:

```bash
python tools/genex_parallax_audit.py \
  --mesh data/audit_ref/default/mesh.nc \
  --equilibrium data/audit_ref/default/TCV-X21.nc \
  --params data/audit_ref/default/params_in.txt \
  --output data/audit_ref/reports/parallax_audit_jax.json \
  --rk4-substeps 1 \
  --spline-backend parallax-numpy
```

The geometry package intentionally reads the mesh topology from `mesh.nc` for
this audit.  Its boundary is the deterministic product layer derivable from the
equilibrium geometry and an R/Z mesh plane; velocity grids, kinetic state, field
matrix assembly, right-hand sides, and linear solves belong to later layers.

Downstream code should consume the canonical product object rather than calling
the lower-level helpers directly:

```python
from netCDF4 import Dataset
from genejax.mesh import (
    build_equilibrium_mesh_products,
    read_equilibrium_reference_for_mesh,
)

reference = read_equilibrium_reference_for_mesh(
    "data/audit_ref/default/TCV-X21.nc",
    l_ref=1.0,
    b_ref=1.0,
    spline_backend="parallax-numpy",
)
with Dataset("data/audit_ref/default/mesh.nc") as mesh:
    products = build_equilibrium_mesh_products(
        mesh=mesh,
        reference=reference,
        intorder=3,
        rk4_substeps=1,
    )
```

`EquilibriumMeshProducts.fieldline_lengths` stores the raw reconstructed
field-line lengths.  The audit layer applies GENEX's zero-filled dump convention
only while comparing against `mesh.nc`.
