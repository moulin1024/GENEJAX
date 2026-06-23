# Runtime Preprocessing

This package owns host-side generation of files consumed by the runtime.

It is intentionally independent of execution backends:

- no JAX runtime kernels
- no time stepping
- no state-dependent computation

The current apps are:

- `python -m genejax.mesh`: generate a GENEX/PARALLAX-aligned `mesh.nc` from a runtime namelist
- `python -m genejax.run`: run the RK4 time loop and write GENEX-style `part_*` outputs

Mesh generation defaults to the NumPy path.
The CuPy path uses a PARALLAX-compatible CuPy B-spline evaluator for field-line
RK tracing, accelerates map/parcon CSR post-processing, and builds the full
runtime distribution `f` on the GPU before copying it back to the host for
restart serialization.  Map stencil construction still uses the host mesh
lookup path to preserve the existing discrete index/fallback rules.

The generated mesh is treated as an immutable input by the runtime. Initial
states are normally built in memory inside `genejax.run`; materialized restart
files are retained only for audit workflows that need explicit field-initialized
IO.

Recommended mesh generation:

```bash
python -m genejax.mesh data/audit_ref/default/params_in.txt \
  --output-mesh data/audit_ref/generated/mesh.nc
```

Strict topology alignment can be checked against a GENEX/PARALLAX reference
mesh with:

```bash
python tools/audit_mesh_topology_alignment.py \
  --reference data/audit_ref/default/mesh.nc \
  --candidate data/audit_ref/generated/mesh.nc
```
