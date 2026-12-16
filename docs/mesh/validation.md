# Mesh Validation

Validate generated meshes against an explicit GENEX reference artifact using
`genejax-mesh-audit`. The audit compares NetCDF dimensions, attributes, groups,
and variables—including R–Z topology masks, coordinates, single-layer
`mesh_lvl_001` connectivity, magnetic geometry, and CSR field-line maps.

```bash
genejax-mesh-audit params_in.txt --reference-mesh reference/mesh.nc \
  --work-dir audit/output/mesh --atol 1e-9 --rtol 0
```

The reference file must already exist and must differ from the generated output
path. The audit writes `solver_mesh.nc` and `mesh_oracle_audit.json` in the work
directory. A successful comparison exits with status `0`; differences exit with
status `1` and are itemized in the JSON report.

For programmatic comparison of an existing pair of mesh files, call
`genejax.mesh.validation.compare.compare_mesh_files(actual, expected, atol=1e-9, rtol=0.0)`.
Reference fixtures remain external to implementation code.
