# Mesh validation

Validate generated meshes against an explicit GENEX reference artifact. The
audit compares NetCDF dimensions, attributes, groups, and variables, including
topology masks, coordinates, field-line mappings, and multigrid metadata.

```bash
genejax-mesh-audit params_in.txt --reference-mesh reference/mesh.nc \
  --work-dir audit/output/mesh --atol 1e-9 --rtol 0
```

The reference file must already exist and must differ from the generated output
path. The audit writes `solver_mesh.nc` and `mesh_oracle_audit.json` in the work
directory. A successful comparison exits with status zero; differences exit
with status one and appear in the JSON report. No second Python solver is run.

For an existing pair of meshes, call
`genejax.mesh.validation.compare.compare_mesh_files(actual, expected)`.
Reference fixtures remain separate from implementation code.
