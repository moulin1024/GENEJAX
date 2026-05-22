# Fieldline Mapping Build Audit

This audit isolates the field-line mapping build stage after one precomputed
field-line trace. It is intended for CPU vs GPU backend comparisons of:

- `build_lagrange_mapping(..., matrix_build_backend="jax")`
- `build_lagrange_mapping(..., matrix_build_backend="cpu")`
- `build_lagrange_mapping_bcoo_jax()`

Run examples:

```bash
python tools/fieldline_mapping_build_audit.py --config case/tcv-21/vlasov_config.json --platform cpu --matrix-build jax
python tools/fieldline_mapping_build_audit.py --config case/tcv-21/vlasov_config.json --platform cuda --matrix-build jax
python tools/fieldline_mapping_build_audit.py --config case/tcv-21/vlasov_config.json --platform cpu --matrix-build jax-bcoo
python tools/fieldline_mapping_build_audit.py --config case/tcv-21/vlasov_config.json --platform cuda --matrix-build jax-bcoo
```

Useful options:

- `--repeats N`
  Measures `N` steady-state mapping builds after the first compile-and-run pass.
- `--build-domain`
  Rebuilds the equilibrium domain from `equilibrium_source.path` instead of
  loading `equilibrium_domain.h5`.
- `--output case/tcv-21/fieldline_mapping_build_cpu.h5`
  Writes the final mapping to HDF5.
- `--json-output case/tcv-21/fieldline_mapping_build_cpu.json`
  Writes the summary payload to JSON.

The JSON summary reports:

- backend and visible devices
- mapping backend (`jax`, `cpu`, or `jax-bcoo`)
- matrix shape and stored entries
- empty-row count and row-sum range
- trace prep time
- first mapping build time including compile
- repeated steady-state mapping build timings
