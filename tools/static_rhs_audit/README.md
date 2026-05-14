# Static RHS Audit

This audit compares GENEX non-spectral static-RHS intermediates and final RHS
values through a shared HDF5 schema.

## Python/JAX Dump

```bash
python tools/static_rhs_audit.py dump-python \
  --config case/tcv-21/vlasov_config.json \
  --restart case/tcv-21/vlasov_restart.h5 \
  --output case/tcv-21/static_rhs_python_audit.h5
```

The dump samples deterministic species/phi/point/vp/mu indices by default.
Use `--write-full-rhs` only when a full final-RHS array is needed; it can be
large.

## Compare

```bash
python tools/static_rhs_audit.py compare \
  case/tcv-21/static_rhs_python_audit.h5 \
  case/tcv-21/static_rhs_fortran_audit.h5
```

The comparison walks all common datasets and reports max absolute and relative
error. Missing datasets in the candidate fail the comparison.

## HDF5 Schema

Fortran audit output should use the same dataset names:

- `samples/species`
- `samples/phi`
- `samples/compute`
- `samples/point`
- `samples/vp`
- `samples/mu`
- `fieldline_weights/cd_samples`
- `fieldline_weights/hyp_samples`
- `fieldline_distribution_mapping/mm_samples`
- `fieldline_distribution_mapping/m_samples`
- `fieldline_distribution_mapping/p_samples`
- `fieldline_distribution_mapping/pp_samples`
- `fieldline_scalar_mapping/phi_mm_samples`
- `fieldline_scalar_mapping/phi_m_samples`
- `fieldline_scalar_mapping/phi_p_samples`
- `fieldline_scalar_mapping/phi_pp_samples`
- `fieldline_scalar_mapping/apar_mm_samples`
- `fieldline_scalar_mapping/apar_m_samples`
- `fieldline_scalar_mapping/apar_p_samples`
- `fieldline_scalar_mapping/apar_pp_samples`
- `derivatives/dfdx_samples`
- `derivatives/dfdz_samples`
- `derivatives/dfdvp_samples`
- `arakawa/phi_f_probe_samples`
- `terms/pb_samples`
- `terms/bs_adv_samples`
- `terms/vp_adv_samples`
- `rhs/distribution_samples`
- `rhs/density_samples`
- `rhs/temperature_samples`

The sampled 5D datasets use axis order:

```text
species, phi, compute-sample, vp, mu
```

The sampled scalar datasets use axis order:

```text
phi, compute-sample
```
