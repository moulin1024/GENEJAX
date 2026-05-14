# Initialization Audit Mini-App

This directory contains a standalone Fortran mini-app for auditing the
non-spectral Vlasov initialization path against the Python implementation.
It does not link GENEX or PARALLAX; it reimplements the relevant GENEX formulas
for the current TCV sine-profile Maxwellian case.

Run:

```bash
python tools/init_audit/run_init_audit.py --config case/tcv-21/vlasov_config.json
```

The driver:

1. exports compact binary inputs from the Python equilibrium/config,
2. compiles `fortran_init_audit.f90` with `gfortran`,
3. runs the Fortran mini-app,
4. compares Python and Fortran checkpoint arrays,
5. writes `case/tcv-21/init_audit/comparison.json`.

Compared checkpoints:

- `vp_generated`
- `vp_weights_generated`
- `mu_generated`
- `mu_weights_generated`
- `psi_norm_generated`
- `absB_generated`
- `normb_tor_times_r_generated`
- `curl_normb_y_generated`
- `density_profile`
- `temperature_profile`
- `canonical_rho`
- `distribution_before_qn`
- `charge_density_before_qn`
- `distribution_after_qn`
- `density_after_qn`
- `distribution_after_perturbation`
- `density_after_perturbation`

The Fortran mini-app independently regenerates the configured non-spectral
velocity grids and recomputes axisymmetric numerical-equilibrium geometry from
the raw equilibrium `R/Z/psi` grid. The moment/quasi-neutrality weights use the
full GENEX non-spectral phase-space factor
`vpw*muw*pi*(absB + prefac_bps*vp*curl_normb_y)`.

For exact post-perturbation auditability, use
`initial_perturbation = "deterministic_noise"`. This applies an index-based
pseudo-random factor that both Python and Fortran regenerate from integer
indices and `noise_seed`, so `distribution_after_perturbation` is comparable
without sharing a runtime RNG stream.

The audit requires an equilibrium domain generated with `curl_normb_y`; older
HDF5 files are rejected.
