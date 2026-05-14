# Vlasov Initialization

This package mirrors the GENEX startup order on the Python equilibrium-domain mesh:

```text
equilibrium_domain.h5
  -> mesh point lists and active/ghost/boundary masks
  -> RK4 timestep object
  -> profiles
  -> initial distribution
  -> operator bundle
  -> state vector and RK4 work buffers
```

Run the example after building the coarse equilibrium-domain mesh:

```bash
python -m equilibria.domain --input data/tcv/TCV-X21.nc --spacing 0.005 --ghost-layers 2 --output-h5 equilibrium_domain_spacing0.005.h5 --plot equilibrium_domain_spacing0.005.png
python -m equilibria.fieldline_mapping --equilibrium data/tcv/TCV-X21.nc --domain equilibrium_domain_spacing0.005.h5 --output fieldline_mapping_spacing0.005.h5 --dphi 0.39269908169872414 --steps 1 --mapping-order 2 --field-interpolation-order 3 --matrix-build jax --plot --plot-output fieldline_mapping_spacing0.005.png
python -m vlasov --config vlasov/config.example.json
python -m vlasov.timestep --config vlasov/config.example.json
```

The first implementation initializes a Maxwellian distribution on the active
mask mesh and keeps ghost points in the state vector with zero values. The
initialization also loads and validates the field-line mapping CSR matrix, which
is the precomputed geometry needed by the parallel-advection operator.

The first timestep implementation is in ``vlasov/timestep``. It uses JAX on CPU
for RK4 state arithmetic and the field-line-mapping RHS, and calls ``paccx_py``
for the electrostatic field equation solve.
