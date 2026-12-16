# Audit Oracles

Field solver tests use manufactured solutions, and workflow tests generate
synthetic cases. Fixture-dependent GENEX comparison tests have been separated
from the default unit-test suite.

Run the HYPRE field-solver tests (including the annulus manufactured-solution
validation) with:

```bash
python -m pytest -q tests/test_hypre_field_solver.py
```

Or run the standalone HYPRE MMS audit CLI:

```bash
genejax-hypre-field-solver-audit --n 64 --batch-size 2
```

The default pytest suite covers architecture layering, request parsing,
operator and lowering contracts, integrators, observers, output/restart
behavior, native Pallas-Triton kinetic kernels (on GPU), and multi-axis
sharding using synthetic cases. Multi-process distributed tests remain opt-in
(`JAX_DISTRIBUTED_MULTIPROCESS=1`).
