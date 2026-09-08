# Audit oracles

Field solver tests use manufactured solutions, and workflow tests generate
synthetic cases. Fixture-dependent GENEX comparison tests, including the
ten-step direct milestone, have been removed from the suite.

Run the native GMG manufactured-solution checks with:

```bash
python -m pytest -q tests/test_gmg_field_solver_mms.py
```

The default suite covers architecture, request parsing, numerical contracts,
output, restart, and supported sharding behavior using synthetic cases.
Multiprocess distributed tests remain opt-in.
