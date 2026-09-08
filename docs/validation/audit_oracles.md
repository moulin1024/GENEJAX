# Audit oracles

Field solver tests use manufactured solutions, and workflow tests generate
synthetic cases. Fixture-dependent GENEX comparison tests, including the
ten-step direct milestone, have been removed from the suite.

Run the native GMG manufactured-solution checks with:

```bash
bash audit/ci/run_genejax_gate.sh
```

The default suite covers architecture, request parsing, numerical contracts,
output, restart, and supported sharding behavior using synthetic cases.
Multiprocess distributed tests remain opt-in.
