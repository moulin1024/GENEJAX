# Fieldline Trace Audit

This audit isolates the JAX RK4 field-line tracing stage used during Vlasov
initialization. It is intended for CPU vs GPU backend comparisons without
running the rest of initialization.

Run with explicit backend respawn:

```bash
python tools/fieldline_trace_audit.py --config case/tcv-21/vlasov_config.json --platform cpu
python tools/fieldline_trace_audit.py --config case/tcv-21/vlasov_config.json --platform cuda
```

Useful options:

- `--repeats N`
  Measures `N` steady-state runs after the first compile-and-run pass.
- `--build-domain`
  Rebuilds the equilibrium domain from `equilibrium_source.path` instead of
  loading `equilibrium_domain.h5`.
- `--output case/tcv-21/fieldline_trace_cpu.h5`
  Writes the traced endpoints and summary to HDF5.
- `--json-output case/tcv-21/fieldline_trace_cpu.json`
  Writes the summary payload to JSON.

The JSON summary reports:

- backend and visible devices
- active-point count
- domain/field load timings
- first trace time including JAX compile
- repeated steady-state trace timings
- compact norms and extrema of `target_r`, `target_z`, and `arclength`

For backend comparison, run the tool twice and compare:

- `timings.trace_compile_and_first_run_seconds`
- `timings.trace_repeat_mean_seconds`
- `output_summary.*`

The `output_summary` values should match closely across CPU and GPU. The
steady-state repeat timing is the more useful performance number once JAX
compilation cost is separated out.
