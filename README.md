# GENEJAX

JAX-first Python components for the GENEX/PARALLAX solver stack.

The production Python package lives under `src/genejax`.  The current
architecture separates physics meaning, geometry products, numerical
discretization, workflow orchestration, magnetic-equilibrium interfaces, file
I/O, and executable JAX kernels.

## Layout

```text
src/genejax/
  gyrokinetics/    GK state, system, moments, RHS, RK stage semantics
  equilibrium/     magnetic-equilibrium interfaces and NetCDF readers
  mesh/            equilibrium-derived geometry and mesh products
  numerics/         discretization, field linear solves, solver structures
  jax/              JAX device execution and hot-path implementation
  io/               params, restart, host state records, layout helpers
  workflows/        orchestration, mesh preprocessing, in-memory init, runtime CLIs
  genex/            GENEX/PARALLAX compatibility and audit boundary

tests/              unit, integration, and regression tests
tools/              audit, profiling, plotting, and one-off developer tools
data/audit_ref/     compact frozen audit references
docs/               architecture and technical notes
```

See `docs/architecture.md` for the dependency boundaries between package
layers and `docs/refactor_audit_contract.md` for the per-stage audit gate.

## Development Setup

Create an environment with Python 3.11 or newer, then install the package in
editable mode:

```bash
python -m pip install -e ".[cpu,dev]"
```

For CUDA JAX installs, follow the JAX wheel instructions for the target machine
and then install `.[dev]`.

## Common Commands

```bash
pytest
python -m genejax.workflows.runtime_cli
python -m genejax.mesh params_in.txt
python -m genejax.run params_in.txt
```

From a case directory, mesh generation is:

```bash
python -m genejax.mesh params_in.txt
```

This reads `equi_numerical_params.path_to_netcdf` from the namelist, resolves it
relative to the namelist directory, and writes `mesh.nc` next to the namelist by
default. Use `--output-mesh` or `--equilibrium` to override those paths.

Time stepping reads `params_time_loop` from the same namelist:

```bash
python -m genejax.run params_in.txt
```

By default this writes GENEX-style `part_*` diagnostics and checkpoints under
`genejax_run/` next to the namelist. Pass `--output-dir .` to write the `part_*`
tree directly into the case directory. The initial state is built in memory from
the namelist and `mesh.nc`; materialized `restart_initial.h5` files are kept for
audit workflows via the lower-level restart helpers. Installed environments also provide
`genejax.run` and `genejax-run`.

Final public package boundaries are `genejax.gyrokinetics`, `genejax.equilibrium`,
`genejax.mesh`, `genejax.numerics`, `genejax.jax`,
`genejax.workflows`, and `genejax.genex`.
