# GeneJAX

GeneJAX is a JAX solver for GENEX/PARALLAX cases. Its implementation lives in
`src/genejax`, with tests in `tests` and documentation in `docs`.

## Install

Use Python 3.11 or newer:

```bash
python -m pip install -e ".[cpu,dev]"
```

For CUDA, install the appropriate JAX wheel and then install `.[dev]`.

## Run a case

```bash
genejax mesh params_in.txt
genejax run params_in.txt --field-solver hypre
```

`python -m genejax`, `python -m genejax.mesh`, and `python -m genejax.run`
provide the same workflows. Run and mesh commands also retain their dotted
and hyphenated console aliases. Use `genejax run --help` for solver, sharding,
restart, and output options.

The default field solver is HYPRE (with native JAX Pallas-Triton kinetic kernels
on GPU), and the default output directory is `genejax_run/` beside the namelist.
The default time-stepping scheme is RK4 (with `ferk4` and `fe-lsrk54` also supported).

## Python interface

```python
from pathlib import Path
from genejax import RunRequest, run_case

request = RunRequest.from_paths(Path("params_in.txt"), field_solver="hypre")
artifacts = run_case(request)
report = artifacts.report
```

The top-level API exports `RunRequest`, `RunPaths`, `RunArtifacts`,
`RunRetention`, `run_case`, and `generate_mesh_nc`. Advanced APIs live under
`genejax.workflows`, `genejax.runtime`, `genejax.field_solver`, and the other
solver packages. All entry points use this single implementation.

## Development

```bash
python -m pytest -q
python -m pip install -e ".[docs]"
sphinx-build -b html docs docs/_build/html
```

Tests cover contracts and synthetic numerical cases. Multiprocess distributed
gates require an explicit environment;
see [runtime hardening](docs/overview/runtime_hardening.md).

The [v1 completion contract](docs/overview/solver_v1_completion_plan.md) records
the supported solver surfaces and numerical gates. See the
[documentation index](docs/index.md) for architecture and usage.

## Migration

Install from the repository root and import from `genejax`. The former
experimental package namespace and separate installation have been removed.
The old Python solver and its live comparison tests have also been removed;
Synthetic numerical correctness tests remain the validation oracles.
Output summaries now use `genejax_run_summary.json`, report schemas use the
`genejax` prefix, and audit environment variables use `GENEJAX_` directly.
Existing checkpoint data can be supplied with `--restart-dir`; pass
`--output-dir` to continue using an existing output directory.
