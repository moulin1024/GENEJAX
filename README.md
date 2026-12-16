# GeneJAX

GeneJAX is a JAX gyrokinetic solver for GENEX/PARALLAX cases. Its implementation
lives in `src/genejax`, tests in `tests`, machine-checked numerical invariants
in `formal`, and technical documentation in `docs`.

## Architecture At A Glance

- **Single-layer FCI geometry (`genejax.mesh`, `genejax.equilibrium`)**:
  generates single-layer (`mesh_lvl_001`) NetCDF mesh artifacts with
  structured Cartesian R–Z sidecar views and cubic field-line interpolation
  maps.
- **Physics operators (`genejax.operators`, `genejax.kinetic`,
  `genejax.field_solver`)**: immutable `GyrokineticRhsOperator` and field
  equation contracts separated from sharding, memory policy, and backend
  lowering.
- **HYPRE field solver (`genejax.backend.jax.hypre`)**: XLA FFI bindings to
  HYPRE (BoomerAMG + PCG on GPU/CPU, single-GPU and distributed MPI R–Z) as the
  default production field solver, with a sparse direct solver (`--field-solver
  direct`) retained as a small-mesh verification oracle.
- **Native JAX Pallas-Triton kinetic kernels
  (`genejax.backend.jax.kinetic_pallas`)**: fused GPU Vlasov + BGK collision
  and 2N low-storage RK stage kernels with optional pinned-host residual
  offloading for large grids.
- **Unified lowering & sharding (`genejax.backend`, `genejax.sharding`)**:
  `lower_gyrokinetic_stage_bundle` lowers `GyrokineticRhsOperator`,
  `ShardingLayout`, and `ExecutionPolicies` onto `JaxLoweredStageBundle` using
  `PhiSpeciesSharding` (with single-device as a 1-partition layout) or
  `RZSharding` across `phi`, `species`, `vp`, `mu`, and `rz`.
- **Time integration & observers (`genejax.timestep`, `genejax.runtime`,
  `genejax.observers`)**: bounded-memory RK4, field-extrapolated RK4 (`ferk4`),
  and 2N low-storage `fe-lsrk54` sharing one `RuntimeEvent` / `Observer`
  lifecycle.

## Install

Use Python 3.11 or newer:

```bash
python -m pip install -e ".[cpu,dev]"
```

For CUDA GPUs, install the matching CUDA JAX wheel and then install `.[dev]`.
To use the HYPRE XLA FFI field solver, point `GENEJAX_HYPRE_ROOT` at your HYPRE
installation and include its library directory in `LD_LIBRARY_PATH`:

```bash
export GENEJAX_HYPRE_ROOT=/path/to/hypre/install
export LD_LIBRARY_PATH="$GENEJAX_HYPRE_ROOT/lib:$GENEJAX_HYPRE_ROOT/lib64:${LD_LIBRARY_PATH:-}"
```

## Run A Case

```bash
genejax mesh params_in.txt
genejax run params_in.txt --field-solver hypre
```

`python -m genejax`, `python -m genejax.mesh`, and `python -m genejax.run`
expose the same workflows. Run and mesh commands also provide hyphenated
aliases (`genejax-run`, `genejax-mesh`, `genejax-mesh-audit`,
`genejax-hypre-field-solver-audit`, `genejax-alignment-status`).

Common `genejax run` options (see `genejax run --help` for the full list):

- `--field-solver hypre|direct`: default `hypre` (BoomerAMG/PCG via XLA FFI);
  `direct` for small-mesh reference solves.
- `--time-stepping-scheme rk4|ferk4|fe-lsrk54`: explicit RK4, field-extrapolated
  RK4, or 2N low-storage field-extrapolated LSRK54.
- `--sharding single|phi_species`: single-device (1-partition layout) or
  multi-axis sharded execution configured via `--phi-partitions`,
  `--species-partitions`, `--vp-partitions`, `--mu-partitions`, and
  `--rz-partitions`.
- `--memory-mode auto|bounded|minimum`: `minimum` enables 2N fused LSRK /
  rolling-ring execution without caching full RHS buffers.
- `--distributed-backend local|jax --jax-mode single_host|distributed`:
  single-host multi-GPU or multi-process JAX execution.
- `--restart-dir DIR`, `--output-dir DIR`: resume from checkpoints or select
  output location (defaults to `genejax_run/` beside the namelist).
- `--profile --profile-warmup-steps N`: record synchronized per-section step
  timings (`step_profile.json`).

## Python Interface

```python
from pathlib import Path
from genejax import RunRequest, run_case

request = RunRequest.from_paths(Path("params_in.txt"), field_solver="hypre")
artifacts = run_case(request)
report = artifacts.report
```

The top-level package exports `RunRequest`, `RunPaths`, `RunArtifacts`,
`RunRetention`, `run_case`, and `generate_mesh_nc`. Lower-level contracts live
under `genejax.workflows`, `genejax.runtime`, `genejax.operators`,
`genejax.field_solver`, `genejax.timestep`, and `genejax.backend`.

## Development & Verification

```bash
python -m pytest -q
python -m pip install -e ".[docs]"
sphinx-build -b html docs docs/_build/html
```

- Tests cover architecture boundaries, operator/lowering contracts, synthetic
  numerical cases, and HYPRE manufactured solutions. Multi-process distributed
  gates require an explicit environment; see
  [runtime hardening](docs/overview/runtime_hardening.md).
- Machine-checked Lean 4 proofs of discrete numerical invariants (such as the
  skew-symmetric parallel stencil and energy identities) live in `formal/`.
- See the [documentation index](docs/index.md), the
  [v1 completion contract](docs/overview/solver_v1_completion_plan.md), and the
  [design manual](docs/manual/book/index.en.md) ([中文](docs/manual/book/index.md)).
