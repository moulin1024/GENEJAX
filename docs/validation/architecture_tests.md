# Architecture Tests

Architecture tests enforce package layering, naming discipline, policy
centralization, and module-size budgets automatically in pytest.

## Import-Layer Guards (`tests/test_architecture_layers.py`)

- **No retired solver imports**: rejects imports of legacy namespaces
  (`genejax_refactor`, `genejax.jax`, `genejax.gyrokinetics`, `genejax.genex`,
  `genejax.workflows.context`, `genejax.workflows.jax_runtime`).
- **`math_ops` purity**: cannot import `kinetic`, `field_solver`, `runtime`,
  `backend`, `timestep`, `mesh`, `equilibrium`, or `sharding`.
- **`kinetic` isolation**: cannot import `field_solver`, `runtime`, `backend`,
  `cli`, or `timestep`. `kinetic.terms` may import only `kinetic`, `math_ops`,
  and `sharding.requirements`.
- **`field_solver` isolation**: cannot import `timestep`, `runtime`, `backend`,
  `cli`, or `workflows`.
- **`case`, `state`, and `model` contracts**:
  - `case` imports only `case` within `genejax`.
  - `state` imports only `state` and `sharding`.
  - `model` imports only `model`, `case`, `state`, and `sharding`.
- **`sharding` isolation**: cannot import `kinetic`, `field_solver`, `runtime`,
  `backend`, `timestep`, `mesh`, `io`, or `cli`.
- **`operators` isolation & naming**:
  - `operators` may import only `operators`, `kinetic`, `model`, and `sharding`
    (never `jax`, `backend`, `field_solver`, `runtime`, `timestep`, `observers`,
    `io`, `mesh`, `workflows`, or `cli`).
  - Public operator names are checked with `validate_operator_name` to reject
    execution-variant suffixes (`sharded`, `spmd`, `window`, `chunk`, etc.).
- **`backend` lowering boundary**:
  - Backend-neutral contract files (`backend/stage_bundle.py`, etc.) cannot
    import `jax`, `kinetic`, `field_solver`, `timestep`, `mesh`, `io`, or `cli`
    (except `backend/jax_process.py` for JAX process startup).
  - Concrete JAX lowering (`backend/jax/`) may import `backend`,
    `field_solver`, `kinetic`, `model`, `operators`, `runtime`, `sharding`, and
    `state`, but cannot import `timestep`, `mesh`, `io`, `cli`, or `workflows`.
- **`timestep` & integrator neutrality**:
  - `timestep/extrapolation.py` and `timestep/integrators.py` cannot import
    `jax`, `backend.jax`, `field_solver`, `kinetic`, `mesh`, `workflows`, or
    `cli`.
  - `timestep` cannot import `backend.jax.hypre` or `workflows`.
- **`runtime` & `observers` isolation**:
  - `runtime` cannot import `kinetic`, `field_solver`, `math_ops`, `mesh`,
    `io`, `backend`, `cli`, or `workflows`.
  - `observers` may import only `observers`, `runtime`, and `model` (never
    `jax` or domain/backend packages).
  - `io/events.py` and `io/reports.py` depend only on `io` and `runtime`.
- **Centralized environment-variable policy**: direct `os.environ` /
  `os.getenv` reads are forbidden outside `model/policies.py`,
  `backend/jax_process.py`, and `cli/run.py`.

## LOC Budgets & Export Checks

- `tests/test_operators.py`: enforces `<= 350` LOC for
  `kinetic/static_{operator,geometry,field_terms,species_kernel,plane_kernels}.py`
  and `operators/{contracts,algebra,gyrokinetic,__init__}.py`, and checks
  preserved exports.
- `tests/test_integrators_and_observers.py`: enforces `<= 380` LOC for
  `observers/*.py`, `backend/stage_bundle.py`,
  `backend/jax/{field_bridge,residual_register,stage_bundle}.py`, and
  `timestep/{extrapolation,integrators,bounded_runner,lsrk54_runner}.py`.
- `tests/test_architecture_checker.py`: validates the AST import checker itself
  with positive and negative fixture cases.
