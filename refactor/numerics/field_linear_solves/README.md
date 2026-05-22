# Field Linear Solves

This package owns the numerical field-system discretization and linear-solve
implementation layer.  It is not the mathematical field-equation facade; that
belongs in `refactor.physics.equations.fields` and
`refactor.physics.solvers.linear_fields`.

Current scope:

- pure assembly functions for
  - quasineutrality
  - Ampere
  - Ohm's law
  - `B_parallel`
- stateless CPU executor
- stateless GPU executor
- explicit field-equation mesh preparation
- bridge helpers from the current timestep state into the refactor package

Intended split:

1. `mesh.py`
   - boundary-condition-ready field-equation mesh state
2. `assembly.py`
   - pure system builders returning `PlaneSystemBatch`
3. `driver.py`
   - bridge from current `init/state/context` into refactor inputs
4. `cpu_executor.py`
   - PyAMG batch solve with no persistent object state
5. `gpu_executor.py`
   - AMGX batch solve with local session lifetime
6. `types.py`
   - immutable transport objects
7. `equilibrium_adapter.py`
   - convert equilibrium/domain data into immutable field-equation topology
8. `csr_assembly.py`
   - assemble one CSR linear system from mesh, coefficients, and boundary data
9. `solve_from_nc.py`
   - load a PAccX NetCDF system and solve it with the refactored CPU/GPU executors

The goal of this first step is not peak performance. The goal is to separate:

- mathematical assembly
- boundary/mesh adaptation
- linear solver execution

so later refactors can wire this package into a pure timestep driver.

## NetCDF Solve Smoke Test

From the repository root, run:

```bash
python -m refactor.numerics.field_linear_solves.solve_from_nc
```

The default input directory is `paccx_py/data`. To use another exported
PAccX system:

```bash
python -m refactor.numerics.field_linear_solves.solve_from_nc --data-dir paccx_py/iter
```

The shorter compatibility module works as well:

```bash
python -m refactor.numerics.field_linear_solves.solve_nc
```

The historical `refactor.field_equations` package has been removed.
