# Physics Facade

`genejax.gyrokinetics` is the equation/operator facade for the JAX gyrokinetic
runtime. Backend-neutral state, system, diagnostic, moment, and field-equation
records live in `genejax.gyrokinetics`. JAX/model conversion helpers live in
`genejax.jax.model_adapter`. This package owns equation composition,
operators, solvers, and time integration.

The current facade is intentionally complete enough to read and audit, but not
abstracted for its own sake.  Further decomposition should be driven by solver,
GPU, or physics needs rather than naming aesthetics.

## Layering

The intended flow is:

```text
JaxStaticContext
        |
        v
GyrokineticSystem
        |
        v
PlasmaState
        |
        v
operators -> equations -> solvers
        |
        v
time_integrator.step(term, state, system)
```

Runtime code still owns file I/O, GENEX/PARALLAX audit data, host
`SimulationState` conversion, and construction of the executable
`JaxStaticContext`.  The physics layer starts once those data have been wrapped
as a `GyrokineticSystem` and a `PlasmaState`.

## Model State

`genejax.gyrokinetics.state` defines the dynamic plasma state:

```python
PlasmaState(
    time,
    step_index,
    distribution=KineticDistribution(values),
    fields=PlasmaFields(phi, apar, bpar),
)
```

The state is a PyTree-friendly `NamedTuple` composition:

- `KineticDistribution.values` has shape
  `(n_phi, n_species, n_mesh, n_v_parallel, n_mu)`.
- `PlasmaFields.electrostatic_potential` is phi.
- `PlasmaFields.parallel_vector_potential` is A_parallel.
- `PlasmaFields.parallel_magnetic_perturbation` is B_parallel.

Convenience properties on `PlasmaState` expose the field variables directly,
but new physics code should prefer `state.fields.*` and
`state.distribution.values`.

`genejax.jax.model_adapter` translates between execution state names
and model names. `genejax.gyrokinetics.state` owns pure helpers such as
`with_fields(...)` and `with_distribution(...)`.

## Model System

`genejax.gyrokinetics.system` defines `GyrokineticSystem`, the immutable static physics
description. It groups:

- `Geometry`
  - `fields.jacobian`
  - `fields.magnetic_field_strength`
  - `fields.curl_unit_b_y`
  - `fields.compute_mask`
  - execution geometry dictionaries retained as `metrics`, `field_solver`, and
    `ohms_law`
- `VelocitySpace`
  - `parallel_velocity`
  - `magnetic_moment`
  - `parallel_velocity_weights`
  - `magnetic_moment_weights`
  - `quadrature`
- `SpeciesSet`
  - species names
  - stacked species parameters
- `Numerics`
  - `timestep`
  - `with_b_parallel`
  - `collision_model`
  - `use_canonical_maxwellian`
  - `equilibrium_type`

`genejax.jax.model_adapter.execution_static(system)` is the bridge to
the executable JAX static representation. Highest-level equation and
time-integration APIs should accept `GyrokineticSystem`, not execution static
contexts.

## Moments And Field Sources

`moments.py` defines physics-named products obtained by reducing the kinetic
distribution:

- `KineticMoments`
  - `density`
  - `parallel_flow`
  - `energy`
  - `charge_density`
- `MaxwellMoments`
  - `quasineutrality_coefficient`
  - `quasineutrality_rhs`
  - `ampere_rhs`
  - `parallel_magnetic_perturbation_rhs`
- `OhmLawMoments`
  - `lambda_parallel`
  - `rhs`
  - optional cached `dfdvp`
- `CollisionMoments`
  - `density`
  - `parallel_flow`
  - `temperature`

This layer is the vocabulary boundary between raw array reductions and
physical operators.  Execution code can still compute the arrays, but physics
code should pass around named moment products whenever possible.

`genejax.gyrokinetics.fields` defines `MaxwellSources`, the physics names for
field-equation source moments:

- `quasineutrality_coefficient`
- `quasineutrality_rhs`
- `ampere_rhs`
- `parallel_magnetic_perturbation_rhs`

The low-level source-buffer names (`co_qn`, `b_qn`, `b_amps_law`, `b_bpar`)
are translated only at this boundary.

`genejax.gyrokinetics.field_equations` defines solver-independent field-equation
requests:

- `FieldEquationRequest`
- `MaxwellFieldEquationRequests`
- `FieldSolverPolicy`
- `CsrFieldSystem`
- `MatrixFreeFieldSystem`

The key abstraction is that physics declares the equation
`A(coefficient, xi, lambda) x = source`; solver backends decide whether that
request is lowered to CSR data, a cached AMG object, or matrix-free GMG
operator coefficients.

## Operators

`operators/` contains named physical operators.  Operators are allowed to touch
execution kernels because they are the adapter boundary between mathematical
names and executable array kernels.

- `moments.py`
  - `kinetic_moments(state, system)`
  - `maxwell_moments(state, system)`
  - `maxwell_sources(state, system)`
- `field_systems.py`
  - `field_equation_requests(...)`
  - `field_equation_systems(...)`
  - `quasineutrality_request(...)`
  - `quasineutrality_system(...)`
  - `ampere_request(...)`
  - `ampere_system(...)`
  - `parallel_magnetic_perturbation(...)`
  - `ohms_law_request(...)`
  - `ohms_law_system(...)`
- `advection.py`
  - `static_phase_space_advection(...)`
- `collisions.py`
  - `collision_moments(...)`
  - `collision_parameters(...)`
  - `collision_rhs(...)`
- `kinetic_rhs.py`
  - `pre_inductive_gyrokinetic_rhs(...)`
- `ohms_law.py`
  - `ohms_law_moments(...)`
  - `ohms_law_sources(...)`
- `induction.py`
  - `inductive_parallel_acceleration(...)`

This split is deliberate: equations should read as compositions of operators,
while operators may still call execution JAX kernels.

## Equations

`equations/` expresses coupled physical equations.

`equations/fields.py` solves:

- quasineutrality for phi
- parallel Ampere for A_parallel
- configured B_parallel response
- Ohm-law for E_parallel

It does not directly call execution sparse solvers.  It asks `operators` for
field-equation requests and asks `solvers` to solve them.

`equations/rhs.py` composes one gyrokinetic RHS evaluation:

```text
Maxwell sources
    -> field solve
    -> static advection + collisions
    -> Ohm-law sources
    -> E_parallel solve
    -> inductive acceleration
    -> df/dt
```

The equation API accepts `PlasmaState` and `GyrokineticSystem` only.

## Solvers

`solvers/` is the physics facade over the numerical linear-algebra boundary in
`genejax.numerics.fields`:

- `solve_quasineutrality(...)`
- `solve_ampere(...)`
- `solve_ohms_law(...)`
- `solve_linear_field_system(...)`
- `assemble_csr_field_system(...)`
- `assemble_matrix_free_field_system(...)`

This layer accepts `FieldEquationRequest` and lowers it according to
`FieldSolverPolicy`:

- `jax_direct` / `csr_direct`: lower to `CsrFieldSystem` and use JAX sparse
  direct solve.
- `jax_gmg` / `matrix_free_gmg`: lower to `MatrixFreeFieldSystem` and use
  matrix-free GMG-preconditioned BiCGSTAB.
- `csr_amg`: reserved as a CSR AMG policy boundary; it is not wired into the
  physics facade yet.

The unifying object is the field-equation request, not an assembled matrix.
This keeps equations independent of each solver backend's preferred input.

## Dynamics And Time Integration

Generic IVP methods live in `genejax.numerics.time_integration`, not in the
physics layer.  That package defines the Diffrax-like fixed-step interface:

```python
stepper.step(
    term,
    y0,
    t0=t0,
    dt=dt,
    args=args,
    state_update=state_update,
)
```

`term` has the shape:

```python
term(t, y, args, stage_index=i) -> (dy, diagnostics)
```

and provides:

- `CLASSICAL_RK4`
- `CLASSICAL_RK4_STEPPER`
- `ButcherTableau`
- `ExplicitRungeKutta`

`gyrokinetics/dynamics/rk4.py` contains the GENEX-compatible RK4 stage protocol:

- `rk4_step(state, system)`
- `rk4_integrate(...)`
- `genex_gyrokinetic_stage(...)`
- `genex_gyrokinetic_stage_term(...)`

GENEX-specific stage behavior, such as field solves, Ohm-law solves, fixed
collision context, and final field projection, remains in the gyrokinetic term
wrapper and `rk4_step`.  The generic integrator does not know those details.

## Diagnostics

`genejax.gyrokinetics.diagnostics` defines typed diagnostics:

- `EquationDiagnostics`
- `RhsDiagnostics`
- `Rk4StageDiagnostics`
- `StepDiagnostics`

Physics functions return these typed objects.  Runtime and audit boundaries
convert them to dictionaries or JSON.  This keeps the physics layer structured
without forcing report formatting into equation code.

## Audit

The facade is audited against the executable JAX path:

```bash
python tools/physics_facade_audit.py
```

Expected result:

```text
passed=True
initial_phi: max_abs=0
initial_apar: max_abs=0
initial_bpar: max_abs=0
next_distribution: max_abs=0
next_phi: max_abs=0
next_apar: max_abs=0
next_bpar: max_abs=0
```

The broader runtime and GENEX stage audits should also remain green:

```bash
python -m genejax.workflows.runtime_cli
python tools/runtime_stage_audit.py
```

## Design Boundary

This facade should stay stable unless one of the following forces a change:

- a physics concept is currently misrepresented,
- a solver replacement needs a clearer boundary,
- GPU/JIT constraints require a different data shape,
- an audit exposes a semantic mismatch with GENEX/PARALLAX.

Avoid adding wrappers only to make the code appear more abstract.  The current
goal is readable mathematical structure with a short path back to the JAX
kernel that actually runs.
