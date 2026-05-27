# Refactor Architecture

`refactor/` is the staged JAX-first rewrite of the GENEX/PARALLAX solver
stack.  The current target architecture separates mathematical meaning from
equilibrium-derived geometry, numerical discretization and solver structures,
runtime loading/adapters, JAX execution kernels, and audit references.

The guiding dependency rule is:

```text
runtime  -> physics
runtime  -> geometry and numerics for initialization/adapters
physics  -> execution only through narrow operator/solver facades
execution -> no physics or runtime imports
audit    -> may compare any layer, but should not define production behavior
```

Historical import paths such as `refactor.equilibria`,
`refactor.field_equations`, and `refactor.runtime.jax_backend` have been
removed.  Use the canonical package names below.

## Top-Level Roles

```text
refactor/
  physics/          math-first public model
  geometry/         equilibrium-derived geometry and mesh products
  numerics/         discretization, field linear solves, solver structures
  runtime/          config, context, host adapters, audit entrypoints
  execution/        JAX device execution and hot-path implementation
  audit_ref/        frozen compact GENEX/PARALLAX references
```

## Physics

`physics/` is the semantic core.  It describes the solver in terms a physicist
can read:

- `PlasmaState = KineticDistribution + PlasmaFields`
- `GyrokineticSystem = Geometry + VelocitySpace + SpeciesSet + Numerics`
- `MaxwellSources`
- physical operators
- coupled equations
- field solver facades
- Diffrax-like fixed-step time integration
- typed diagnostics

Production-facing equation code should start here.  The highest-level physics
APIs should accept `PlasmaState` and `GyrokineticSystem`, not runtime
`SimulationState` or execution static contexts.

More detail is in:

```text
refactor/physics/README.md
```

## Geometry

`geometry/` is the equilibrium-derived geometry layer.  Its role is:

```text
external numerical equilibrium + mesh topology
        |
        v
equilibrium-derived geometry, field-line maps, masks, and mesh products
        |
        v
inputs for GyrokineticSystem.geometry and runtime context build
```

It should not own kinetic state, time stepping, field solves, or runtime
configuration policy.  Its audits compare equilibrium-derived products against
GENEX/PARALLAX `mesh.nc` conventions.

The old `equilibria/` package name has been removed.

## Numerics

`numerics/` owns discretization products and solver implementation details that
are not mathematical equation definitions.  There are two field-equation
concepts:

1. Physics facade:
   `physics/equations/fields.py` and `physics/solvers/linear_fields.py`
   express the physical field equations and the linear solve boundary.

2. Assembly/solver implementation:
   `numerics/field_linear_solves/` and parts of `execution/jax/` contain
   executable sparse assembly and solver experiments.

Long term, field-equation assembly and sparse solve kernels should be treated
as execution/domain implementation details, not runtime semantics.

The intended split is:

```text
physics/solvers/linear_fields.py      physical solve boundary
numerics/field_linear_solves/         field system topology/assembly/solvers
execution/jax/sparse/                   executable JAX sparse assembly/solves
```

For now, keep the facade stable and avoid duplicating field-equation meaning in
runtime modules.

## Execution

The executable JAX hot path currently lives in:

```text
execution/jax/
```

Its role is device execution, not runtime orchestration.  It owns:

- array-in/array-out JAX kernels
- static RHS kernels
- collision kernels
- moments/reductions
- JAX sparse field assembly
- JAX direct sparse surrogate solves
- JAX-native initialization helpers

Execution code should not import `physics` or `runtime` application adapters.
Physics may call execution kernels through narrow operator and solver facades
only.

The old `runtime/jax_backend/` and `backend/jax/` package names have been
removed.

## Runtime

`runtime/` is the application boundary.  It should own:

- parsing GENEX-like parameter files
- building `StaticContext`
- reading compact audit references
- creating host `SimulationState`
- adapting host state/context into `physics`
- CLI entrypoints and JSON report writing

Runtime should not define a second physics model.  In particular, the current
runtime one-step path should be understood as:

```text
SimulationState + StaticContext
        |
        v
PlasmaState + GyrokineticSystem
        |
        v
physics.rk4_step(...)
        |
        v
SimulationState + diagnostics dict
```

The current `runtime/integrators/pipeline.py` is therefore an adapter, not the
owner of time integration.  A future mechanical cleanup should move it to:

```text
runtime/adapters/physics.py
```

and leave `runtime/integrators/pipeline.py` as a compatibility re-export.

## Audit References

`audit_ref/` stores compact frozen references.  It is not a source of runtime
architecture.  The reference layout supports:

- equilibrium product audit
- runtime checkpoint audit
- RK4 stage forensic audit
- JSON report output

Audit tools may compare across layers, but production behavior should live in
the appropriate package, not inside the audit script.

## Dependency Boundaries

Preferred imports:

```text
runtime -> physics
runtime -> geometry
runtime -> numerics
runtime -> execution adapters

physics.equations -> physics.operators
physics.equations -> physics.solvers
physics.dynamics -> physics.equations
physics.dynamics -> numerics.time_integration

physics.operators -> execution kernels through narrow facades
physics.solvers -> execution sparse solve

geometry -> numerical equilibrium readers and mesh products
numerics -> mesh discretization, velocity-space quadrature, field linear systems, IVP integrators, solver structures

audit -> runtime / physics / geometry / numerics / execution as needed
```

Avoid:

```text
execution -> physics
execution -> runtime
physics high-level APIs -> runtime
runtime -> duplicate physics operators
audit scripts -> production-only implementations
```

## Migration Order

The safest cleanup order is:

1. Keep `physics/` stable.
   It is now the public mathematical facade.

2. Move runtime pipeline code into an adapter module.
   `runtime/integrators/pipeline.py` should become a compatibility wrapper
   around `runtime/adapters/physics.py`.

3. Keep old host reproductions under audit.
   Host-side reproductions of GENEX field solves, Vlasov RHS, and collision
   moments live under `runtime/audit`; normal execution goes through
   `physics/` and `execution/jax`.

4. Keep geometry narrow.
   `geometry/` feeds runtime context and physics system geometry; avoid mixing
   it with kinetic state or field solves.

5. Keep execution imports one-way.
   `execution/jax` should remain executable kernels and data containers; route
   physics meaning through `physics/` facades.

## Current Verification Commands

Physics facade against executable JAX path:

```bash
python tools/physics_facade_audit.py
```

Runtime checkpoint audit:

```bash
python -m refactor.runtime
```

RK4 stage forensic audit:

```bash
python tools/runtime_stage_audit.py
```

By default this uses the frozen deterministic-perturbation direct-solve fixture
under `refactor/audit_ref/perturbation_direct`.

Equilibrium/PARALLAX mesh product audit:

```bash
python tools/genex_parallax_audit.py
```

Host preprocessing can generate a PARALLAX-compatible `mesh.nc` from
params/equilibrium without rerunning GENEX or copying a template mesh:

```bash
python -m refactor.preprocessing.mesh \
  --output-mesh /private/tmp/mesh_preprocessed.nc \
  --backend numpy \
  --report /private/tmp/mesh_preprocessed_audit.json
```

Initial restart generation is a separate app that consumes the generated mesh:

```bash
python -m refactor.preprocessing.initial_restart \
  --implementation numpy \
  --mesh /private/tmp/mesh_preprocessed.nc \
  --output-restart /private/tmp/restart_initial.h5
```

These paths build mesh topology, netCDF schema, equilibrium products, field-line
tracing, sparse map matrices, distribution initialization, and initial fields in
preprocessing.  The legacy `tools/generate_mesh_jax.py` wrapper is kept for
existing scripts, but `--template-mesh` is ignored.
For production runtime input, leave `--zero-unmapped-fll` at its default
`False`; zero-filled unmapped field-line lengths are useful for forensic
checks, but they make the y-direction finite-difference stencil singular at
compute points that have no complete map.

These commands should remain green while modules are moved.  When a move is
purely architectural, numerical comparison results should not change.
