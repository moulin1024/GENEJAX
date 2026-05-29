# GENEJAX Architecture

`src/genejax/` is the staged JAX-first rewrite of the GENEX/PARALLAX solver
stack.  The current target architecture separates mathematical meaning from
equilibrium-derived geometry, numerical discretization and solver structures,
runtime loading/adapters, JAX execution kernels, magnetic-equilibrium
interfaces, and audit references.

The guiding dependency rule is:

```text
workflows   -> gyrokinetics/equilibrium/mesh/numerics/jax/io
gyrokinetics -> no workflow imports
equilibrium -> no mesh/workflow/jax imports
mesh        -> consumes equilibrium interfaces and mesh products
jax         -> executable kernels and array implementation
io          -> no workflows or jax imports
genex.audit -> may compare any layer, but should not define production behavior
```

Historical import paths such as `genejax.equilibria`,
`genejax.field_equations`, and `genejax.workflows.jax_backend` have been
removed.  Use the canonical package names below.

## Top-Level Roles

```text
src/genejax/
  gyrokinetics/    GK state, system, moments, RHS, RK stage semantics
  equilibrium/      magnetic-equilibrium interfaces, readers, normalization
  mesh/             equilibrium-derived geometry and mesh products
  numerics/         discretization, field linear solves, solver structures
  jax/              JAX device execution and hot-path implementation
  io/               params, restart, host state records, layout helpers
  workflows/        orchestration, build-mesh/build-restart/runtime CLIs
  genex/            GENEX/PARALLAX compatibility and audit boundary

data/audit_ref/     frozen compact GENEX/PARALLAX references
```

`gyrokinetics/` owns backend-neutral state, system, diagnostics, moments,
field sources, field-equation requests, equation composition, and RK stage
semantics. `io/` owns GENEX-compatible parameters, restart files, host-side
state records, and layout helpers shared by workflows and audit code. `jax/`
contains the JAX hot-path implementation directly.

## Equilibrium

`equilibrium/` owns magnetic-equilibrium interfaces and file readers. Its
backend-neutral API loads an equilibrium, exposes normalization and source
metadata, and evaluates magnetic-field and flux-derived quantities. Geometry
builders consume this layer instead of owning equilibrium parsing.

The first implementation is the current TCV-X21 numerical NetCDF reader. Other
equilibrium families should enter through the same interface instead of adding
GENEX/PARALLAX-specific behavior to generic geometry code.

## Gyrokinetics

`gyrokinetics/` is the semantic core.  It describes the solver in terms a physicist
can read:

- `PlasmaState = KineticDistribution + PlasmaFields`
- `GyrokineticSystem = Geometry + VelocitySpace + SpeciesSet + Numerics`
- `MaxwellSources`
- physical operators
- coupled equations
- field solver facades
- Diffrax-like fixed-step time integration
- typed diagnostics

Production-facing equation code should start here.  The highest-level
gyrokinetic APIs should accept `PlasmaState` and `GyrokineticSystem`, not
workflow `SimulationState` or executable static contexts.

More detail is in:

```text
src/genejax/gyrokinetics/README.md
```

## Geometry

`mesh/` is the equilibrium-derived geometry layer. Its role is:

```text
MagneticEquilibrium / NumericalEquilibriumReference + mesh topology
        |
        v
equilibrium-derived geometry, field-line maps, masks, and mesh products
        |
        v
inputs for GyrokineticSystem.geometry and runtime context build
```

It owns topology, metric fields, field-line products, interpolation maps,
masks, and PARALLAX-compatible mesh product bundles. It should not own magnetic
equilibrium file parsing, kinetic state, time stepping, field solves, or
runtime configuration policy. Its audits compare equilibrium-derived products
against GENEX/PARALLAX `mesh.nc` conventions.

The old `equilibria/` package name has been removed.

## Numerics

`numerics/` owns discretization products and solver implementation details that
are not mathematical equation definitions.  There are two field-equation
concepts:

1. Physics facade:
   `gyrokinetics/equations/fields.py` and `gyrokinetics/solvers/` express the physical
   field equations and the linear solve boundary.

2. Assembly/solver implementation:
   `numerics/field_linear_solves/` and `jax/field_assembly.py` contain
   executable sparse assembly and solver experiments.

Long term, field-equation assembly and sparse solve kernels should be treated
as execution/domain implementation details, not runtime semantics.

The intended split is:

```text
gyrokinetics/solvers/                       physical solve boundary
numerics/field_linear_solves/         field system topology/assembly/solvers
jax/field_assembly.py        executable JAX sparse assembly/solves
```

For now, keep the facade stable and avoid duplicating field-equation meaning in
runtime modules.

## JAX Backend

The executable JAX hot path lives in:

```text
jax/
```

Its role is device execution, not runtime orchestration.  It owns:

- array-in/array-out JAX kernels
- static RHS kernels
- collision kernels
- moments/reductions
- JAX sparse field assembly
- JAX direct sparse surrogate solves
- JAX-native initialization helpers

Execution code should not import workflow orchestration. Pure gyrokinetic
record modules should reach executable arrays only through explicit adapter
points.

## IO And Workflows

`io/` owns file formats, host-side serialized state, and layout helpers:

- GENEX-like parameter parsing
- restart read/write
- host `SimulationState` and `StaticContext` records
- full toroidal state slicing/stacking

`workflows/` owns application orchestration:

- adapting host state/context into `physics`
- CLI entrypoints and JSON report writing
- mesh generation
- initial restart generation
- runtime audit/report CLI

Workflows should not define a second physics model.  The one-step path should
be understood as:

```text
SimulationState + StaticContext
        |
        v
PlasmaState + GyrokineticSystem
        |
        v
gyrokinetics.rk4_step(...)
        |
        v
SimulationState + diagnostics dict
```

`workflows/runtime_pipeline.py` is therefore an adapter, not the owner of time
integration.

## GENEX Audit Boundary

`genejax.genex` owns GENEX/PARALLAX compatibility and audit-facing imports.
Production workflow code should avoid `genejax.genex.audit` except for explicit
audit/report CLIs. Audit tools should use `genejax.genex.audit` instead of
reaching into implementation modules.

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
workflows -> gyrokinetics / equilibrium / mesh / numerics / jax / io

gyrokinetics.equations -> gyrokinetics.operators
gyrokinetics.equations -> gyrokinetics.solvers
gyrokinetics.timestep -> gyrokinetics.equations
gyrokinetics.timestep -> numerics.time_integration

equilibrium -> no mesh/workflows/jax imports
mesh -> equilibrium interfaces and mesh products
io -> no workflows or jax imports

numerics -> mesh discretization, velocity-space quadrature, field linear systems, IVP integrators, solver structures

genex.audit -> workflows / gyrokinetics / equilibrium / mesh / numerics / jax as needed
```

Avoid:

```text
equilibrium -> mesh
equilibrium -> workflows
mesh -> workflows
gyrokinetics high-level APIs -> workflows
workflows -> duplicate gyrokinetic operators
genex.audit scripts -> production-only implementations
```

## Migration Order

The safest cleanup order is:

1. Keep `gyrokinetics/` stable.
   It is now the public mathematical facade.

2. Keep old host reproductions under the GENEX audit boundary.
   Host-side reproductions of GENEX field solves, Vlasov RHS, and collision
   moments are exposed through `genejax.genex.audit`; normal execution goes
   through `gyrokinetics/` and `jax`.

3. Keep mesh narrow.
   `mesh/` feeds workflow context and gyrokinetic system geometry; avoid mixing
   it with kinetic state or field solves.

4. Keep backend imports one-way.
   `jax` should remain executable kernels and data containers; route
   physics meaning through `gyrokinetics/` facades.

## Current Verification Commands

Physics facade against executable JAX path:

```bash
python tools/physics_facade_audit.py
```

Runtime checkpoint audit:

```bash
python -m genejax.workflows.runtime_cli
```

RK4 stage forensic audit:

```bash
python tools/runtime_stage_audit.py
```

By default this uses the frozen deterministic-perturbation direct-solve fixture
under `data/audit_ref/perturbation_direct`.
For known GENEX compatibility quirks found during stage-level debugging, see
`docs/genex_compatibility_findings.md`.
For JAX GPU memory profiling lessons, JIT mode tradeoffs, and the current
`stage-fused-lowmem` default, see `docs/jax_memory_profiling_findings.md`.

Equilibrium/PARALLAX mesh product audit:

```bash
python tools/genex_parallax_audit.py
```

Host preprocessing can generate a PARALLAX-compatible `mesh.nc` from
params/equilibrium without rerunning GENEX or copying a template mesh:

```bash
python -m genejax.workflows.build_mesh \
  --output-mesh /private/tmp/mesh_preprocessed.nc \
  --backend numpy \
  --report /private/tmp/mesh_preprocessed_audit.json
```

Initial restart generation is a separate app that consumes the generated mesh:

```bash
python -m genejax.workflows.build_restart \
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
