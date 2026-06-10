# Roadmap

The refactor proceeds in distinct phases. The first phase produces documentation
that is close to a publishable `genejax.readthedocs.io` site plus placeholder
package structure. Later phases introduce implementation incrementally while
checking behavior against reference data.

## Phase 0: Design Site And Package Skeleton

This phase created the documentation site and package skeleton before numerical
implementation began.

Deliverables:

- documentation standard
- architecture document
- data model document
- mesh generation design
- sharding document
- operator/lowering design
- runtime event contract
- validation strategy
- package ownership README files
- dependency and layering rules
- open questions list

Phase 0 is complete when a reviewer can answer:

- how to navigate the future documentation site
- where each variation axis belongs
- how sharding enters before state allocation
- how mesh artifacts expose metadata needed by runtime layout planning
- how physics operators stay independent from backend lowering
- how production, profile, memory, and output share one runtime path
- how legacy GeneJAX is used as an oracle without becoming a dependency
- what must be tested before code is allowed to grow

Phase 0 is now historical context. New implementation slices still need design
pages first, but the refactor has moved into independently validated numerical
components and production-path alignment.

## Phase 1: Mesh Generation And Contract Tests

Phase 1 starts with mesh generation because it is a preprocessing artifact that
can be validated independently from runtime stepping.

The first implementation checkpoint is complete when:

- `genejax_refactor.mesh` generates a legacy-compatible mesh artifact
- oracle comparison against legacy GeneJAX reports zero NetCDF differences for
  the default TCV-X21 fixture
- source-level tests reject legacy `genejax` imports
- the mesh package remains split along request, topology, products, artifact,
  and validation boundaries

## Phase 2: GMG Field Solver Slice

Phase 2 introduces the first standalone field-solver implementation without
attaching it to the runtime workflow.

The first implementation checkpoint is complete when:

- `genejax_refactor.field_solver` builds a compressed cut-cell GMG hierarchy
- field input records expose Maxwell and Ohm source-buffer contracts
- dynamic Ohm input builders produce `lambda_ohm` and `b_ohm`
- matrix-free five-point operator levels are rediscretized explicitly
- batched GMG-preconditioned BiCGSTAB solves an annulus MMS problem
- field equation adapters build quasineutrality, Ampere, and Ohm solver requests
- field solve stage orchestration solves `phi`, `apar`, and optional `epar`
- the optional legacy oracle subprocess agrees on hierarchy counts and solution
  error
- field-solver files stay split by hierarchy, operators, transfer, smoother,
  Krylov, solver, equation adapters, stage orchestration, and validation

The slice deliberately does not yet construct all production field sources or
connect requests into the runtime stage lifecycle.

## Phase 3: Contract Tests And Small Runtime Records

After mesh generation is validated, introduce lightweight records and tests
that enforce the runtime design:

- no legacy `genejax` imports
- package dependency direction
- JSON-serializable runtime event shapes
- sharding layout invariants
- state axis names and layout metadata

These tests should define boundaries, not numerical algorithms.

The kinetic/math skeleton belongs to this phase. It establishes:

- `math_ops` as the pure array-math layer
- `kinetic` as the physics-term and RHS-composition layer
- architecture tests preventing `math_ops` from importing domain layers
- architecture tests preventing `kinetic` from importing field solver, runtime,
  backend, CLI, or timestep orchestration

## Phase 4: First Runtime Vertical Slice

Introduce the smallest executable path:

```text
CaseSpec
  -> ShardingSpec
  -> StaticModel
  -> State
  -> RuntimeEvent stream
```

This phase may use simple placeholder numerics only if the placeholder is
explicitly isolated from production physics.

## Phase 5: Reference-Aligned Runtime Implementation

Bring in real behavior from the existing GeneJAX implementation by reading the
legacy code and comparing against generated fixtures. Code is reimplemented
inside the new boundaries; it is not copied together with legacy module shape.

Implementation order:

1. input parsing and fixture loading
2. mesh generation fixture and artifact contracts
3. global state and layout construction
4. backend-neutral moments and field inputs
5. field equation requests and solver policies
6. RK stage composition
7. JAX lowering for the first supported layout
8. output/profile/memory observers

Each step must keep the same runtime path for production and diagnostics.

## Active Alignment Track: GENEX Audit Surface

The active track aligns `genejax_refactor` with the GENEX runtime output
surface while preserving the current Python GeneJAX command shape as the
migration interface.  The first target is the `TCV direct 1-level` case,
single-process RK4, and direct field-solver policy.

Implementation checkpoints:

- `genejax-refactor-run` resolves the same namelist, mesh, equilibrium, and
  default output paths as `python -m genejax.run`.
- A real numeric `DynamicState` is allocated from run config, mesh dimensions,
  species profiles, and velocity-space grids.
- The runtime loop emits deterministic events and writes refactor-native
  summary, diagnostics, and checkpoint artifacts under `genejax_refactor_run/`.
- The first pytest gate checks request resolution, static-model filling, real
  state allocation, output emission, and mesh runtime-surface reading.
- Current GeneJAX live comparisons remain internal migration-regression slices
  for one-step stage ordering and Python-path parity.
- The production milestone gate compares the ten-step final checkpoint and
  `em_fields.nc` output surfaces against the checked-in GENEX
  `TCV direct 1-level` fixtures.
