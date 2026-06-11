# GeneJAX Refactor

This directory is a standalone implementation of GeneJAX. It is not a package
inside the existing `src/genejax` tree and must not import from it.

The current package name is `genejax_refactor` to avoid accidental imports from
the legacy `genejax` package while both implementations live in the same
repository.

## Goals

- Keep the implementation aligned with GENEX production outputs where the solver
  policy matches the refactor audit path.  The ten-step production audit uses the
  GENEX direct field-solver fixture; GMG is audited by refactor-native MMS because
  the GENEX GMG fixture uses a different GMRES/GSRB solver policy.
- Build one compact production runtime before broadening solver, sharding, and
  diagnostic variants.
- Keep command-line tools thin; they configure a runtime and attach observers.
- Document every public boundary before filling in implementation details.
- Treat the GENEX direct output fixture as the production audit oracle.  The
  existing Python GeneJAX implementation may be used as an internal regression
  oracle, never as an import dependency.

## Non-Goals

- No compatibility layer over legacy workflow modules.
- No direct port of historical module structure.
- No broad solver matrix before the first vertical slice is correct.

## First Vertical Slice

The first implementation target, after the design is complete, is:

```text
CaseSpec
  -> ShardingSpec
  -> StaticModel
  -> State
  -> Runtime
  -> RuntimeEvent stream
  -> Observer
```

This slice now initializes real GENEX-style cases, executes RK4 timesteps,
emits deterministic runtime events, and writes GENEX-style checkpoint and field
outputs without importing legacy runtime code.

## Current Phase

The refactor has moved beyond the original design-only phase.  It now contains
independently tested mesh, field-solver, kinetic-term, backend, sharding,
timestep, runtime-event, and observer slices.  The active implementation target
is production-path alignment with the current Python GeneJAX command surface:

```text
python -m genejax.mesh params_in.txt
python -m genejax.run params_in.txt
```

The aligned run path currently covers single-process RK4, real numeric state
allocation, direct and GMG field-solver policies, checkpoint restart, GENEX-style
output cadence, deterministic runtime events, and refactor-native output under
`genejax_refactor_run/`.  The production audit target is the checked-in GENEX
direct fixture output; GMG correctness is guarded by the standalone MMS audit
rather than the GENEX GMG fixture.  Existing GeneJAX remains useful for
migration-regression checks through subprocess runs, fixtures, or frozen reports;
refactor source must not import it.  Local and JAX-backed single-axis
distribution-axis execution are wired through the same `run_case` workflow with
rank split/gather, primary-writer materialization, and single-process parity
checks; the CLI default field solver is GMG for sharded runs unless `direct` is
requested explicitly.  JAX is the
first distributed backend target; MPI is intentionally not part of this route.
The JAX backend records process topology and primary-writer status for
`jax_mode="distributed"`, and the process-local direct/source-reduce path is
audited with a local two-process gate over `phi`, `vp`, `mu`, and `sp`.  R-Z
domain decomposition and distributed GMG remain deferred.

The v1 completion contract is frozen in
`docs/overview/refactor_v1_completion_plan.md`.  That document is the single
source of truth for the remaining milestones, gates, and deferred surfaces.

Generate a static alignment snapshot with:

```bash
genejax-refactor-alignment-status --output alignment_status.json
```

Run the explicit local two-process JAX distributed gate with:

```bash
cd refactor
JAX_DISTRIBUTED_MULTIPROCESS=1 python -m pytest \
  tests/test_run_workflow_jax_distributed_multiprocess.py -q
```

## Preview The Documentation

Install the documentation dependencies and build the Sphinx site:

```bash
cd refactor
python -m pip install -r docs/requirements.txt
sphinx-build -b html docs docs/_build/html
python -m http.server 8000 -d docs/_build/html
```

Then open `http://localhost:8000`.

On macOS, if Sphinx reports an unsupported locale setting, run the build with
an explicit UTF-8 locale:

```bash
LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8 sphinx-build -b html docs docs/_build/html
```

## Design Rules

The detailed design rules live in `docs/architecture/design_rules.md`. The most
important rule is that the refactor must not expand combinations of operator,
solver, sharding, fusion, and diagnostics into separate hand-written function
families. Physics operators, sharding layouts, backend lowering, steppers, and
observers are separate variation axes.

The documentation bar is defined in
`docs/overview/documentation_standard.md`.

## Import Rule

Source files under `refactor/src/genejax_refactor` must not contain:

```python
import genejax
from genejax import ...
from genejax.foo import ...
```

An AST-based guard should be added when implementation begins.
