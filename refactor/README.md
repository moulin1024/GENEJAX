# GeneJAX Refactor

This directory is a standalone implementation of GeneJAX. It is not a package
inside the existing `src/genejax` tree and must not import from it.

The current package name is `genejax_refactor` to avoid accidental imports from
the legacy `genejax` package while both implementations live in the same
repository.

## Goals

- Complete the design before implementing runtime code.
- Reach documentation that is close to a publishable `genejax.readthedocs.io`
  site before implementation begins.
- Build one compact production runtime before adding diagnostic variants.
- Keep command-line tools thin; they configure a runtime and attach observers.
- Document every public boundary before filling in implementation details.
- Treat GENEX outputs as the production audit oracle.  The existing Python
  GeneJAX implementation may be used as an internal regression oracle, never as
  an import dependency.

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

This slice should initialize a small case, execute a minimal RK step, emit
deterministic runtime events, and compare selected outputs against a
legacy-generated reference without importing legacy code. It should not be
started until the architecture, sharding, data model, operator/lowering
boundary, runtime events, validation plan, and package ownership map are
documented to site-quality depth.

## Current Phase

The refactor has moved beyond the original design-only phase.  It now contains
independently tested mesh, field-solver, kinetic-term, backend, sharding,
timestep, runtime-event, and observer slices.  The active implementation target
is production-path alignment with the current Python GeneJAX command surface:

```text
python -m genejax.mesh params_in.txt
python -m genejax.run params_in.txt
```

The first aligned run path is deliberately narrow: single-process RK4,
`TCV direct 1-level` inputs, direct field-solver policy, real numeric state
allocation, deterministic runtime events, and refactor-native output under
`genejax_refactor_run/`.  The production audit target is the checked-in GENEX
fixture output for the same case.  Existing GeneJAX remains useful for
migration-regression checks through subprocess runs, fixtures, or frozen
reports; refactor source must not import it.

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
