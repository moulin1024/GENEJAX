# Documentation Standard

GeneJAX maintains a Sphinx documentation site (`docs/`) alongside package
`README.md` files and full public docstrings in `src/genejax/`. The site is
kept synchronized with the implementation so contributors can understand every
contract without reverse-engineering internal details.

## Goal

The documentation answers:

- what the solver implements and which public contracts exist
- how data flows from input files to runtime events and observers
- how unified multi-axis sharding (`PhiSpeciesSharding`, `RZSharding`)
  participates from the top level
- how physics operators (`GyrokineticRhsOperator`) stay separated from backend
  lowering (`LoweredStageBundle`, Pallas-Triton, HYPRE XLA FFI)
- how the implementation is validated via manufactured solutions, synthetic
  regression gates, and Lean 4 formal proofs
- where each package belongs and what it must not import or own

## Site Shape

The documentation site is organized into these sections:

```text
Overview
  project goals
  non-goals
  current phase

Architecture
  runtime boundary
  package map
  dependency direction
  operator/lowering boundary

Data Model
  case
  static model
  state axes
  policies

Mesh Generation
  mesh request
  topology pipeline
  artifact schema
  legacy validation

Parallelism
  sharding spec
  runtime layout
  global/local state
  collectives and halos

Operators And Solvers
  physics operator contracts
  field equation requests
  solver policies
  no backend-specific suffixes

Runtime
  lifecycle
  event stream
  observer model
  production/profile/memory sharing

Backend Lowering
  backend capability model
  JAX lowering boundary
  compilation and layout ownership

Validation
  legacy oracle policy
  fixture generation
  numerical tolerances
  architecture tests

Implementation Roadmap
  design-only phase
  contract tests
  first vertical slice
  reference-aligned implementation
```

## Maintenance Checklist

Before merging changes that add or reshape a package or public contract:

- every major package has an up-to-date `README.md` (ownership, forbidden
  imports, vocabulary)
- every public module, class, and function in `src/genejax/` has a concise,
  accurate docstring
- every variation axis has an owning page under `docs/` linked from
  `docs/index.md`
- architecture tests in `tests/test_architecture_layers.py` protect any new
  package boundary
- `sphinx-build -b html docs docs/_build/html` succeeds with no broken toctree
  entries or missing references

## Writing Rules

- Prefer contracts and invariants over prose motivation.
- Use one document per topic; do not let a general design note become a large
  mixed file.
- Include examples only when they clarify a boundary.
- Mark unresolved design decisions as open questions instead of hiding them in
  implementation.
- Keep package README files short and strict: ownership, forbidden imports, and
  vocabulary.
