# Documentation Standard

Before implementation begins, the solver should have documentation that is
close to a publishable `genejax.readthedocs.io` site. It does not need to be
hosted yet, but it should be complete enough that an implementer can follow the
design without reverse-engineering the legacy module structure.

## Goal

The documentation should answer:

- what the standalone implementation is trying to build
- which public contracts exist
- how data flows from input files to runtime events
- how sharding participates from the top level
- how physics operators are separated from backend lowering
- how the implementation will be validated against GENEX reference artifacts
- where each future package belongs
- what each package must not import or own

## Site Shape

A future documentation site should have at least these sections:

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

## Definition Of Ready For Code

Implementation should not start until:

- every major package has a README
- every variation axis has an owning document
- the first vertical slice is documented end to end
- sharding and layout are specified before state allocation
- the runtime event contract is stable enough for observers
- validation against legacy output is planned
- architecture tests to add in Phase 1 are listed
- remaining open questions are explicit

## Writing Rules

- Prefer contracts and invariants over prose motivation.
- Use one document per topic; do not let a general design note become a large
  mixed file.
- Include examples only when they clarify a boundary.
- Mark unresolved design decisions as open questions instead of hiding them in
  implementation.
- Keep package README files short and strict: ownership, forbidden imports, and
  vocabulary.
