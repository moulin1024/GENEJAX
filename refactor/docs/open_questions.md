# Open Questions

This page tracks remaining design decisions.  The first production-alignment
target is now fixed: match the `TCV direct 1-level` GENEX checkpoint and
`em_fields` output surface, while preserving the current Python GeneJAX
mesh/run command shape as the migration interface.

## Architecture

- How much of the current direct field solve should be connected before GMG is
  promoted from independent slice to production runtime policy?
- Which public workflow records should remain stable after the first run CLI?

## Data Model

- How should dimensional metadata be represented without committing to a backend?

## Parallelism

- Are halos represented in `RuntimeLayout` or in a separate communication plan?

## Mesh Generation

- Which structured mesh sidecars are first-class runtime inputs?
- Which generated mesh products require exact equality with legacy output?

## Operators And Solvers

- Which diagnostics must be common across direct and multigrid solvers?

## Runtime

- How should observers report failures without controlling execution?

## Validation

- Which current GeneJAX one-step migration-regression checks can be retired
  once the GENEX fixture coverage is broader?
- When should the ten-step GENEX checkpoint/`em_fields` comparison become a
  default gate instead of a milestone command?
