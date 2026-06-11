# Open Questions

This page tracks remaining design decisions.  The first production-alignment
target is now fixed: match the `TCV direct 1-level` GENEX checkpoint and
`em_fields` output surface, while preserving the current Python GeneJAX
mesh/run command shape as the migration interface.

## Architecture

- Which public workflow records should remain stable after the first run CLI?

## Data Model

- How should dimensional metadata be represented without committing to a backend?

## Parallelism

- Which JAX sharded surfaces move beyond the current direct gather/materialize
  path first: source-reduced field inputs, rank-local stage evaluation, or a
  distributed field solver?
- Which production harness should own `jax.distributed.initialize(...)` and pass
  coordinator/process arguments into the refactor CLI?

## Mesh Generation

- Which structured mesh sidecars are first-class runtime inputs?
- Which generated mesh products require exact equality with legacy output?

## Operators And Solvers

- Which diagnostics must be common across direct and multigrid solvers?
- What additional MMS cases are needed before GMG becomes a default production
  recommendation?

## Runtime

- How should observers report failures without controlling execution?

## Validation

- Which current GeneJAX one-step migration-regression checks can be retired
  once the GENEX fixture coverage is broader?
- When should the ten-step GENEX checkpoint/`em_fields` comparison become a
  default gate instead of a milestone command?
