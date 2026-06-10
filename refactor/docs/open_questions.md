# Open Questions

This page tracks remaining design decisions.  The first production-alignment
target is now fixed: match the current Python GeneJAX mesh/run path for the
`TCV direct 1-level` case with staged one-step then ten-step oracle gates.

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

- Which frozen report fields are stable enough to commit for the one-step
  `TCV direct 1-level` oracle gate?
- When should the ten-step final checkpoint comparison become a default gate
  instead of a milestone command?
