# Open Questions

This page tracks design decisions that must be resolved before implementation.

## Architecture

- What is the exact boundary between runtime planning and backend lowering?
- Which policy records are required for the first vertical slice?

## Data Model

- What is the minimal `StaticModel` needed before real physics operators?
- How should dimensional metadata be represented without committing to a backend?

## Parallelism

- Is phi the only supported partition axis in the first implementation phase?
- Are halos represented in `RuntimeLayout` or in a separate communication plan?

## Mesh Generation

- Is the first mesh artifact exactly legacy-compatible NetCDF, or a product
  model plus a compatibility writer?
- Which structured mesh sidecars are first-class runtime inputs?
- Which equilibrium case becomes the first mesh fixture?
- Which generated mesh products require exact equality with legacy output?

## Operators And Solvers

- What is the first field equation request contract?
- Which diagnostics must be common across direct and multigrid solvers?

## Runtime

- What is the minimal stable runtime event payload?
- How should observers report failures without controlling execution?

## Validation

- Which legacy case is the first oracle fixture?
- Which numerical tolerances are acceptable for first-step comparisons?
