# Audit Oracles

GENEX output is the production audit oracle.  Current Python GeneJAX is a
migration-regression oracle: useful for isolating refactor changes against the
existing Python run path, but not the final correctness target.

## Allowed Uses

- read GENEX and current GeneJAX source to understand algorithms
- compare refactor outputs against checked-in GENEX fixtures
- run current GeneJAX in subprocesses for migration-regression checks
- compare new outputs against checked-in or generated reference data

## Forbidden Uses

- import legacy `genejax` from refactor source
- wrap legacy runtime code
- preserve legacy module boundaries merely for convenience

## Current Gates

- Fast tests guard architecture, request parsing, runtime output schema, and
  one-step migration-regression slices.
- The opt-in milestone gate
  `GENEJAX_REFACTOR_GENEX_MILESTONE=1 python -m pytest tests/test_run_workflow.py::test_tcv_direct_10step_genex_milestone_gate -q`
  runs `TCV direct 1-level` for ten RK4 steps and compares final checkpoint and
  `em_fields.nc` surfaces against GENEX fixtures.
- The GENEX-aligned BGK collision path uses the initial Coulomb-logarithm
  buffer for the full run.  Recomputing it every timestep produces a smooth
  second-step drift in `phi`; the milestone guards against that regression.
- Current ten-step tolerance is `1e-10` for final checkpoint and field outputs.

## Open Questions

- Which GENEX cases become the next fixtures after `TCV direct 1-level`?
- Which outputs move from milestone-only into fast local checks?
- What tighter tolerances are acceptable for each numerical product?
