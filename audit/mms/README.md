# GeneJAX MMS Audit

This directory centralizes the GeneJAX setup for reproducing GENEX's MMS
verification suite.

## Scope

The current target is the GENEX **grid** MMS suite:

```text
grid/slab/resolution_1..4
grid/circular/resolution_1..4
grid/salpha/resolution_1..4
grid/dommaschk/resolution_1..4
```

That is 16 reference cases. The BSG suite is intentionally deferred:

```text
bsg/circular/resolution_1..4
```

## Central Setup

Use `audit/mms/setup.py` for shared paths, tolerances, and case selection:

- `GENEX_MMS_ROOT`
- `GENEX_MMS_REFERENCE_ROOT`
- `GENEX_MMS_SOURCE_ROOT`
- `GRID_MMS_ATOL = 1e-14`
- `GRID_MMS_RTOL = 1e-4`
- `grid_mms_cases()`
- `single_process_grid_mms_cases()`

The numerical formula evaluation and error helpers remain in
`refactor/runtime/audit/mms.py`.

## Current Coverage

Implemented:

- GENEX grid MMS parameter reconstruction.
- GENEX MMS reference table parsing.
- GENEX generated MMS solution/source formula evaluation.
- GeneJAX MMS exact-state/source helpers.
- GeneJAX hot RK4 MMS path for the current single-process grid subset.
- CUDA `jax_gmg` versus `jax_direct` consistency checks for slab MMS experiments.

Current smoke subset:

```text
grid/slab/resolution_1
grid/slab/resolution_2
grid/circular/resolution_1
grid/salpha/resolution_1
```

Not yet complete:

- End-to-end final MMS table comparison for all 16 grid cases.
- Full-toroidal single-process replacement for GENEX multi-rank grid cases.
- Dommaschk end-to-end GeneJAX run coverage.
- CI split between smoke, scheduled, and manual full-suite jobs.

## Comparison Contract

GENEX validates MMS output by comparing the final MMS table row against checked-in
reference logs with:

```text
atol = 1e-14
rtol = 1e-4
```

GeneJAX should use the same table columns and tolerances when claiming parity
with the GENEX MMS suite.

