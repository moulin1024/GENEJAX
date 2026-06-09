# Architecture Tests

Architecture tests should enforce design boundaries before numerical code grows.

## First Tests To Add In Phase 1

- no legacy `genejax` imports
- package dependency direction
- no backend imports from model/operator contracts
- no CLI imports from runtime internals
- runtime events remain JSON-serializable
- state axes and sharding layout invariants are explicit

## Current Checks

- `test_no_legacy_genejax_imports.py` rejects direct legacy `genejax` imports.
- `test_architecture_layers.py` enforces math/kinetic separation:
  - `math_ops` cannot import domain, runtime, backend, timestep, mesh, or
    field-solver layers
  - `kinetic` cannot import field solver, runtime, backend, CLI, or timestep
  - `kinetic/pre_dynamic.py`, `kinetic/dynamic.py`, and `kinetic/full.py`
    cannot import field solver, runtime, backend, CLI, or timestep modules
  - `kinetic.terms` may import only `kinetic` and `math_ops` within
    `genejax_refactor`
  - `kinetic.terms.static_vlasov` has module-specific dependency rules:
    `contract.py` owns declarations and cannot import `math_ops`; `builder.py`
    composes subterms but cannot import `math_ops`; `advection.py` may use
    stencil primitives but not interpolation primitives; `coefficients.py` may
    use interpolation primitives but not stencil primitives
  - `kinetic.terms.static_vlasov` has file-growth budgets for `builder.py`,
    `advection.py`, `coefficients.py`, and `contract.py`
  - `kinetic.terms.collision` has module-specific dependency rules:
    `contract.py` owns declarations and cannot import `math_ops`; `builder.py`
    composes subterms but cannot import `math_ops`; `relaxation.py` stays free
    of `math_ops`, runtime, and field-solver imports; `moments.py` may use
    quadrature/reduction primitives
  - `kinetic.terms.collision` has file-growth budgets for `builder.py`,
    `relaxation.py`, `moments.py`, and `contract.py`
  - `kinetic.terms.induction` has module-specific dependency rules:
    `contract.py` owns declarations and cannot import `math_ops`; `builder.py`
    composes subterms but cannot import `math_ops`; `epar.py` stays free of
    `math_ops`, runtime, and field-solver imports
  - `kinetic.terms.induction` has file-growth budgets for `builder.py`,
    `epar.py`, and `contract.py`

## Design Rule

These tests should protect boundaries. They should not encode toy numerical
behavior from the design-only phase.
