# Architecture Tests

Architecture tests should enforce design boundaries before numerical code grows.

## First Tests To Add In Phase 1

- no imports of retired solver modules
- package dependency direction
- no backend imports from model/operator contracts
- no CLI imports from runtime internals
- runtime events remain JSON-serializable
- state axes and sharding layout invariants are explicit

## Current Checks

- `test_architecture_layers.py` rejects imports of the retired package namespace.
- `test_architecture_layers.py` enforces math/kinetic separation:
  - `math_ops` cannot import domain, runtime, backend, timestep, mesh, or
    field-solver layers
  - `kinetic` cannot import field solver, runtime, backend, CLI, or timestep
  - `kinetic/pre_dynamic.py`, `kinetic/dynamic.py`, and `kinetic/full.py`
    cannot import field solver, runtime, backend, CLI, or timestep modules
  - `field_solver` cannot import timestep, runtime, backend, or CLI modules
  - field-solver placement remains a small backend-neutral contract
  - `case` cannot import kinetic, field solver, timestep, runtime, backend, or
    CLI modules
  - `state` cannot import kinetic, field solver, timestep, runtime, backend, or
    CLI modules
  - `model` may import case and state records, but cannot import kinetic, field
    solver, timestep, runtime, backend, or CLI modules
  - `case`, `state`, and `model` skeleton files have file-growth budgets
  - `state.allocation` may import backend-neutral sharding records, but not
    runtime, timestep, field solver, kinetic, backend, or CLI modules
  - `timestep.stage` may import kinetic and field-solver modules, but cannot
    import runtime, backend, or CLI modules
  - `timestep.stage` has file-growth budgets for `types.py`, `evaluate.py`, and
    `__init__.py`
  - `timestep.stage.validation` may import field-solver boundary contracts and
    sharding views, but cannot import runtime or backend modules
  - `timestep.stage_inputs` may import model, state, kinetic, and timestep
    records, but cannot import field solver, runtime, backend, or CLI modules
  - `timestep.stage_inputs` has a file-growth budget
  - `timestep.rk` may import `numerics.time_integration` and `timestep`, but
    cannot import kinetic, field solver, runtime, backend, or CLI modules
  - `timestep.rk` has a file-growth budget
  - `runtime` may import model, state, timestep, and runtime records, but cannot
    import kinetic, field solver, math ops, mesh, IO, backend, or CLI modules
  - `runtime` skeleton files, including the multi-step loop and observer
    contract, have file-growth budgets
  - `runtime.prepare` owns sharding-spec-to-layout preparation without
    importing IO, backend, field solver, kinetic, or mesh modules
  - `runtime.execution` is the only runtime module allowed to import backend
    lowering contracts
  - `runtime.report` stays a pure data boundary and remains under its file
    budget
  - `runtime` cannot import `io`
  - `io.events` and `io.reports` may import runtime records, but cannot import
    kinetic, field solver, math ops, mesh, timestep, backend, or CLI modules
  - runtime-output serializers have file-growth budgets
  - `sharding` cannot import kinetic, field solver, runtime, backend, timestep,
    mesh, IO, or CLI modules
  - `model`, `state`, and `runtime` may import backend-neutral sharding records
  - sharding skeleton files, including semantic array views, have file-growth
    budgets
  - `sharding.context` binds resolved layouts to communication plans without
    importing runtime or domain packages
  - `backend` may import backend-neutral runtime/state/sharding records, but
    not kinetic, field solver, timestep, mesh, IO, CLI, or JAX modules
  - backend lowering, scheduler, fake communication executor, and executable
    skeleton files have file-growth budgets
  - backend adapter, capability, and error contracts have file-growth budgets
    and remain free of JAX imports
  - layout resolution remains backend-neutral and rejects unsupported multi-axis
    partitioning explicitly
  - sharding communication requirements remain backend-neutral data records
  - `timestep.stage` and `timestep.stage_inputs` may import sharding records to
    carry layout metadata, but still cannot import runtime, backend, or CLI
  - stage communication aggregation has a file-growth budget and remains a
    declaration path only
  - `kinetic.terms` may import only `kinetic` and `math_ops` within
    `genejax`, plus backend-neutral `sharding.requirements`
  - root kinetic term communication files have file-growth budgets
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
