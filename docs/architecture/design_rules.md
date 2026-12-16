# Design Rules

These rules exist to prevent the solver from recreating the legacy pattern
where one file absorbs physics, stepping, sharding, solver variants, lowering,
diagnostics, and profiling until it becomes unreviewable.

## Separate Variation Axes

The main source of file growth is expanding this product by hand:

```text
operator x solver x sharding x fusion x diagnostics
```

The solver should keep those axes independent:

- Physics operators describe mathematical intent.
- Solver policies choose algorithms for field equations and implicit pieces.
- Sharding layouts describe global axes, local shards, halo needs, and
  collectives.
- Stepper policies describe time integration and fusion choices.
- Observers consume events for output, timing, memory, and diagnostics.

Adding a new point on one axis should not require copying full implementations
from the other axes.

## Forbidden Growth Pattern

Do not create families of functions that encode execution variants in names:

```text
static_rhs
static_rhs_phi_window
static_rhs_phi_shard
static_rhs_sharded_spmd
static_rhs_mu_chunk_sharded_spmd
```

This style makes sharding and backend execution leak into physics APIs. Prefer:

```text
operator = StaticRhs(...)
layout = RuntimeLayout(...)
lowered = backend.lower(operator, layout, policies)
result = lowered.apply(state)
```

## Boundary Rules

- Physics operator modules must not import CLI, runtime observers, or backend
  execution details.
- Physics operator names should not contain `sharded`, `spmd`, `window`,
  `chunk`, `partition`, or backend names.
- Sharding modules must not implement physics algorithms. They define axes,
  partitions, shard ranges, halo descriptions, and collective requirements.
- Stepper modules must compose stages and state updates. They must not own field
  solve implementations, collision kernels, output writers, or profiling.
- Backend lowering modules are the only place for backend-specific execution
  details such as JAX compilation, device meshes, partition specs, or kernel
  selection.
- Observers must not drive runtime control flow. They consume events.
- CLI modules must only parse arguments and connect existing objects.

## File Growth Budget

Line counts are not correctness criteria, but they are useful pressure gauges:

- CLI modules should stay under 120 lines.
- Ordinary modules should stay under 250 to 350 lines.
- A module approaching 500 lines needs an explicit review of mixed
  responsibilities.
- Package README files should explain local boundaries before new modules are
  added.

If a proposed file would be named `utils.py`, `helpers.py`, or `misc.py`, stop
and name the responsibility instead.

## Package README Rule

Every major package should have a short README that states:

- what the package owns
- what it must not import
- what vocabulary it exposes
- which variation axis it represents

This is especially important for `operators`, `sharding`, `backend`, `timestep`,
and `runtime`.

## Review Questions

Before adding a new function or module, ask:

- Which variation axis does this belong to?
- Does the name encode a backend or sharding variant that belongs in lowering?
- Can this be expressed as `operator + layout + policy` instead of a new copied
  implementation?
- Will profile, memory, and production run share this code path?
- Does this change keep single-process execution as a layout, not a separate
  architecture?

## Documentation & Architecture Enforcement

Documentation and package READMEs remain the living contract for the codebase:

- Layering boundaries and forbidden imports are enforced automatically by
  `tests/test_architecture_layers.py`.
- Public operator naming rules (`validate_operator_name`), single-layer static
  operator budgets (`<= 350` LOC), and core lowering/integrator/observer
  budgets (`<= 380` LOC) are enforced by `tests/test_operators.py` and
  `tests/test_integrators_and_observers.py`.
- Direct environment-variable reads (`os.environ` / `os.getenv`) outside
  `model/policies.py`, `backend/jax_process.py`, and `cli/run.py` are rejected
  by `tests/test_architecture_layers.py`.
- Any change that alters a package boundary, public CLI flag, or solver policy
  must update the corresponding `docs/` page and package `README.md` in the
  same change.
