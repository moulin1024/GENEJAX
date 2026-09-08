# Math Ops

`math_ops` owns pure mathematical array operators.

It must not know about gyrokinetic physics, field equations, runtime stages,
sharding, backend lowering, or observers.

## Responsibilities

- finite-difference stencil contracts
- weighted reductions
- quadrature and moment-weight contracts
- interpolation and gather/scatter contracts
- compressed-to-structured layout conversion primitives

The first migrated implementations are `vp` finite differences, velocity-area
weights, field velocity moments, species/velocity reductions, and compressed
mesh-array scattering into structured tiles.

## Non-Responsibilities

- physics term formulas
- Maxwell or Ohm source semantics
- RK stage composition
- sharding collectives
- JAX lowering

## Dependency Rule

Allowed:

```text
kinetic -> math_ops
field_solver -> math_ops
```

Forbidden:

```text
math_ops -> kinetic
math_ops -> field_solver
math_ops -> runtime/backend/sharding
```

This rule is enforced by `tests/test_architecture_layers.py`.
