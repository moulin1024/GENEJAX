# Kinetic

Kinetic physics terms live here.

This package translates physics term declarations into RHS component contracts.
It may depend on `math_ops` for numerical primitives, but it must not own
runtime orchestration, sharding collectives, field solves, or backend lowering.

The first skeleton locks the boundary between:

```text
math_ops -> kinetic terms -> kinetic RHS composition -> timestep/runtime
```

