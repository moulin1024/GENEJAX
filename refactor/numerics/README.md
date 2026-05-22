# Numerics

`numerics/` contains discretization and solver-structure implementation code.
It is lower level than the math-first `physics/` facade and broader than pure
device kernels in `execution/`.

Current layout:

```text
numerics/
  field_linear_solves/   field mesh topology, CSR assembly, CPU/GPU executors
  gmg_linear_solves/     matrix-free GMG preconditioned linear solves
```

The historical path `refactor.field_equations` has been removed.  Imports
should use `refactor.numerics.field_linear_solves`.
