# Numerics

`numerics/` contains discretization and solver-structure implementation code.
It is lower level than the math-first `gyrokinetics/` facade and broader than pure
device kernels in `execution/`.

Current layout:

```text
numerics/
  fields/                field-equation lowering and solver-policy facades
  field_linear_solves/   field mesh topology, CSR assembly, CPU/GPU executors
  gmg_linear_solves/     matrix-free GMG preconditioned linear solves
```

Use `genejax.numerics.fields` for model-facing field equation solves.  Use
`genejax.numerics.field_linear_solves` for the lower-level CSR mesh, assembly,
and standalone CPU/GPU executor utilities.
