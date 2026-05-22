# Execution

`execution/` contains the executable JAX implementation of the math and
numerics layers. It is not a pluggable backend registry; JAX is the default
execution model for the refactor stack.

Current layout:

```text
execution/
  jax/   JAX arrays, JIT-friendly kernels, sparse/direct surrogate solves,
         field/Ohm-law solve orchestration, and RK4 hot path
```

Host/JAX conversion lives in `refactor.runtime.adapters.jax_execution`.  Solver
algorithms such as matrix-free GMG live under `refactor.numerics`, while
`execution/jax` wires those algorithms into device-resident kernels and time
stepping.

