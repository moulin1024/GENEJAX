# Backend

`backend/` contains executable array kernels and device-facing implementation
details.  The code here should not define new physics concepts or import the
runtime host layer; it implements operations requested by `refactor.physics`
and by explicit runtime adapters.

Current layout:

```text
backend/
  jax/   JAX arrays, sparse assembly, direct sparse surrogate, RK4 hot path
```

Host/JAX conversion lives in `refactor.runtime.adapters.jax_backend`.  The
historical path `refactor.runtime.jax_backend` has been removed.  Backend
imports should use `refactor.backend.jax`.
