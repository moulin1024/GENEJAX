# backend/jax

Owns JAX-specific lowering once implementation begins.

Allowed responsibilities:

- JAX arrays and PyTrees
- device mesh construction
- partition specs
- JIT or other compilation choices
- layout-specific kernel selection

Forbidden responsibilities:

- physics operator definitions
- CLI behavior
- observer reports
- importing legacy `genejax`
