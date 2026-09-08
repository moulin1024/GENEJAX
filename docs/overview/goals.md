# Goals

GeneJAX has one solver implementation in `src/genejax` and one installation at
the repository root.

- Keep CLI commands thin wrappers over the public workflows.
- Use one runtime for execution, output, profiling, and memory observers.
- Define sharding before state allocation.
- Separate physics operators, field solves, backend lowering, and time stepping.
- Validate numerics with GENEX reference artifacts and manufactured solutions.
- Document supported behavior and explicit limits alongside each package.

The implementation must not depend on retired solver modules or introduce
separate execution families for every combination of solver and sharding.
