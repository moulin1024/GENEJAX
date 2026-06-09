# JAX Backend

This page will define the JAX-specific lowering boundary.

## Planned Responsibilities

- PyTree state representation
- JAX array placement
- device mesh construction
- partition specs
- JIT or compilation strategy
- backend-specific kernel selection

## Forbidden Responsibilities

- defining physics operator semantics
- command-line parsing
- output/profile/memory observer behavior
- importing legacy `genejax`

## Open Questions

- Which JAX sharding API is the first target?
- How are compile artifacts reported?
- How are multi-process initialization details isolated?
