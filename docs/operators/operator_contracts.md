# Operator Contracts

Physics operators describe mathematical intent and named inputs/outputs. They
must not encode backend or sharding variants in their names.

## Contract Shape

Each operator page should eventually define:

- purpose
- inputs
- outputs
- required state axes
- required model fields
- communication requirements, if any
- diagnostics vocabulary

## Forbidden Naming Pattern

Avoid names containing:

- `sharded`
- `spmd`
- `window`
- `chunk`
- backend names

Those belong in layout and backend lowering documents.
