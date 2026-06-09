# Legacy Oracle

Legacy GeneJAX is a reference oracle, not a dependency.

## Allowed Uses

- read legacy source to understand algorithms
- run legacy commands in subprocesses to generate fixtures
- compare new outputs against checked-in or generated reference data

## Forbidden Uses

- import legacy `genejax` from refactor source
- wrap legacy runtime code
- preserve legacy module boundaries merely for convenience

## Open Questions

- Which cases become the first fixtures?
- Which outputs are compared at each implementation phase?
- What tolerances are acceptable for each numerical product?
