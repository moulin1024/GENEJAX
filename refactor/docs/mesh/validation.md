# Mesh Validation

Mesh validation is the first use of legacy GeneJAX as an oracle.

## Oracle Policy

Legacy GeneJAX may be used to:

- generate reference `mesh.nc` files
- document expected groups and products
- compare numerical products
- identify compatibility conventions

The standalone implementation must not import legacy `genejax`.

## Validation Products

The first validation plan should include:

- topology masks and point indices
- R/Z coordinates
- phi and velocity grids
- magnetic field attributes
- field-line lengths
- map CSR structure and values
- parcon masks
- multigrid hierarchy metadata

## Report Shape

A mesh validation report should record:

- compared product name
- shape
- dtype
- absolute error
- relative error when meaningful
- exact-match status for integer and mask products
- tolerance used
- source fixture identity

## Incremental Fixtures

Validation should not require the full production runtime. Suggested fixture
levels:

1. parameter/equilibrium path resolution
2. topology only
3. topology plus phi/velocity grids
4. geometry products for one phi plane
5. full mesh artifact
6. legacy-compatible `mesh.nc`

## Open Questions

- Which additional equilibrium cases should follow the default TCV-X21 fixture?
- Which products require bitwise equality?
- Which products allow floating-point tolerance?
- How should large reference artifacts be stored or generated?

## Current Oracle Audit

The first oracle audit compares a refactor-generated mesh against a legacy
GeneJAX-generated mesh for `data/audit_ref/default/params_in.txt`.

Command:

```bash
cd /Users/moulin/Workspace/genejax
PYTHONPATH=refactor/src python -m genejax_refactor.cli.mesh_audit \
  data/audit_ref/default/params_in.txt \
  --work-dir /private/tmp/genejax_refactor_mesh_audit_default \
  --no-keep-work-dir \
  --atol 1e-9 \
  --rtol 0
```

Observed result:

```text
ok: true
difference_count: 0
```

The audit invokes legacy GeneJAX as an external subprocess. The refactor source
does not import legacy `genejax`.
