# mesh

Owns mesh generation design and, after the design phase, implementation.

Allowed responsibilities:

- mesh generation request records
- equilibrium-to-topology pipeline contracts
- geometry product contracts
- single-layer mesh artifact schema (`multigrid/multigrid_plane001/mesh_lvl_001`; no multi-level GMG hierarchy)
- legacy-compatible mesh writer boundary
- mesh validation report contracts

Forbidden responsibilities:

- runtime time stepping
- kinetic state initialization
- field solver execution
- command-line parsing beyond request construction
- importing legacy `genejax`

Design pages:

- `docs/mesh/overview.md`
- `docs/mesh/pipeline.md`
- `docs/mesh/schema.md`
- `docs/mesh/validation.md`
