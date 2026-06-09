# Data Model

The data model starts deliberately small. Each object should carry a clear
responsibility and avoid hidden access to global configuration.

## CaseSpec

`CaseSpec` identifies input files and run intent:

- `params_path`
- `mesh_path`
- `equilibrium_path`
- optional `output_dir`
- requested sharding, either explicit or from input configuration

Path resolution belongs here, not in CLI code.

## StaticModel

`StaticModel` is immutable runtime input:

- geometry arrays and topology
- velocity grid and quadrature
- species parameters
- numerical policies
- requested sharding

It should be valid without importing JAX.

## ShardingSpec

`ShardingSpec` is backend-neutral and belongs near the top of the data model:

- `phi`
- `mesh`
- `species`
- `v_parallel`
- `mu`

Every axis in the global state layout has an explicit partition count. Single
process execution uses all ones.

## RuntimeLayout

`RuntimeLayout` is the resolved execution plan. It records the requested
`ShardingSpec`, process count, process index, and named axes. Runtime events,
observers, and output writers should consume this layout rather than inventing
their own sharding metadata.

## State

`State` contains dynamic arrays:

- `time`
- `step`
- `distribution`
- `phi`
- `apar`
- `bpar`

Global state layout is part of the public contract:

```text
distribution: phi, species, mesh, v_parallel, mu
fields:       phi, mesh
```

Local physical storage may be sharded, but APIs should make it explicit whether
they accept global arrays, local shard arrays, or backend-distributed arrays.
