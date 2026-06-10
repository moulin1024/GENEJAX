# Layout Resolution

Layout resolution converts requested sharding into a backend-neutral local
layout.

```text
ShardingSpec + axis sizes + ProcessInfo
  -> resolve_sharding_layout
  -> ShardingLayout
```

## Requested Spec

`AxisShardingSpec` describes one requested logical axis:

- axis name
- number of parts
- halo width

`ShardingSpec` groups axis specs and validates that axis names are unique.

## Process Info

`ProcessInfo` records:

- process index
- process count

It is backend-neutral. It does not contain JAX devices, MPI communicators, or
host mesh objects.

## Current Resolver

The first resolver supports:

- single-process layouts
- one partitioned axis
- replicated/full local visibility for all other axes
- deterministic uneven splits where lower ranks receive the remainder

Unsupported multi-axis partitioning raises explicitly.

## Boundary

The resolver does not allocate arrays, compile kernels, move data, execute
collectives, or inspect backend devices. Backend-specific sharding can be
derived later from the resolved layout.
