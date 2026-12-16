# Sharding

Sharding is a first-class design input. The standalone runtime should never be
designed as a serial implementation with parallelism added afterward.

## Principles

- Global array axes are part of the public state contract.
- Runtime construction receives a `ShardingSpec` before arrays are allocated.
- Initial state creation, solver setup, stepping, output, and profiling all see
  the same layout description.
- Single-process execution is represented as a valid sharding plan with one
  partition, not as a separate code path.

## Global Axes

The first state contract uses these axes:

```text
distribution: phi, species, mesh, v_parallel, mu
fields:       phi, mesh
```

The production distributed axes are `phi`, `species`, `v_parallel`, `mu`, and
`mesh` (R–Z domain decomposition via `RZSharding` and distributed MPI HYPRE).

## ShardingSpec

`ShardingSpec` describes requested global partitioning:

- `phi`
- `species`
- `v_parallel`
- `mu`
- `mesh` (`rz_partitions`, supported with `RZSharding` and `HypreRZFieldOwner`)

## RuntimeLayout

`RuntimeLayout` is the resolved plan used by the runtime:

- global axis names
- partition counts
- process count
- local shard identity

Backend-specific device meshes can be derived from this layout, but they should
not replace it as the public contract.

## Current Code Contract

The current skeleton names the backend-neutral record `ShardingLayout`.

Core records:

- `AxisShardingSpec`: requested partitioning for one logical axis
- `ShardingSpec`: requested global sharding plan
- `ProcessInfo`: backend-neutral process identity
- `AxisPartition`: one logical axis, its global size, owned local range, and
  halo width
- `ShardingLayout`: local process identity plus resolved axis partitions
- `ShardedArraySpec`: logical array name, axis names, global shape, and local
  shape
- `LocalArrayView`: semantic wrapper that states whether a payload represents
  local, global, or backend-distributed storage
- communication requirement records for halo, reduction, and gather needs

Top-level records carry the layout explicitly:

- `StaticModel.sharding_spec`
- `StaticModel.sharding_layout`
- `RuntimePlan.sharding_spec`
- `RuntimePlan.process_info`
- `DynamicState.sharding_layout`
- `RuntimePlan.sharding_layout`
- `RuntimePlan.shard_context`

Single-process execution is represented by `single_process_layout(...)`, where
local owned shapes equal global shapes. This keeps the API layout-aware before
multi-process execution exists.

`resolve_sharding_layout(...)` converts `ShardingSpec` requests into a resolved
`ShardingLayout`, supporting both single-axis and multi-axis Cartesian
partitioning across `(phi, species, mesh, v_parallel, mu)`.

In the JAX backend, `PhiSpeciesSharding` (with
`PhiSpeciesSharding.single_device` as the 1-partition special case) and
`RZSharding` bind those logical partitions to a JAX device mesh.

`RuntimeShardContext` binds a resolved layout to communication requirements.
It is the record passed into stage construction when a stage needs to know both
its local shard and the communication it must request.

## No Algorithm Duplication

Sharding must not create separate physics algorithms. It should describe how
global axes are partitioned and what communication is required.

For example, the physics layer may define one static RHS operator. The sharding
and backend layers decide whether that operator runs on one shard, phi shards,
velocity windows, or future multi-axis partitions.

If adding a sharding mode requires copying a whole operator implementation, the
boundary is wrong. The missing abstraction is likely one of:

- shard-local views of global state
- halo exchange requirements
- named reductions over partitioned axes
- backend lowering for a specific layout

## Production Multi-Axis Decomposition

With `--sharding phi_species`, each device owns its assigned tile across
`--phi-partitions`, `--species-partitions`, `--vp-partitions`,
`--mu-partitions`, and `--rz-partitions` (via `OwnedTileKernels` or
`RZTileKernels` inside `JaxLoweredStageBundle`). Maxwell and Ohm equations are
independent across `phi` planes, so each `phi` team solves its own planes with
`hypre` (single-device `PhiFieldOwner` or distributed MPI R–Z
`HypreRZFieldOwner`) or `direct`.

Before each RK stage's static RHS, the kernel exchanges two periodic halo
planes for the distribution and packed fields along `phi`, clamped width-2
halos along `vp`, and edge-colored boundary rows along `rz` when partitioned.
Halos use JAX `shard_map` and `lax.ppermute`; the full distribution is never
gathered for stepping or field solves.

For HYPRE RK4, each RK stage solves Maxwell and Ohm on the active field owner
team, with an additional endpoint Maxwell solve per step. For `ferk4` and
`fe-lsrk54`, intermediate stages extrapolate fields from the four-point
endpoint history and solve Maxwell/Ohm once per steady step at the endpoint.

Under Slurm, the CLI initializes JAX using launcher discovery before building
the model. On Raven, keep the allocation's GPUs visible to all tasks and select
one device per JAX process with `GENEJAX_JAX_LOCAL_DEVICE_IDS`:

```bash
srun --ntasks=4 --gres=gpu:a100:4 --gpu-bind=none bash -c '
  export GENEJAX_JAX_LOCAL_DEVICE_IDS=$SLURM_LOCALID
  exec genejax run params_in.txt \
    --sharding phi_species --phi-partitions 4 \
    --distributed-backend jax --jax-mode distributed \
    --field-solver hypre \
    --output-distribution sharded --output-dir phi_run
'
```

For explicit startup, supply `--jax-coordinator-address HOST:PORT`,
`--jax-process-count N`, and a distinct `--jax-process-id RANK` to each process.
`GENEJAX_JAX_LOCAL_DEVICE_IDS` optionally selects comma-separated local device
IDs. Python API callers initialize JAX before calling `run_case`; importing
GeneJAX does not initialize the process group.

The opt-in multi-process gates compare electromagnetic, nonlinear polarization,
hyperdiffusion, and BGK runs against single-device references:

```bash
JAX_PLATFORMS=cpu JAX_DISTRIBUTED_MULTIPROCESS=1 \
  python -m pytest -o addopts='' -q \
  tests/test_run_workflow_jax_distributed_multiprocess.py
```
