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

The current production distributed axes are `phi`, `v_parallel`, `mu`, and
`species`.  The `mesh` axis remains part of the state contract, but mesh/R-Z
domain decomposition is deferred to a field-solver/domain-decomposition track.

## ShardingSpec

`ShardingSpec` describes requested global partitioning:

- `phi`
- `species`
- `v_parallel`
- `mu`
- `mesh` (planned for field-solver/domain decomposition, not a current
  production direct-run axis)

The first vertical slice may require every value except `phi` to be `1`, but
those dimensions still belong in the specification from day one.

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

`resolve_sharding_layout(...)` is the preferred boundary for converting
requests into layouts. The first resolver supports one partitioned axis and
full local visibility for all other axes.

`prepare_runtime_plan(...)` is the orchestration boundary that applies the
resolver to one runtime plan. It fails fast if plan/static specs disagree, if
plan/static layouts disagree, or if an explicit layout conflicts with the
layout resolved from the spec.

`RuntimeShardContext` binds a resolved layout to communication requirements.
It is the record passed from runtime into stage construction when a stage needs
to know both its local shard and the communication it must request.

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

## Production phi decomposition

Use one JAX process per participating device. Each process owns a contiguous
range of toroidal planes, including its distribution, Maxwell fields, Ohm
field, collision buffers and RK stage buffers. The axisymmetric RZ geometry,
map matrices and field-solver hierarchy are shared metadata on each process.
Maxwell and Ohm equations are independent between phi planes, so each process
solves its own planes with either `direct` or `gmg`. The current CLI names this
mode `source_reduce`; phi requires no source reduction or field broadcast.

Before each RK stage's production static RHS, the runner exchanges two periodic
halo planes for the distribution and for packed phi/apar/bpar fields. The
center kernel evaluates only owned planes. Nonlinear polarization computes its
h2 stencil from the exchanged phi values. Collision, velocity moments, Ohm
inputs, and induction operate on owned planes only. Endpoint Maxwell solves
also remain local.

Halos use JAX `shard_map` and `lax.ppermute` between neighboring devices. Only
boundary messages have a global sharding descriptor; the distribution is never
gathered. One-cell forwarding rounds support uneven partitions and even one
owned plane per rank. Every process must own at least one plane. Two logical
halo exchanges occur per stage (distribution and packed fields), eight per
RK4 timestep; each exchange uses two forwarding rounds. Scalar health checks
still use a process-wide reduction.

For phi GMG, each RK stage solves Maxwell once before evaluating the kinetic
RHS, retains those outputs, and then solves only Ohm from the resulting source.
The endpoint performs one additional Maxwell solve: five Maxwell and four Ohm
solves per RK4 timestep, matching the single-layout sectioned runner. The first
stage retains the incoming fields for its kinetic RHS, also matching that runner.
Maxwell and Ohm source construction and the combined induction RHS use the same
model-bound compiled kernels as the single-layout runner. They are prepared once
per run; phi-dependent induction coefficients are bound to the owned slice.
Other sharding axes retain their source-reduction and derivative-reuse paths.

Under Slurm, the CLI initializes JAX using launcher discovery before building
the model. On Raven, keep the allocation's GPUs visible to all tasks and select
one device per JAX process with `GENEJAX_JAX_LOCAL_DEVICE_IDS`. Hiding all but one
GPU separately in each task caused NCCL 2.28.3 to fail with `invalid device
ordinal`; the following binding completed the four-A100 validation. Inside a
four-GPU allocation:

```bash
srun --ntasks=4 --gres=gpu:a100:4 --gpu-bind=none bash -c '
  export GENEJAX_JAX_LOCAL_DEVICE_IDS=$SLURM_LOCALID
  exec python -m genejax.cli.run params_in.txt \
    --sharding phi --distributed-backend jax --jax-mode distributed \
    --field-solve-distribution source_reduce --field-solver gmg \
    --output-distribution sharded --output-dir phi_run
'
```

For explicit startup, supply `--jax-coordinator-address HOST:PORT`,
`--jax-process-count N`, and a distinct `--jax-process-id RANK` to each process.
`GENEJAX_JAX_LOCAL_DEVICE_IDS` optionally selects comma-separated local device
IDs. Python API callers initialize JAX before calling `run_case`; importing
GeneJAX does not initialize the process group. The emulated `local` backend
continues to gather/evaluate global state and is not a distributed-memory run.

Each rank writes its own checkpoint and fields under `rank_XXXXX`. Restart with
`--restart-dir phi_run` and a namelist with `start_from_checkpoint=.true.` using
the same partitioning. Profiling and prescribed sources currently support only
the single-layout path.

The opt-in two- and three-process gates compare production electromagnetic, nonlinear
polarization, hyperdiffusion and BGK runs with unsharded direct/GMG results.
They also exercise periodic halos for uneven and one-plane shards and reject
non-scalar all-gathers in the phi runtime:

```bash
JAX_PLATFORMS=cpu JAX_DISTRIBUTED_MULTIPROCESS=1 \
  python -m pytest -o addopts='' -q \
  tests/test_run_workflow_jax_distributed_multiprocess.py -k phi
```
