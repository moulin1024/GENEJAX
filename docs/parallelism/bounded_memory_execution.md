# Bounded memory execution

Production HYPRE/BGK runs use the bounded runner (`BoundedRkRunner`) by default
with `--memory-mode auto` or `--memory-mode bounded` across both single-device
(`PhiSpeciesSharding.single_device`) and multi-device `phi_species` / `rz`
layouts, and `FeLsrk54Runner` when `--time-stepping-scheme fe-lsrk54` is
selected. (The legacy sectioned runner was retired; all production HYPRE runs
share the unified `LoweredStageBundle` path.)

Example using a four-device phi/species mesh:

```sh
genejax run params_in.txt --field-solver hypre --sharding phi_species \
  --distributed-backend jax --phi-partitions 2 --species-partitions 2 \
  --memory-mode bounded
```

Set `time_stepping_scheme = "ferk4"` in the case namelist. The same local
operators and buffer schedule also support classical RK4.

## Ownership and communication

The optional [mu-sharding extension](mu_sharding.md) partitions velocity bins
inside this same bounded runner; its benchmark uses a fixed phi/species layout.

The shared backend contract is `LocalBlock` in `backend/jax/phi_species.py`.
The existing mesh placement and halo exchange are reused. Each device owns its
phi/species block with complete mesh and velocity dimensions.

- Kinetic tiles contain one owned phi plane for the local species block.
- Static stencils read five phi planes: center and two neighbors on each side.
- Halo exchange sends only the two boundary planes, with a two-hop exchange
  when a rank owns only one plane. Interior storage is not concatenated into
  a second whole local distribution.
- Cross-species BGK coupling exchanges density, flow, and temperature moments.
  The existing collision-from-moments operator evaluates only locally owned
  species.
- Maxwell and Ohm reductions retain field-sized outputs. Species contributions
  are summed, with the Ohm boundary identity applied once after reduction.

When `rz_partitions == 1`, field-source arrays are solved on the active owner
device (`FieldOwner` or per-phi `PhiFieldOwner`) via HYPRE Maxwell and Ohm
solves, and field results are placed back on the mesh. When `rz_partitions > 1`,
`HypreRZFieldOwner` solves distributed MPI R–Z systems directly across each
plane's RZ team. The kinetic distribution is never gathered for field solves.
Native phi/species initialization builds each shard separately using the
global deterministic-noise offsets; it does not first allocate a global
distribution on GPU 0.

## Multi-host phi/species stepping

The bounded step API accepts `jax_mode="distributed"` and builds its mesh
from all initialized JAX devices, ordered by process and local device ID.
Initialize JAX before constructing the model; the model workflow also calls
the idempotent initialization helper. For Slurm, run one process per node,
expose all four GPUs, and set `GENEJAX_JAX_LOCAL_DEVICE_IDS=0,1,2,3` when using
launcher discovery. Explicit coordinator/process arguments are also supported.
The phi/species partition product must equal the global device count.

Distribution initialization uses addressable-shard callbacks. Phi halo
permutations and species-moment collectives run on the global device mesh;
cached derivatives retain the same sharding. Field-sized sources and guesses
are gathered to host buffers, the first global GPU solves Maxwell and Ohm,
and solved fields/diagnostics are broadcast back to the owning shards.
This initial field bridge uses host staging, so its cost must be included in
scaling measurements. No distribution or derivative enters this bridge.

Use `runtime_context_for_request`, `allocate_initial_state_from_request`,
`solve_initial_fields_for_runtime_state`, and `build_step_context` for this
path. The legacy `run_case` output writer and checkpoint loading explicitly
reject this layout until addressable-shard checkpoint I/O is implemented.
The older process-local axis runtime is unchanged.

The production workflow transfers initial-state ownership into the runtime
loop. Its caller frames do not retain an extra initial distribution throughout
the run. Callers of the lower-level stepping API should similarly release
unused prepared/initial-state references.

## RK buffer ownership

At internal stages, the full local buffers are:

| Buffer | Role |
|---|---|
| Original distribution | Read-only timestep anchor |
| Stage distribution | Donated and overwritten with the next stage |
| Accumulator | Donated and updated with the weighted derivative |

The derivative exists only for the current tile. Stage 1 reads
the original distribution directly and builds both outputs from each tile
derivative, without first copying the distribution into stage and accumulator.
Its Maxwell/Ohm preparation runs before these outputs are allocated. The
cached-RHS path likewise constructs both outputs directly from the original.
Later stages still need the three full local buffers listed above.

A rolling buffer preserves
the two original backward planes before overwriting the stage. Original upper
and lower boundary halos remain available until the stage finishes. This
preserves periodic and cross-device stencil reads while allowing in-place
stage advancement. Ranks execute concurrently; plane tiles within a rank
execute sequentially, with species/mesh/velocity computation local to a tile.

Donation input order matches output order. On JAX 0.4.34/CUDA, reversing that
order caused two full distribution copies even though alias accounting
reported successful donation. The compile-only check in the experiment
workspace verifies both alias sizes and temporary workspace.

## Field history and recomputation

FERK4 retains four solved field snapshots and uses the original cubic
extrapolation coefficients. It still takes three RK4 startup steps and
rebuilds history after a restart, changed timestep, or unrelated input state.
B_parallel source moments are reconstructed at internal stages.

Ohm-dependent stages make a tilewise moment pass, solve Ohm, then recompute
the pre-dynamic RHS tile for induction and RK updates. This avoids retaining
a full pre-dynamic RHS during the field solve.

The default retains no endpoint RHS. `--cache-endpoint-rhs` retains the
pre-dynamic derivative while constructing endpoint Ohm moments once enough
history is available for the next steady step. Only moments are reduced
across species; the derivative stays locally owned. After the Ohm solve,
induction is added plane by plane with donation of the retained buffer.
The next first stage donates that cache into an RK output, avoiding another
pre-dynamic evaluation. Internal RK stage buffers are released before the
endpoint pass. History still contains only fields; the cache is separate
and invalidated with history on a restart or timestep change.

Caching adds one full local distribution-sized persistent allocation.
It avoids endpoint RHS recomputation but actual peak memory depends on
compiler workspace and allocation lifetimes; measure it on the target GPU.

## Validation

`tests/test_owned_tiles.py` compares local RHS, Maxwell/Ohm moments, fused RK
updates, FERK4 startup/steady steps, cache modes, and restart behavior against
the existing operators. It checks one-plane phi shards, species-only and
combined sharding, and excludes distribution-sized all-gather/all-reduce
operations from compiled kinetic communication. The workflow gate checks
four-device FERK4 against a single-device reference with fixed collision logs.

On the rz=0.0064, phi=32, vp=80, mu=20 case, compile-only GH200 accounting
reported 18,672,844,800 bytes aliased across stage and accumulator outputs and
5,263,604,904 bytes of fused-stage temporary workspace. These are compiler
measurements, not a measured end-to-end runtime peak.


## Historical GH200 smoke results (2026-09-10, pre-HYPRE GMG4)

TCV-X21, rz=0.0064, phi=32, vp=80, mu=20, two species, GMG4, FERK4.
Bounded tests used five warmup steps and ten timed steps; the prior sectioned
baseline used five warmup steps and 100 timed steps.

| Execution | Median seconds/step | Peak live allocation per GPU | Live allocation between steps |
|---|---:|---:|---:|
| Previous sectioned, one GPU (1750819) | 3.307 | 36.53 GiB | 17.46 GiB |
| Bounded, one GPU (1751099) | 4.492 | 31.08 GiB | 8.76 GiB |
| Bounded, 2 phi × 2 species GPUs (1751146) | 1.521 | at most 11.49 GiB | about 2.2 GiB/GPU |

Both bounded jobs completed with finite final distributions and fields.
The four-GPU result includes native per-shard initialization. All field solves
remain on device 0; the speedup comes from the sharded kinetic work.

The memory numbers are JAX allocator live/peak-live bytes, including startup,
not the allocator pool reservation reported as occupied memory by nvidia-smi.
The bounded smoke runs used the default allocator cap with preallocation off;
the previous baseline reserved a 95% pool. Single-GPU steady execution is
about 36% slower in exchange for lower memory, consistent with the stated
memory-first priority. These short tests do not establish long-time physics
accuracy or multi-host scaling.

Regression gates passed for tile/solver equivalence, communication sizes,
cache/restart behavior, workflow/output compatibility, deterministic
initialization, and release of the initial state. The GPU-only noise
allocation test was skipped in the CPU regression suite; production GPU
execution was checked separately by the Slurm smoke jobs.
## Batched species moments for strong scaling

The owned-tile setup reduces collision moments one plane at a time, then
performs one species all-gather of the entire owned moment stack before the
kinetic update loop. Previously that collective ran inside every plane
iteration. With cached FERK4, this reduces species moment exchanges from
`4 * local_phi` to four per steady timestep, without exchanging distributions.

Only density, flow, and temperature are retained: the gathered stack has
`local_phi * mesh_points * 3 * total_species` entries. At rz=0.004 with
26,918 mesh points this is 41.35 MB for 1x2 and 2.58 MB for 16x2 (FP64).
Velocity-space reduction workspace remains bounded to one owned plane.
For donated stage updates these moments are computed from the input stage
before any plane is overwritten. Single-species-part execution retains its
existing fused per-plane reduction and does not allocate the moment stack.

This removes an avoidable synchronization point; it does not remove the
fixed-width phi halo traffic or the one-GPU field-solve scaling floor.

## Experimental bidirectional paired halo schedule

Set `GENEJAX_PHI_HALO_SCHEDULE=paired` before process startup to exchange the
same two-plane halos using two matchings of an even periodic phi ring:

- Even edges pair (0,1), (2,3), ... . Even ranks send their upper boundary;
  odd ranks send their lower boundary.
- Odd edges pair (1,2), (3,4), ..., (last,0). Each rank sends the other boundary.

Each round is bidirectional across its participating edges. With two phi
partitions per host this separates intra-host from inter-host edges and permits
inter-host sends and receives in the same round. The original two directional
ring rounds separated those transfers. No interpolation formula, field solve,
distribution precision, or source rank changes. Received buffers are reordered
back into the existing lower/upper contract before stencil evaluation.

Odd partition counts and one-owned-plane blocks retain the original ring and
two-hop forwarding implementation. `GENEJAX_PHI_HALO_SCHEDULE=ring` retains
the baseline everywhere. Paired exchange is experimental until GPU runtime,
peak memory, and full numerical checks establish the tradeoff; it is not a
claim of computation/communication overlap.

`GENEJAX_MAP_BATCH_ROWS` separately controls bounded interpolation batches
(default 128; permitted 1–4096). Larger values reduce loop/launch count but
can increase interpolation scratch. Keep this setting explicit in benchmark
comparisons; it is independent of halo correctness and scheduling.

## Accepted GH200 scaling profile (2026-09-11)

The following opt-in launch environment was measured with JAX 0.4.34/CUDA 12
on four-GPU GH200 nodes. Set it consistently on every process before startup:

```sh
export GENEJAX_MAP_BATCH_ROWS=1024
export GENEJAX_PHI_HALO_SCHEDULE=paired
export GENEJAX_OVERLAP_PLANES=2
export GENEJAX_OVERLAP_ALLOW_PARTIAL=0
export GENEJAX_PACK_FIELD_BRIDGE=1
export NCCL_NCHANNELS_PER_NET_PEER=8
export NCCL_P2P_NET_CHUNKSIZE=524288
export XLA_PYTHON_CLIENT_PREALLOCATE=true
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
export JAX_ENABLE_X64=true
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_enable_latency_hiding_scheduler=true"
```

Use bounded FERK4 with endpoint RHS caching and one owner GPU for field solves.
No AutoPGLE or experimental profile-sharing patch is required. These settings
are a measured hardware-specific profile, not new universal defaults.

The local/toroidal RHS split exposes local spatial/velocity work and collisions
independently of distribution halos. Its temporary prefix is bounded to two
owned planes. By default it is enabled only when the entire local phi block
fits that bound; single-phi-part execution and larger blocks use the fused
path. Partial-prefix experiments increased compiler workspace and regressed
performance, so `GENEJAX_OVERLAP_ALLOW_PARTIAL=1` is diagnostic only.
Actual overlap remains limited: a traced selected-profile step had about
143 ms of halo-kernel activity with only 1.4 ms overlapping non-NCCL kernels.
Thus the speedup is not evidence that halo traffic is fully hidden.

The optional packed field bridge gathers matching rank-2 fields together and
broadcasts results plus failure status in one payload. Aligned uint64 transport
under x64 JAX preserves mixed result dtypes without byte-reduction promotion
inflating traffic. No distribution or endpoint derivative is host-gathered.

TCV-X21: rz=0.004, phi=32, vp=80, mu=20, species=2, GMG4, cached FERK4.
Each run uses five warmup and five timed steps. Reported time is the median
of the slowest rank at each timed step; speedup uses the same-code 1x1 run.
Peak memory is maximum live allocation across devices, including startup,
in decimal GB, not the reserved 90% allocator pool.

| Phi x species | GPUs | Job | Seconds/step | Speedup | Efficiency | Peak GB/GPU |
|---|---:|---|---:|---:|---:|---:|
| 1x1 | 1 | 1758288 | 7.925284 | 1.00x | 100.0% | 79.52 |
| 1x2 | 2 | 1758289_1 | 4.414589 | 1.80x | 89.8% | 48.58 |
| 2x2 | 4 | 1758289_2 | 2.288663 | 3.46x | 86.6% | 26.37 |
| 4x2 | 8 | 1758290 | 1.308700 | 6.06x | 75.7% | 15.03 |
| 8x2 | 16 | 1758291 | 0.753837 | 10.51x | 65.7% | 10.44 |
| 16x2 | 32 | 1758292 | 0.452840 | 17.50x | 54.7% | 8.35 |

All ranks completed with finite output. The user accepted a 50% efficiency
threshold at 32 GPUs; this short sweep exceeds it. Finite output is not a
long-time physics validation. Separate kernel/RK/cache reference tests and
the two-host GPU numerical gate (1758088) cover numerical equivalence.
The multi-host production output/checkpoint restriction above still applies.

Tracing identified insufficient NCCL channels per peer, serial directional
halo rounds, and excessive interpolation loop launches. Paired rounds plus
the explicit transport profile reduced representative 32-GPU halo-kernel
activity from about 346 ms to 139 ms before the RHS split. Kernel durations
include waiting, not just transferred-byte bandwidth. Remaining costs include
network halo traffic and the intentionally centralized field-source/solve
bridge; neither is eliminated by this profile.
