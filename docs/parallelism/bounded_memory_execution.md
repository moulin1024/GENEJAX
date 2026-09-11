# Bounded memory execution

Production GMG/BGK runs select the bounded runner with `--memory-mode auto`
(the default) for single-device and one-host `phi_species` execution.
Use `--memory-mode bounded` to require it or `--memory-mode legacy` to retain
the sectioned runner. Explicit bounded mode rejects unsupported physics/layouts;
auto preserves the existing runner for prescribed sources, additional relaxation,
profiling, and multi-process axis execution.

Example using the existing four-device phi/species mesh:

```sh
python -m genejax.run params_in.txt --sharding phi_species \
  --distributed-backend jax --phi-partitions 2 --species-partitions 2 \
  --memory-mode bounded
```

Set `time_stepping_scheme = "ferk4"` in the case namelist. The same local
operators and buffer schedule also support classical RK4.

## Ownership and communication

The shared backend contract is `LocalBlock` in `backend/phi_species.py`.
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

The field-source arrays are transferred to mesh device 0. GMG Maxwell and Ohm
solves execute there, and field results are placed back on the existing mesh.
No field solve partitions a mesh plane over GPUs. The kinetic distribution is
never gathered for these solves. Native phi/species initialization builds each
shard separately using the existing global deterministic-noise offsets; it
does not first allocate a global distribution on GPU 0. Legacy checkpoint
loading, output, and existing multi-process execution retain their previous
behavior.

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


## GH200 smoke results (2026-09-10)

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
