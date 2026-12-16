# Minimum-memory execution

Opt in with `RunRequest(..., memory_mode="minimum", cache_endpoint_rhs=False)`
or CLI `--memory-mode minimum`. This is a memory-priority policy, HBM-only by default,
for the bounded production HYPRE/BGK RK4/FERK4/FE-LSRK54 path, not a different
physics model or a claim of mathematically minimal storage.

## What changes

- Kinetic stencil evaluation slices at most two local mu points **before** CSR maps,
  toroidal interpolation, and VP derivatives. The map/derivative temporaries
  therefore do not contain the entire local mu extent. A counted loop writes
  slices into a single plane-sized RHS output.
- Native distribution layout and logical shape are retained. Two-point tiles
  preserve a nontrivial contiguous mu dimension for CSR dense columns. Odd
  tails are evaluated separately without padding the whole distribution.
- Tuple phi stencils are required; overlap-prefix buffers, prefix unrolling,
  and retained VP-halo reuse are disabled regardless of performance overrides.
- FERK4 keeps field history only. The endpoint distribution derivative is
  recomputed, never retained; requesting RHS caching is an explicit error.
- Predicted stages form only B-par, not the discarded Maxwell sources.
- Maxwell and B-par moments use two-point mu tiles and explicit linear
  reductions with the original quadrature weights. Only the reduced fields
  cross species/velocity groups; no collective is added inside the tile loop.
  This avoids a distribution-sized BLAS packing/transpose temporary during
  startup field solves. Collision normalization and field equations are unchanged.

This serializes local mu work, not devices. The current production kinetic
operator has no mu derivative; slicing mu does not introduce artificial
velocity boundaries. Global quadrature weights and mathematical moment
definitions are preserved; tiled summation changes floating-point reduction
order. VP halos are sliced consistently when evaluating each mu tile.
Moment and distribution-halo collectives remain outside the local mu loop;
no extra per-mu communication is added.

The policy applies to single-device, phi/species, VP/mu, and the existing RZ
paths. Existing restrictions still apply, including unsupported combined VP+RZ
and RZ legacy output/restart. It does not implement the independent field
decomposition or joint spatial/velocity layout proposed for future scaling.

## Limits and fair measurement

Classical RK4 still uses three full distributions at intermediate stages:
the step input, stage, and accumulator. Stage/accumulator donation is retained.
There is also plane-sized scratch, halo storage, moments, static metadata and
field-solver workspace. This mode bounds one major source of temporary
memory; it does not make the entire memory footprint independent of mesh size
or reduce classical RK4 to two distribution buffers.

By itself it does not page distributions into Grace memory, change precision, change
the field tolerance, or rely on allocation failure as a paging mechanism.
The one-node maximum must be measured across initialization, FERK4 startup,
steady stepping and diagnostics, with headroom below the allocator limit.
Reserved HBM is not live memory; compare allocator peak bytes-in-use.

The separately selected [Grace managed-memory allocator](grace_memory.md)
extends capacity beyond HBM. Its logical live-byte counters include managed
allocations across both memory tiers and must not be labelled HBM usage.

Use a single fixed problem that fits one node for the full scaling sweep.
Use this mode at every node count and report both seconds/step and
`T_one_node / (nodes * T_nodes)`. Also retain an absolute-runtime comparison
against the throughput-oriented cached mode. A slower one-node denominator
alone is not evidence of improved parallel communication.

## Benchmarking

The existing worker accepts `GENEJAX_MEMORY_MODE=minimum`; its default remains
`bounded` with endpoint caching. The Python benchmark accepts
`--memory-mode minimum`. Both the requested mode and effective tile/cache/
overlap settings are logged. Five warmup steps precede timed samples.

Compiler layout selection is important: the first implementation's unpinned
outer mu loop caused XLA to transpose the complete step input and stage
outputs. Audit 1762979 reported 44.210 GB of first-stage scratch and
52.536 GB of advance scratch. One-node job 1762840 failed to allocate that
workspace; the finer probe 1762851 was cancelled. Those runs are not evidence
of memory savings. Explicit non-default distribution layouts reduced some
scratch in audit 1762993 but were rejected by the initial-distribution
comparison in GPU gate 1763013; that path was removed.
Compiler-only checks use `GENEJAX_COMPILE_STATS=1` and
`GENEJAX_COMPILE_ONLY=1`; they do not constitute completed timestep benchmarks.

The native-layout two-point stencil version passed seven CPU gates and the
two-node GPU equivalence gate 1763094. Thirty-nine existing owned-tile/RZ/VP regressions
also passed after the common static-call factoring. GPU compiler audit
1763093 gives:

| Kernel | Temporary GB/GPU | Donated/aliased GB/GPU |
| --- | ---: | ---: |
| First stage | 11.915 | 0 |
| Intermediate stage | 17.232 | 34.234 |
| Final stage | 12.808 | 17.117 |
| Uncached Ohm source | 11.736 | 0 |

These figures are compiler workspace, **not** total live memory. First stage
also has 17.171 GB of input arguments and 34.234 GB of outputs; intermediate
stages retain the original distribution alongside the donated stage and
accumulator. Total allocator peak is measured separately in complete runs.

Before tiled Maxwell moments, job 1763098 completed rz=0.0022 on one node at
4.327076453 s/step and 69.158 GB/GPU peak, versus the fresh cached reference
1762839 at 3.250217847 s/step and 81.512 GB/GPU. The rz=0.002 probe 1763100
completed its first step at 82.817 GB peak but then failed allocating a
20.603 GB Maxwell-source temporary during startup. This motivated the
bounded Maxwell moment pass above; it is not a successful capacity result.

`tests/test_minimum_memory.py` checks random full-physics RHS, Maxwell/B-par and Ohm sources,
first/advance/final stages, donation and five-step FERK4 equivalence against
cached execution. Cases include odd local mu extents, phi/species, VP and RZ/mu
ownership. The multi-host numerical worker can compare minimum-mode shards
against the normal cached reference using the same environment switch.

## Historical minimum-mode comparison (pre-HYPRE GMG4)

Final two-point stencil plus Maxwell-moment tiling passes all seven new CPU
tests and the two-node GPU numerical gate **1763206**. The five existing RZ
integration tests also passed again after the final source-call refactor.

TCV-X21, rz=0.0022 (83,580 rows), phi32/vp80/mu20/species2, GMG4, dt0.0004,
FP64, five warmup and ten measured steps. Times use the median of each step's
slowest host; every host completed with finite output. All rows here use
the existing 90% preallocated BFC allocator, not the platform experiment.

| Mode | Nodes | phi x vp x mu x species | Seconds/step | Peak GB/GPU | Job |
| --- | ---: | --- | ---: | ---: | ---: |
| Bounded, cached | 1 | 2 x 1 x 1 x 2 | 3.250218 | 81.512 | 1762839 |
| Minimum | 1 | 2 x 1 x 1 x 2 | 4.386464 | 69.158 | 1763207 |
| Minimum | 2 | 4 x 1 x 1 x 2 | 2.197193 | 43.306 | 1763208 |

The mode reduces one-node allocator peak by 15.2% at a 35.0% timestep-time
cost. Its matched one-to-two-node efficiency is 99.82%. This is one short
run per setting, not evidence of >50% efficiency through 128 nodes.

The final BFC rz=0.002 probe **1763209** passed the former Maxwell allocation
point but failed allocating 20.716 GB of intermediate-stage workspace.
It reached 82.817 GB allocator peak on its first completed step. The
allocator's free-block pattern is consistent with fragmentation; that case
is not claimed to fit with the 90% BFC pool.

For capacity experiments the worker accepts
`GENEJAX_MEMORY_ALLOCATOR=platform`. It sets
`XLA_PYTHON_CLIENT_ALLOCATOR=platform` and disables preallocation before JAX
startup. This is a separate launch-time tradeoff, not a silent API default.
The [JAX allocator documentation](https://docs.jax.dev/en/latest/gpu_memory_allocation.html)
describes this allocator as releasing unused allocations, at a performance
cost. The 90% pool size is not a hard memory cap for this allocator.
If allocator statistics are unavailable, the summarizer reports a null
peak, not zero. `tools/watch_gpu_memory.sh` optionally records whole-device
memory use every 100 ms; this is a sampled physical-occupancy high-water mark,
not allocator bytes-in-use and not an exact transient peak.

## Completed larger-capacity probe

The final minimum mode **with the platform allocator** completed rz=0.002
on one and two nodes. This mesh has 100,475 RZ rows, 20.21% more than the
83,580-row rz=0.0022 reference. Phi32/vp80/mu20/species2, GMG4, FP64,
dt0.0004 and the five-warmup/ten-measured-step protocol are unchanged.
Both Slurm jobs exited successfully and every host reported finite output.

| Nodes | phi x vp x mu x species | Seconds/step | Efficiency vs 1 node | Sampled physical high-water GB/GPU | Job |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | 2 x 1 x 1 x 2 | 6.515803 | 100% | 85.074 | 1763298 |
| 2 | 4 x 1 x 1 x 2 | 3.706859 | 87.89% | 54.074 | 1763299 |

Times take the slowest host at each measured step before taking the median.
Physical memory samples are the maximum across all devices and hosts:
81,133 MiB (79.231 GiB) and 51,569 MiB (50.360 GiB), respectively.
These are **not directly comparable** to the BFC allocator peaks above.
Platform-allocator counters are unavailable; their summarized peak remains
null. Sampling can miss brief transients. This proves that this larger short
run fits, not that it is the maximum capacity or that 128-node scaling is solved.

Raw evidence is under `/e/scratch/training2644/run_genex`:
`csr-scaling.1763298.rank0.out`, `csr-scaling.1763299.rank{0,1}.out`,
and the matching `gpu-memory.<job>.<rank>.csv` files.
Three summary regression tests cover missing and valid allocator counters.

Reproduce the one-node capacity run from the benchmark output directory:

```bash
export GENEJAX_REPO_DIR=/e/home/jusers/lin13/jupiter/genejax
export GENEJAX_MEMORY_MODE=minimum GENEJAX_MEMORY_ALLOCATOR=platform
export GENEJAX_TRACE_WRAPPER="$GENEJAX_REPO_DIR/tools/watch_gpu_memory.sh"
export GENEJAX_TUPLE_STENCIL=1 GENEJAX_BPAR_ONLY=1
export GENEJAX_BATCH_FIELD_DISPATCH=1 GENEJAX_GMG_SMOOTHER_UNROLL=10
export GENEJAX_OVERLAP_PLANES=0 GENEJAX_MU_MESH_ORDER=species_mu_phi
export GENEJAX_FIELD_OWNER_PLACEMENT=mu_round_robin
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export XLA_FLAGS=--xla_gpu_enable_command_buffer=+CONDITIONALS
sbatch --nodes=1 --ntasks=1 --ntasks-per-node=1 --cpus-per-task=288 \
  --gres=gpu:4 --mem=0 "$GENEJAX_REPO_DIR/tools/run_csr_scaling.sh" \
  /e/scratch/training2644/run_genex/bounded_rz002_4gpu.4iKNRy 2 1 2 10 1 1
```

For the matching two-node run, change `--nodes` and `--ntasks` to 2 and
the first argument after the case directory (phi partitions) from 2 to 4.
Allocator selection must happen before JAX startup; `memory_mode="minimum"`
alone does not select the platform allocator.

The timing input retains its existing 15-iteration Krylov cap and may not
converge the fields to the requested tolerance. Short-run numerical
equivalence and finite outputs are not long-time physical validation.
In these rz=0.002 runs the reported final Maxwell relative residuals are
approximately 1.8e-5 to 2.0e-5, above the requested 1e-10 tolerance. Retain
this distinction between a memory/scaling benchmark and a converged physics run.
