# RZ scaling measurements, 2026-09-11

Branch `feat/rz-sharding`, forked from `feat/vp-sharding` at `85c8bff`.
All times below are the median of per-step slowest-host times, after five
warmup steps, over 20 measured steps. Peak memory is the maximum allocator
bytes-in-use over every GPU and logged phase, in decimal GB, not reserved HBM.

The unchanged TCV-X21 case has RZ spacing 0.0022, 83,580 spatial rows,
phi32/vp80/mu20/species2, GMG4, dt0.0004, cached bounded FERK4, FP64 CSR maps,
and 90% HBM preallocation. Layout is phi x RZ x vp x mu x species =
4 x RZ x 1 x 2 x 2. Efficiency uses the measured 4-node / 16-GPU reference.

## First validated implementation

Includes compact cached Ohm operators, sparse RZ halos, coarse owner
agglomeration and the GPU first-use collective initialization fix. CPU gates,
the mixed-convergence GPU gate 1761601, and 64-node numerical gate 1761616
passed; see [implementation and validation](rz_sharding.md).
All production jobs in this table completed and all final arrays were finite.

| Nodes | RZ parts | GPUs | Seconds/step | Efficiency | Peak GB/GPU | Job |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 16 | 0.908213 | 100.00% | 23.562 | 1761444 |
| 8 | 2 | 32 | 0.626604 | 72.47% | 12.466 | 1761617 |
| 16 | 4 | 64 | 0.431683 | 52.60% | 6.686 | 1761618 |
| 32 | 8 | 128 | 0.381529 | 29.76% | 3.873 | 1761620 |
| 64 | 16 | 256 | 0.396131 | 14.33% | 2.293 | 1761621 |

RZ=1 uses the native one-GPU-per-field-solve path; RZ>1 redistributes
field-plane ownership across mu/species and solves each plane across RZ.
This is a whole-runtime comparison, not an isolated partitioner benchmark.

The first implementation saves memory substantially but does not scale well
past 16 nodes. At 64 nodes its critical-host mean components are 0.1756 s
kinetic stages, 0.1220 s Maxwell source/solve, 0.1154 s Ohm source/solve and
0.0021 s other. These are means, so they need not sum to the median above.
The Ohm category includes the retained kinetic RHS and is not pure solver time.

The spatial partition's worst distribution ghost/owned ratio is 71.48% at
16 RZ parts (38.92% mean). The fine field operator used 13 exchange rounds.

## Final optimized implementation

Combines latency-oriented scalar field-halo coloring, balanced CSR zero
padding, and honoring the existing smoother-unroll setting of 10 in the
distributed solver. These changes were tested together, so the measurements
do not isolate the contribution of each change. The repeated 64-node
numerical gate **1761673 passed on all 64 hosts** before these performance
jobs were released. All jobs below completed with exit code 0:0, every host
logged all 20 measured steps, and all final arrays were finite.

| Nodes | RZ parts | GPUs | Seconds/step | Efficiency | Peak GB/GPU | Job |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 16 | 0.908213 | 100.00% | 23.562 | 1761444 |
| 8 | 2 | 32 | 0.619136 | 73.35% | 12.466 | 1761674 |
| 16 | 4 | 64 | 0.419027 | 54.19% | 6.686 | 1761675 |
| 32 | 8 | 128 | 0.325895 | 34.84% | 3.873 | 1761676 |
| 64 | 16 | 256 | 0.308791 | 18.38% | 2.293 | 1761677 |

The unchanged 4-node reference is reused. Time decreases by 1.2%, 2.9%,
14.6%, and 22.0% at 8, 16, 32, and 64 nodes respectively versus the first
implementation, with unchanged measured peak allocator usage. These are
single short benchmark runs, not confidence intervals or isolated kernel
measurements. The 64-node fine field halo now takes five rounds instead of
13. Coarse active owner counts remain 16 -> 8 -> 2 -> 1.

Critical-host component means in seconds (not the median total):

| Nodes | Kinetic stages | Maxwell source/solve | Ohm RHS/source/solve | Other |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 0.655594 | 0.002231 | 0.212120 | 0.037744 |
| 8 | 0.410440 | 0.052025 | 0.160465 | 0.005671 |
| 16 | 0.252511 | 0.073523 | 0.096966 | 0.003625 |
| 32 | 0.159335 | 0.086135 | 0.077801 | 0.002312 |
| 64 | 0.150764 | 0.089284 | 0.088605 | 0.001899 |

### Remaining scaling limits

This is a working, memory-scalable RZ implementation, but it does **not**
deliver good strong scaling through 64 nodes: efficiency falls below 50%
after 16 nodes and reaches 18.38% at 64 nodes. Peak allocator use decreases
10.3x from 4 to 64 nodes, while timestep throughput improves only 2.94x.

The component measurements and implementation expose the next priorities:

1. Separate fine-grid field ownership from kinetic RZ ownership. Field work
   per owner becomes too small while iterative exchange latency remains;
   the present implementation agglomerates coarse levels only.
2. Evaluate kinetic CSR/stencil outputs only on owned rows. Current plane
   kernels evaluate the two-ring field-extended domain before slicing owned
   results. At 16 RZ parts, the worst field ghost/owned ratio is 146.27%,
   in addition to the distribution halo imbalance noted above.
3. Improve graph cuts using inherited external edges and consider direct
   combined phi/RZ halo routing instead of the current two-hop exchange.
4. Shard static map/geometry descriptors explicitly. Current rank-indexed
   descriptor tables and equation hierarchy setup remain replicated;
   field equation assembly still gathers field-sized sources once per solve.

These are proposed follow-ups, not implemented changes or promised speedups.
VP+RZ composition and legacy restart/output remain explicitly unsupported;
the tested entry point is bounded direct stepping, as described in the
[implementation notes](rz_sharding.md).

## Accuracy caveat

The production input caps Krylov solves at 15 iterations. The native reference
hits that cap with a Maxwell relative residual around 3.3e-6, above its
requested 1e-10. Timing preserves this setting for comparability; finiteness
is not proof of converged field solves or long-time physical accuracy.
The numerical gate instead uses vp8/mu4 on the full spatial mesh and tighter
field settings on BOTH implementations, with strict array comparisons.

Raw logs are `/e/scratch/training2644/run_genex/csr-scaling.JOB.rankRANK.out`.
Recompute results with `tools/summarize_csr_scaling.py`, supplying
`--reference-seconds 0.9082126315042842 --reference-gpus 16`.
