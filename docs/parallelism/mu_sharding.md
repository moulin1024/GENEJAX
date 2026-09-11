# Bounded mu sharding

## Full CSR doubling sweep

`tools/submit_csr_scaling.sh CASE_DIR [TIMED_STEPS]` submits the eight layouts
from 1 to 128 active GPUs. Its worker `tools/run_csr_scaling.sh` fixes CSR,
FP64, cached FERK4, phi-owner field solves, `mu_phi_species` physical
placement, paired conditional halos, and 90% HBM preallocation. Experimental
fused maps, prefix unrolling, and smoother unrolling are disabled. The
benchmark verifies the active JAX device count against the requested layout.
This partition reserves whole nodes even for one/two active GPUs; GPU
efficiency is not a node-allocation or billing efficiency.

The 2026-09-11 sweep uses TCV-X21 rz=0.004, phi=32, vp=80, mu=20,
two species and GMG4, with five warmup and ten measured steps per job.
Logs are `csr-scaling.JOB.rankRANK.out` in the submission directory.
Use the newly measured 1-GPU result for this sweep's efficiency denominator.

| phi x vp x mu x sp | Active GPUs | Nodes | Job |
| --- | ---: | ---: | ---: |
| 1 x 1 x 1 x 1 | 1 | 1 | 1759905 |
| 1 x 1 x 1 x 2 | 2 | 1 | 1759906 |
| 2 x 1 x 1 x 2 | 4 | 1 | 1759907 |
| 4 x 1 x 1 x 2 | 8 | 2 | 1759908 |
| 8 x 1 x 1 x 2 | 16 | 4 | 1759909 |
| 16 x 1 x 1 x 2 | 32 | 8 | 1759910 |
| 16 x 1 x 2 x 2 | 64 | 16 | 1759911 |
| 16 x 1 x 4 x 2 | 128 | 32 | 1759912 |

Measured CSR sweep results (jobs 1759905–1759912):

| phi x vp x mu x sp | GPUs | Seconds/step | Speedup vs 1 GPU | Strong efficiency | Peak GB/GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 x 1 x 1 x 1 | 1 | 3.707541 | 1.00x | 100.00% | 79.543 |
| 1 x 1 x 1 x 2 | 2 | 1.931454 | 1.92x | 95.98% | 48.323 |
| 2 x 1 x 1 x 2 | 4 | 1.006030 | 3.68x | 92.13% | 26.131 |
| 4 x 1 x 1 x 2 | 8 | 0.637072 | 5.82x | 72.75% | 14.983 |
| 8 x 1 x 1 x 2 | 16 | 0.406929 | 9.11x | 56.94% | 10.441 |
| 16 x 1 x 1 x 2 | 32 | 0.261441 | 14.18x | 44.32% | 8.013 |
| 16 x 1 x 2 x 2 | 64 | 0.157305 | 23.57x | 36.83% | 4.049 |
| 16 x 1 x 4 x 2 | 128 | 0.102874 | 36.04x | 28.16% | 2.824 |

All cases completed successfully with finite output on every rank. These
efficiencies use the matching CSR one-GPU result (3.707541 s/step), not the
older tiled one-GPU reference. The 128-GPU CSR case is the fastest measured
case, but the efficiency loss beyond 16 GPUs remains under investigation.

## Implementation

The bounded `phi_species` step API supports `mu_partitions` in addition to
phi/species partitions. The distribution retains its global axis order
`(phi, species, mesh, vp, mu)`. Mesh and vp remain completely local.
With mu partitions >1, the logical device mesh is `(phi, mu, species)`;
the original two-dimensional mesh is unchanged for mu=1. The opt-in
`GENEJAX_MU_MESH_ORDER=mu_phi_species` physical placement keeps adjacent
phi/species blocks together on a node, prioritizing distribution halos over
the smaller mu moment reductions. The default is `phi_mu_species`.

```python
request = RunRequest.from_paths(
    params, sharding="phi_species", distributed_backend="jax",
    jax_mode="distributed", phi_partitions=16, species_partitions=2,
    mu_partitions=2, memory_mode="bounded", cache_endpoint_rhs=True,
    time_stepping_scheme="ferk4",
)
```

The CLI also accepts `--mu-partitions`; combined mu sharding requires the
bounded production GMG/BGK path. The existing standalone `--sharding mu`
axis runtime is separate and unchanged. Multi-host production output and
checkpoint loading remain unsupported; use the direct step API/benchmark.

## Ownership and reductions

- Mu coordinates and quadrature weights are sliced together. The original
  global quadrature is not reconstructed on each shard.
- Static Vlasov, BGK evaluation and induction operate only on owned mu bins.
  There is no mu stencil or mu distribution halo in the supported physics.
- Reduce raw density, parallel momentum and energy over mu before computing
  flow, temperature, floors or the Coulomb logarithm. Normalized moments
  then cross species. Reductions are batched outside the phi-plane loop.
- Maxwell and Ohm source contributions are summed over both mu and species;
  Ohm's affine target-boundary identity is applied only once.
- Fields are replicated over mu/species. By default, multi-host field solves
  use the global owner. With `GENEJAX_FIELD_OWNERS=phi`, the mu=0, species=0
  GPU of each phi block solves its independent local planes. Each individual
  R–Z GMG/Krylov system remains entirely on one GPU. Field-sized results are
  broadcast within the phi group using device collectives, without host
  staging or gathering all phi planes. Global diagnostics report the worst
  residual and iteration count across phi owners. Distribution, RK
  accumulators and cached derivatives never enter either field path.
- Initial distribution callbacks use global mu indices, including noise.
  The existing neutrality correction uses a complete single velocity plane
  before slicing; no complete toroidal distribution is initialized per GPU.
- The fixed initial Coulomb logarithm uses the same bounded moment path.
- With mu sharding, the independent local-RHS prefix is evaluated one phi
  plane at a time. Unrolling two planes at local_mu=10 produced roughly
  9.1–9.3 GB of compiler temporaries on GH200; the bounded prefix reduces
  this to 2.4–3.1 GB. Devices still execute concurrently, and mu=1 retains
  its previous implementation. This is a workspace bound, not a guarantee
  of halo/compute overlap.
- Mu partitions must divide the global mu count. For 20 points, the requested
  sweep is 1, 2, 4 partitions (20, 10, 5 points per GPU), not 3.

## Scaling protocol

Keep TCV-X21 rz=0.004, phi=32, vp=80, mu=20, two species, GMG4, cached FERK4
and the accepted GH200 launch settings fixed. Compare layouts in the user's
`phi x vp x mu x species` order: `16x1x1x2`, `16x1x2x2`, `16x1x4x2`.
These require 8, 16, 32 four-GPU nodes respectively.

From an output directory, submit (set `GENEJAX_REPO_DIR` if necessary):

The benchmark launcher defaults to phi-owner fields and the
`mu_phi_species` physical placement. Both can be explicitly overridden;
the library defaults remain unchanged for compatibility.

```sh
export GENEJAX_FIELD_OWNERS=phi
export GENEJAX_MU_MESH_ORDER=mu_phi_species
sbatch --nodes=8  --ntasks=8  /path/to/genejax/tools/submit_mu_scaling.sh /path/to/case 1
sbatch --nodes=16 --ntasks=16 /path/to/genejax/tools/submit_mu_scaling.sh /path/to/case 2
sbatch --nodes=32 --ntasks=32 /path/to/genejax/tools/submit_mu_scaling.sh /path/to/case 4
```

Use five warmup and ten measured steps. Report the median of per-step
maximum rank time and maximum allocator peak-live bytes over all GPUs.
The acceptance criterion is **greater than 50% strong-scaling efficiency
relative to one GPU**, `T(1 GPU) / (N_GPU * T(N_GPU))`, at 32, 64 and 128 GPUs.
The 32-GPU run anchors the mu sweep but is NOT the efficiency denominator.
Incremental efficiency `T(mu=1) / (mu_parts * T(mu_parts))` is supplementary
only and cannot establish acceptance. The refreshed single-GPU reference
(job 1758806) is 7.977953655 s/step; 64/128 GPUs must beat 0.249311/0.124656 s
per step respectively. This unsharded path is unaffected by the phi-owner
option. Global-owner 64/128-GPU measurements do not meet the criterion;
phi-owner scaling must be measured independently. Repeat the sweep before
interpreting small timing changes. Replicated mesh storage and remaining
communication provide non-scaling floors.

`tools/summarize_mu_scaling.py` checks completion on every rank before
reporting timing, memory, single-GPU speedup and strong-scaling efficiency.
Supply the measured reference with `--single-gpu-seconds`. CPU tests in
`tests/test_mu_owned_tiles.py` cover quadrature/RHS, moments, Ohm boundary
identity, donation, initial noise, FERK4 history/cache and startup logarithms.
`tests/phi_species_multihost_worker.py` accepts `GENEJAX_MU_PARTS` for a
multi-host reference comparison. Finite large-case output alone is not a
numerical equivalence test.

The phi-owner path passed four-step cached-FERK4 comparisons against the
unsharded reference on two and four nodes (jobs 1758996 and 1758997), with
mu=20, vp=80 and mu partitions 2 and 4. `tests/test_phi_field_owner.py` also
uses runtime callbacks to verify that only one GPU per phi block executes
each solve, checks field replication, and checks global diagnostics. Local
phi batches can stop at different iterations from the global batch; the
per-system convergence tolerances and solver precision remain unchanged.

### First phi-owner sweep (2026-09-11)

Same-code single-GPU reference: 7.977953655 s/step (job 1758806).
Five warmup and ten timed steps; median of the slowest rank at each step.
Peak is maximum allocator peak-live GB per GPU, not the 90% reserved pool.

| Layout (phi x vp x mu x sp) | GPUs | Job | Seconds/step | Efficiency vs 1 GPU | Peak GB/GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 x 1 x 1 x 2 | 32 | 1759014 | 0.411147 | 60.64% | 8.329 |
| 16 x 1 x 2 x 2 | 64 | 1759015 | 0.245295 | 50.82% | 4.200 |
| 16 x 1 x 4 x 2 | 128 | 1759016 | 0.152660 | 40.83% | 2.806 |

All ranks completed with finite distributions and fields. The 64-GPU result
only narrowly clears 50% and needs repetition; 128 GPUs still fails the
requested criterion. At 128 GPUs the rank-zero mean components were 90.9 ms
kinetic, 19.2 ms Maxwell (including sources), 36.5 ms Ohm (including kinetic
source construction), and 4.8 ms other. These are not solver-only timings.

The separately instrumented 128-GPU run 1759039 completed on every rank.
Rank-zero median detailed costs: Maxwell source 1.22 ms, Maxwell
solve/broadcast 15.37 ms, cached Ohm source 28.65 ms, Ohm solve/broadcast
4.80 ms, endpoint induction 0.58 ms. Synchronizing these inner timings
can perturb execution; use the clean sweep above for acceptance. No global
field gather or host-staging bridge is involved in these solve timings.

### Follow-up 128-GPU execution-setting trials

All three jobs completed with finite output on every rank. They retain
phi-owner fields, `mu_phi_species` placement, and unchanged numerical policy.

| Job | Split prefix planes | Map batch rows | Seconds/step | Efficiency vs 1 GPU | Peak GB/GPU |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1759040 | 0 | 1024 | 0.156610 | 39.80% | 2.806 |
| 1759041 | 2 | 2048 | 0.139610 | 44.64% | 2.806 |
| 1759042 | 2 | 4096 | 0.138245 | 45.08% | 2.806 |

The fused (no-prefix) option did not improve the 128-GPU result. Larger
tiles reduced time without increasing the observed lifetime peak, but the
2048/4096 difference is small and has not been repeated. The launcher keeps
1024 rows as its common baseline; select a larger tile explicitly with
`GENEJAX_MAP_BATCH_ROWS`. The 4096 result is a tuned configuration, not a
same-settings replacement for the first sweep. It still needs about 9.8%
less timestep time to exceed 50% efficiency against the measured one-GPU
reference. Further kinetic/halo improvements and clean repeated sweeps are
required before accepting the overall scaling objective.
