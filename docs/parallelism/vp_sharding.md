# Bounded VP sharding — 2026-09-11

> **Status:** VP sharding is integrated on `main` (`OwnedTileKernels`,
> `--vp-partitions`). RZ sharding has also since been implemented
> ([rz_sharding.md](rz_sharding.md)), and the field solver moved from GMG4 to
> HYPRE XLA FFI. The dated GH200 measurements below preserve the original
> 2026-09-11 pre-HYPRE scaling sweep.

## Ownership and numerical contract

The existing `phi_species` bounded production runtime now accepts
`RunRequest.vp_partitions` / CLI `--vp-partitions`. The distribution retains
its global `(phi, species, RZ, vp, mu)` order. With VP partitioning the logical
device mesh is `(phi, vp, mu, species)`; VP=1 preserves the previous mesh API.
RZ and each individual field equation remain local to a solver GPU.

- VP partitions must evenly divide the global VP count, with at least two
  owned cells per shard. The requested VP=16 case has five owned cells.
- Fourth-order VP derivatives and hyperdiffusion exchange two cells per
  neighbor. Ghosts are zero only at the two global velocity endpoints;
  internal interfaces use neighbor data, not local zero padding.
- Boundary snapshots are taken outside the owned-phi loop, before donated
  RK stage buffers are overwritten. No full-distribution velocity gather
  or concatenation of the complete owned distribution and halos is needed.
- Coordinates and original global quadrature weights are sliced together;
  global velocity spacing is retained. Initial noise uses global indices.
- Collision raw moments are summed over mu/VP before normalization and
  floors; normalized moments then cross species. The initial Coulomb log
  uses this bounded path even when VP is partitioned without mu.
- Maxwell and Ohm moments reduce over species/mu/VP. Ohm's affine boundary
  identity is inserted once, after reduction.
- Ohm lambda uses the identity `sum(w * Df) = sum((D^T w) * f)`.
  Transpose the original global zero-ghost stencil into quadrature weights
  **before** slicing those weights. This removes a derivative halo pass
  for lambda without changing the discrete operator or precision.
- `GENEJAX_FIELD_OWNERS=phi` keeps field sources/results replicated over
  velocity/species. Owner mode solves on VP=0, species=0 and the selected
  mu owner; redundant mode solves on every replica. Each RZ system is still
  entirely on one GPU. Global diagnostic maxima use the existing grouped
  reductions and a compiler barrier, not a new full-mesh solver communicator.
- FERK4 history still contains fields only. Optional endpoint RHS caching
  retains one derivative with explicit donation; no distribution history
  has been added.

## Optional optimizations

`GENEJAX_REUSE_VP_HALOS=1` retains the two boundary buffers already produced
by the endpoint Ohm source kernel through the field solve. Endpoint induction
then consumes them without repeating VP communication. The cached RHS is
still donated. This extends boundary-buffer lifetime; it is not a promise
of lower peak memory or faster execution on every placement. Default: off.

`GENEJAX_BPAR_ONLY=1` computes only B-par at predicted FERK4 stages, instead
of computing and reducing all four Maxwell sources and discarding three.
The same B-par kernel and global reduction are used. Default: off pending a
complete matched optimized sweep; the initial five-layout reference uses
the original path.

`GENEJAX_VP_MESH_ORDER` accepts any permutation of `phi`, `vp`, `mu`,
`species`, or `phi_vp_2x2`. Devices are ordered by process and local device
ID before placement. On four-GPU GH200 nodes:

| Placement | Consecutive devices / node for this sweep |
| --- | --- |
| `species_mu_vp_phi` (default) | Four phi ranks; prioritize phi halos |
| `species_mu_phi_vp` | Four VP ranks when VP>=4; prioritize VP halos |
| `phi_vp_2x2` | Two phi × two VP ranks; requires both counts even |

Placement changes ownership-to-device mapping, not the numerical stencil.
VP=1 uses `GENEJAX_MU_MESH_ORDER`, as before.

## Reproduction and measurement

Case: `/e/scratch/training2644/run_genex/bounded_rz0022_4gpu.ugpk7z`.
TCV-X21, rz=0.0022, 83,580 RZ points, phi=32, vp=80, mu=20, two species,
GMG4, dt=0.0004, FP64 CSR interpolation, bounded cached FERK4.
JAX module `jax/0.4.34-CUDA-12`, Python 3.12.3, one JAX process per node,
four GPUs/node, 90% HBM preallocation, paired conditional phi halos,
smoother unroll=10, batched field dispatch, `+CONDITIONALS` command buffers.

From the run/output directory:

```sh
export GENEJAX_REPO_DIR=/e/home/jusers/lin13/jupiter/genejax
export GENEJAX_REUSE_VP_HALOS=0 GENEJAX_BPAR_ONLY=0
export GENEJAX_VP_MESH_ORDER=species_mu_vp_phi
export GENEJAX_FIELD_OWNER_PLACEMENT=mu_zero
bash "$GENEJAX_REPO_DIR/tools/submit_vp_scaling.sh" \
  /e/scratch/training2644/run_genex/bounded_rz0022_4gpu.ugpk7z 20
```

Each case uses five warmup and twenty measured steps. Startup, compilation
and FERK4 history filling are excluded. The reported step rate is the median
of the **slowest host at each measured step**, with every rank required to
finish and report finite final distribution and fields. Efficiency is
`T16 / (VP_parts * Tcurrent)`: the reference is 16 GPUs, not one GPU or the
older four-GPU baseline. Peak is maximum allocator bytes-in-use over all
GPUs and all sampled phases, in decimal GB; it is not the reserved 90% pool
(91.805 GB/GPU). The benchmark also performs a global final finite check;
the smaller-communicator guarantee above applies to solver diagnostics.

## Initial complete sweep

| phi × vp × mu × sp | GPUs | Nodes | Job | Seconds/step | Efficiency | Peak GB/GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 × 1 × 2 × 2 | 16 | 4 | 1761029 | 0.901001 | 100.00% | 23.562 |
| 4 × 2 × 2 × 2 | 32 | 8 | 1761030 | 0.412926 | 109.10% | 12.172 |
| 4 × 4 × 2 × 2 | 64 | 16 | 1761031 | 0.277352 | 81.21% | 8.774 |
| 4 × 8 × 2 × 2 | 128 | 32 | 1761032 | 0.193892 | 58.09% | 8.774 |
| 4 × 16 × 2 × 2 | 256 | 64 | 1761033 | 0.161497 | 34.87% | 8.774 |

All five jobs completed with finite results on every host. The >100% result
at VP=2 is a measured ratio, not evidence of ideal linear scaling: local
kernel shapes change, and VP>1 uses the adjoint Ohm-moment formulation.

## Validation

- 16 VP tests: all requested stencil partitions; odd partitions and the
  minimum two-cell width; random RHS, moments and induction; RK donation;
  endpoint halo reuse; balanced placement; initialization and five cached
  FERK4 steps; invalid layouts. HLO checks retain full-stage donation and
  prohibit collectives in the halo-reusing induction finish kernel.
- 58 existing owned-tile, mu, phi/species, field-owner and FERK4 tests passed.
- Nine sparse/tiled map tests passed. A workflow run passed 35 tests with
  four distributed-in-process cases deselected. The broader invocation hit
  JAX's initialization-order error in those cases (distributed initialization
  after prior JAX calculations); they are not claimed as passing.
- Actual multi-host GPU numerical gates passed: 1760977 (VP=2), 1760982
  (VP=16), 1761076 (VP=16 plus endpoint halo reuse and VP-local placement),
  1761097 (balanced placement), and 1761103 (B-par-only, reuse and redundant
  field solves). Four-step distribution/field/RHS comparisons use
  rtol=3e-9, atol=3e-10; initial distributions match exactly.

## Remaining scaling limit

At VP=16 each GPU owns approximately 267.456 MB of distribution data,
but its two 2-cell VP boundary buffers total 213.965 MB (80% of owned f).
At a two-cell local VP width the ratio would be 200%. Moment and field
communication still scales with the full owned RZ/phi block rather than
the shrinking velocity count. This motivates investigating another spatial
ownership axis; it does not establish that RZ sharding will scale well.
Field-line interpolation connectivity and field-solver placement need their
own design and measurements. No RZ sharding implementation is included.

## Optimization comparisons and stopping point

All submitted performance jobs completed successfully. Machine-readable
records, including launch environments and each row's reference, are in
[vp_scaling_20260911.json](vp_scaling_20260911.json).

| Job | GPUs | Placement | Field solve | Reuse VP halos | B-par only | Seconds/step |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| 1761087 | 64 | VP-local | owner | 1 | 0 | 0.303798 |
| 1761088 | 256 | phi-local | owner | 1 | 0 | 0.174794 |
| 1761089 | 256 | VP-local | owner | 1 | 0 | 0.148250 |
| 1761090 | 256 | VP-local | redundant | 1 | 0 | 0.155028 |
| 1761098 | 256 | balanced 2×2 | owner | 1 | 0 | 0.143955 |
| 1761104 | 256 | balanced 2×2 | owner | 1 | 1 | 0.141741 |
| 1761105 | 16 | phi-local (VP=1) | owner | n/a | 1 | 0.894588 |

Job 1761087 uses ten measured steps; the others use twenty, all after five
warmup steps. `phi-local` means `species_mu_vp_phi`, `VP-local` means
`species_mu_phi_vp`, and balanced means `phi_vp_2x2`. VP=1 uses
`GENEJAX_MU_MESH_ORDER=species_mu_phi`.

The best observed 256-GPU bundle lowers step time by 12.2% relative to the
initial 256-GPU case, with unchanged 8.774 GB/GPU measured peak. Against its
matching B-par-only 16-GPU reference, it achieves **39.45% efficiency**,
not 50%. There is no complete five-layout optimized sweep: do not splice
this endpoint into the initial table and label the result a matched sweep.

These trials do not support enabling halo reuse indiscriminately: with
phi-local placement its observed time regressed. Moving all VP neighbors
on-node also regressed the 64-GPU case, where phi halos carry more velocity
columns. Balanced placement was best at 256 GPUs, but was not tested at all
intermediate sizes. The B-par-only gains (0.7% at 16 GPUs and 1.5% at the
balanced 256-GPU endpoint) are small and based on one run per setting;
repeat measurements would be needed to establish their robustness.
Redundant field solves did not improve the tested VP-local endpoint.

Accordingly, optional performance switches remain opt-in, and the submission
script's defaults reproduce the complete initial sweep. To reproduce the
best endpoint with the existing worker, use the common environment from
`submit_vp_scaling.sh`, then override:

```sh
export GENEJAX_VP_MESH_ORDER=phi_vp_2x2
export GENEJAX_REUSE_VP_HALOS=1 GENEJAX_BPAR_ONLY=1
export GENEJAX_FIELD_OWNER_PLACEMENT=mu_zero
sbatch --nodes=64 --ntasks=64 --ntasks-per-node=1 \
  --cpus-per-task=288 --gres=gpu:4 --mem=0 \
  "$GENEJAX_REPO_DIR/tools/run_csr_scaling.sh" \
  /e/scratch/training2644/run_genex/bounded_rz0022_4gpu.ugpk7z 4 2 2 20 16
```

The user requested stopping after this round. No further tuning or RZ
implementation was started. Changes are retained on `feat/vp-sharding`;
this round did not commit, push or merge them.
