# CSR strong-scaling investigation: 60% through 32 GPUs

Target: at least 60% efficiency relative to a matching one-GPU run,
through phi x vp x mu x species = 16 x 1 x 1 x 2. Keep TCV-X21
rz=0.004, phi=32, vp=80, mu=20, two species, GMG4 and cached FERK4.
Neither FP64 distribution/interpolation nor solver tolerances change.
Every individual RZ field system still runs on one GPU.

## Evidence (2026-09-11)

The committed CSR sweep's single-GPU reference is 3.707541258 s/step
(1759905). Its 16/32-GPU results are 0.406929135/0.261440751 s,
or 56.94%/44.32%. The corresponding 60% limits are 0.386202214 and
0.193101107 s. Use the median of the slowest rank at each measured step,
not the median of rank medians. Warm up five steps and measure ten.

32-GPU profile 1760151, rank-zero device zero, captured step six:

- NCCL send/receive interval union: 142.314 ms; overlap with non-NCCL
  compute: 2.685 ms. This is a measured device timeline, not a sum across
  ranks. Profile/timer instrumentation perturbs wall time, so use separate
  unprofiled jobs for efficiency.
- Large off-node transfers take about 28 ms, versus about 5.5 ms on NVLink.
  The radius-two FP64 halo is 689,100,800 bytes per species rank here.
- A node in job 1760156 reports four GH200 GPUs, NV6 GPU links, one local
  NIC per GPU, and four active InfiniBand ports at **200 Gb/s** (`ibstat`).
  689 MB / 25 GB/s is 27.56 ms: the transfer is near the per-port line rate.
- Concatenation kernels total approximately 22.30 ms on device zero.
- Synchronized detailed timers show roughly 17 ms for Maxwell solve and
  broadcast, 6 ms for Ohm solve and broadcast, and 59 ms for Ohm kinetic
  source construction. The whole Ohm timing is not a solver-only floor.
- With radius two, neither four nor two owned phi planes has a strictly
  interior plane. Overlap must use local RHS terms, not interior planes.

## Opt-in implementations

`GENEJAX_MU_MESH_ORDER=species_mu_phi` now applies even with mu=1.
The logical mesh remains `(phi,species)`; only physical device assignment
changes. Four neighboring phi ranks occupy each four-GPU node, with small
species moments crossing nodes. Library defaults are unchanged.

`GENEJAX_PHI_HALO_SCHEDULE=striped` uses this placement to share off-node
halos across two NICs. In a group of four phi ranks, ranks 0/3 own remote
edges and ranks 1/2 relay one plane each. It splits the two-plane boundary
buffer along its contiguous plane dimension, routes both pieces through
separate NICs, and reassembles them using local permutations. The remote
payload is half a halo per GPU. Three additional half-halo local
permutations replace concentrating network traffic on two GPUs. No
precision reduction, interpolation change, full-distribution gather or
cross-stage halo reuse is involved. It falls back to paired/ring behavior
for small phi counts, one owned plane, or field-sized arrays. Other
physical placements remain numerically valid but need not benefit.

`GENEJAX_TUPLE_STENCIL=1` passes five distribution planes as separate
arrays into the static operator instead of constructing a five-plane
stack and slicing it back apart. Field stencils remain stacked (small).
CSR map operands retain the original plane and velocity layout. Donated
RK stages still snapshot the two backward planes before overwriting.
Both local and mu-sharded paths are covered. Refresh the single-GPU
reference when assessing this option: it can improve the denominator too.

`GENEJAX_GMG_SMOOTHER_UNROLL=10` changes fixed-loop lowering only; Jacobi
sweep count, arithmetic, precision and tolerances remain unchanged.

## Validation and measurements

- 19 placement/stencil CPU tests passed.
- 44 halo-ordering CPU tests passed, covering ring, paired and striped,
  field/distribution arrays, one/two/five owned planes and periodic wraps.
- Nine CSR RHS/moment/donation tests passed with tuple stencils, including
  local, phi, species and mu ownership and split local/toroidal RHS.
- Multi-host placement gate 1760148 and striped+unrolled gate 1760229
  passed four cached-FERK4 steps against the unsharded reference, including
  fields and retained endpoint derivative. Full-size finite checks are
  additional checks, not a substitute for numerical equivalence.

| GPUs | Change from committed sweep | Job | Seconds/step | Efficiency vs original CSR 1 GPU | Peak GB |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16 | placement only | 1760169 | 0.406597 | 56.99% | 10.441 |
| 32 | placement only | 1760150 | 0.253539 | 45.70% | 8.013 |
| 32 | ring instead of paired | 1760155 | 0.320862 | 36.11% | 8.013 |
| 32 | smoother unroll 10 only | 1760156 | 0.253449 | 45.71% | 8.013 |
| 16 | placement + striped + unroll 10 | 1760227 | 0.383618 | 60.40% | 10.441 |

Jobs 1760149 and 1760226 were cancelled by Slurm UID 0 during allocation
configuration, before application output; retries used different nodes.

`tools/run_csr_scaling.sh` retains its old defaults, but accepts explicit
environment overrides for placement, halo scheduling/selection, overlap,
smoother unrolling and NCCL settings. `GENEJAX_NUMERICAL_CHECK=1` runs the
multi-host reference gate (the small case must have enough phi planes).
`GENEJAX_TRACE_WRAPPER` and `GENEJAX_SOLVER_DETAIL` enable diagnostic runs.

From the log directory, summarize all ranks of completed jobs:

```sh
python /path/to/genejax/tools/summarize_csr_scaling.py \
  --single-gpu-seconds 3.7075412580161355 1760227 1760268
```

The summary rejects incomplete ranks/steps and nonfinite output, and
reports the maximum allocator live-byte peak over all GPUs. A 90% reserved
HBM pool is not the live-byte peak. Final acceptance requires the refreshed
same-configuration single-GPU denominator and unprofiled scaling runs.
