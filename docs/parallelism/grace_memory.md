# GH200 capacity mode

## Design

Keep the minimum-memory kinetic/moment tiles, FP64 distribution and unchanged
RK4/FERK4 formulas, but explicitly allow CUDA managed allocations to use Grace
LPDDR as well as HBM. This is driver-managed memory placement, not explicit
buffer offload/prefetch and not CPU execution of the kinetic or field solver.
No new integrator, precision change or per-tile collective is introduced.

The installed JAX 0.4.34 CUDA plugin contains `TF_FORCE_UNIFIED_MEMORY` support.
`tools/check_managed_allocator.py` verifies actual JAX output pointers using
CUDA's `CU_POINTER_ATTRIBUTE_IS_MANAGED` on every local GPU, rather than
assuming that environment variables took effect.

The [OpenXLA allocator implementation](https://raw.githubusercontent.com/openxla/xla/main/xla/pjrt/gpu/gpu_helpers.cc)
describes managed BFC allocation and a fraction above one for oversubscription.
The [NVIDIA unified-memory guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html)
describes coherent systems and memory oversubscription. The local runtime
pointer check is the evidence that our installed, older build supports it.

## Launch policy

```bash
export GENEJAX_REPO_DIR=/e/home/jusers/lin13/jupiter/genejax
export GENEJAX_MEMORY_MODE=minimum
export GENEJAX_MEMORY_ALLOCATOR=unified
export GENEJAX_UNIFIED_MEMORY_FRACTION=2.0
sbatch --chdir=/e/scratch/training2644/run_genex \
  "$GENEJAX_REPO_DIR/tools/run_grace_capacity.sh" \
  /e/scratch/training2644/run_genex/minimum_rz00136_4gpu.2qDH4Q
```

The capacity wrapper requests one node, all four GPUs, 288 CPU cores and all
node memory. It verifies managed pointers, generates the mesh on Grace CPUs
if absent, then runs five warmup plus ten measured steps. Source inputs must
already exist in the case directory; an existing mesh is reused as supplied.

`tools/configure_memory_allocator.sh` sets BFC, disables preallocation and
sets `TF_FORCE_UNIFIED_MEMORY=true`. The logical allocator cap is twice HBM
per GPU by default; the experimental override is restricted to (1, 2]. This
is **not twice as much HBM**, nor a guarantee that the node can back all
allocations. Default and platform policies explicitly clear managed-memory
flags. Unified mode requires `GENEJAX_MEMORY_MODE=minimum`.

## Capacity arithmetic and measurement

The generated rz=0.00136 case has 212,387 RZ rows, with phi32/vp80/mu20/species2.
At phi x vp x mu x species = 2 x 1 x 1 x 2:

- One FP64 distribution: 173.987 GB globally, 43.497 GB per GPU.
- Three RK distributions alone: 130.491 GB per GPU, before any scratch,
  halo, field, geometry or communication allocations.
- An unchanged three-buffer implementation therefore needs storage beyond HBM.

Node jpbo-041-01 exposes Grace NUMA nodes 0--3 (about 513.190 GB total), and
HBM NUMA nodes 4/12/20/28 (408.022 GB total). Each Grace CPU has 72 cores.
The Linux/Slurm memory total includes the HBM NUMA nodes; do not add that
reported total to GPU HBM a second time.

The pointer check in job 1763557 passed on all four GPUs, with
204,010,946,560 bytes of logical allocator capacity per GPU.
Initial distribution allocation succeeded, but job 1763557 subsequently failed
in its first RK stage with a fragmented managed BFC allocation. No timestep
completed, so this is not a demonstrated working capacity mode for this mesh.
The later [FE-LSRK54 experiment](fe_lsrk54.md) reduces the number of registers
and uses explicit, tiled pinned-host residual storage instead of managed paging.

`tools/watch_grace_memory.sh` records NUMA topology, samples per-node physical
memory each second and samples nvidia-smi each 100 ms. Whole-node physical
occupancy includes OS, compilation, file cache and allocator-reserved pages.
The baseline is recorded before model initialization. JAX peak bytes-in-use
are logical managed allocations; the summarizer labels them
`managed_allocator_live`. Neither measurement is a pure HBM live-byte peak.

## Numerical and scaling limits

The historical GH200 probe above used the retired GMG4 configuration with a
15-iteration cap (current `main` uses HYPRE BoomerAMG/PCG on single-layer
meshes). A successful short finite run is a capacity
result, not proof of field convergence or long-time stability. The timestep
remains 0.0004 for this probe; stability at the finer mesh must be assessed
separately for a production trajectory.

Managed memory preserves the existing decomposition, so additional GPUs can
reduce each GPU's working set and eventually avoid oversubscription. Page
migration and remote-memory access may make the one-node run substantially
slower. No scaling efficiency is established by a one-node fit test; use
matched numerical configurations and report absolute time as well as speedup.
