# Runtime Preprocessing

This package owns host-side generation of files consumed by the runtime.

It is intentionally independent of execution backends:

- no JAX runtime kernels
- no time stepping
- no state-dependent computation

The current apps are:

- `python -m genejax.mesh`: generate a GENEX/PARALLAX-aligned `mesh.nc` from a runtime namelist
- `python -m genejax.init`: generate one of three initial state implementations:
  single-core NumPy baseline, single-GPU CuPy full restart, or JAX distributed sharded production restart
- `python -m genejax.run`: run the RK4 time loop and write GENEX-style `part_*` outputs

Mesh generation defaults to the NumPy path.
The CuPy path uses a PARALLAX-compatible CuPy B-spline evaluator for field-line
RK tracing, accelerates map/parcon CSR post-processing, and builds the full
runtime distribution `f` on the GPU before copying it back to the host for
restart serialization.  Map stencil construction still uses the host mesh
lookup path to preserve the existing discrete index/fallback rules.

The generated files are then treated as immutable inputs by the runtime.

Recommended mesh generation:

```bash
python -m genejax.mesh data/audit_ref/default/params_in.txt \
  --output-mesh data/audit_ref/generated/mesh.nc
```

Recommended CPU baseline initial restart generation:

```bash
python -m genejax.init data/audit_ref/default/params_in.txt \
  --implementation numpy \
  --mesh data/audit_ref/generated/mesh.nc \
  --output-restart data/audit_ref/generated/restart_initial.h5
```

Recommended single-GPU CuPy initial restart generation:

```bash
python -m genejax.init data/audit_ref/default/params_in.txt \
  --implementation cupy \
  --mesh data/audit_ref/generated/mesh.nc \
  --output-restart data/audit_ref/generated/restart_initial.h5
```

Recommended JAX distributed sharded initial restart generation:

```bash
srun bash -lc '
  export GENEJAX_JAX_LOCAL_DEVICE_IDS=${SLURM_LOCALID}

  python -m genejax.init data/audit_ref/default/params_in.txt \
    --implementation jax-distributed \
    --mesh data/audit_ref/generated/mesh.nc \
    --output-dir data/audit_ref/generated/restart_initial_sharded
'
```

The JAX distributed layout uses `params_parallelization` to map global
`f(phi, sp, mesh, vp, mu)` slices onto rank-local HDF5 files.  It does not
require MPI-enabled HDF5; under an MPI launcher each process writes its own
`rank_XXXXXX.h5` file.  The JAX reduction path computes the quasineutrality
electron-rescale moment with `jax.lax.psum` across the logical rank shards.

Set `GENEJAX_JAX_COORDINATOR_HOST`, `GENEJAX_JAX_COORDINATOR_BIND_ADDRESS`,
`GENEJAX_JAX_COORDINATOR_PORT`, `GENEJAX_JAX_LOCAL_DEVICE_IDS`, `SLURM_NTASKS`,
and `SLURM_PROCID` when not running under Slurm or when overriding defaults.
Under Slurm, the process count and process id are inferred from `SLURM_NTASKS`
and `SLURM_PROCID`; the coordinator host is inferred from `SLURM_JOB_NODELIST`.
Each process writes only its addressable rank shards.

Local CPU multi-process smoke test:

```bash
python tools/launch_jax_distributed_local.py -n 2 -- \
  python tools/jax_distributed_sanity.py \
    --mesh-shape 2,1,1,1 \
    --global-shape 8,2,16,20,10
```

The local launcher runs multiple Python processes on localhost, sets
`GENEJAX_JAX_NUM_PROCESSES`/`GENEJAX_JAX_PROCESS_ID`, and forces one synthetic
CPU device per process by default.  This is the CPU analogue of one GPU per
rank and is useful for validating `jax.distributed.initialize`, global meshes,
addressable shards, and collectives before moving to a real multi-GPU launch.

The same launcher can run the sharded initial restart path once the namelist
`params_parallelization` product matches the process count, for example
`n_procs_phi = 2, n_procs_sp = 1, n_procs_vp = 1, n_procs_mu = 1` for `-n 2`:

```bash
python tools/launch_jax_distributed_local.py -n 2 -- \
  python -m genejax.init /path/to/params_in_with_nprocs_phi_2.txt \
    --implementation jax-distributed \
    --mesh /path/to/mesh.nc \
    --output-dir /path/to/restart_initial_sharded_cpu_smoke
```

Strict topology alignment can be checked against a GENEX/PARALLAX reference
mesh with:

```bash
python tools/audit_mesh_topology_alignment.py \
  --reference data/audit_ref/default/mesh.nc \
  --candidate data/audit_ref/generated/mesh.nc
```
