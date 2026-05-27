# Runtime Preprocessing

This package owns host-side generation of files consumed by the runtime.

It is intentionally independent of execution backends:

- no JAX runtime kernels
- no time stepping
- no state-dependent computation

The current apps are:

- `python -m refactor.preprocessing.mesh`: generate a GENEX/PARALLAX-aligned `mesh.nc` from a numerical equilibrium file
  and runtime parameter file
- `python -m refactor.preprocessing.initial_restart`: generate one of three initial restart implementations:
  single-core NumPy baseline, single-GPU CuPy full restart, or JAX distributed sharded production restart

Mesh generation requires an explicit `--backend numpy|cupy`.
The CuPy path uses a PARALLAX-compatible CuPy B-spline evaluator for field-line
RK tracing, accelerates map/parcon CSR post-processing, and builds the full
runtime distribution `f` on the GPU before copying it back to the host for
restart serialization.  Map stencil construction still uses the host mesh
lookup path to preserve the existing discrete index/fallback rules.

The generated files are then treated as immutable inputs by the runtime.

Recommended mesh generation:

```bash
python -m refactor.preprocessing.mesh \
  --params refactor/audit_ref/default/params_in.txt \
  --equilibrium refactor/audit_ref/default/TCV-X21.nc \
  --output-mesh refactor/audit_ref/generated/mesh.nc \
  --backend numpy
```

Recommended CPU baseline initial restart generation:

```bash
python -m refactor.preprocessing.initial_restart \
  --implementation numpy \
  --params refactor/audit_ref/default/params_in.txt \
  --equilibrium refactor/audit_ref/default/TCV-X21.nc \
  --mesh refactor/audit_ref/generated/mesh.nc \
  --output-restart refactor/audit_ref/generated/restart_initial.h5
```

Recommended single-GPU CuPy initial restart generation:

```bash
python -m refactor.preprocessing.initial_restart \
  --implementation cupy \
  --params refactor/audit_ref/default/params_in.txt \
  --equilibrium refactor/audit_ref/default/TCV-X21.nc \
  --mesh refactor/audit_ref/generated/mesh.nc \
  --output-restart refactor/audit_ref/generated/restart_initial.h5
```

Recommended JAX distributed sharded initial restart generation:

```bash
srun bash -lc '
  export GENEJAX_JAX_LOCAL_DEVICE_IDS=${SLURM_LOCALID}

  python -m refactor.preprocessing.initial_restart \
    --implementation jax-distributed \
    --params refactor/audit_ref/default/params_in.txt \
    --equilibrium refactor/audit_ref/default/TCV-X21.nc \
    --mesh refactor/audit_ref/generated/mesh.nc \
    --output-dir refactor/audit_ref/generated/restart_initial_sharded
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

Strict topology alignment can be checked against a GENEX/PARALLAX reference
mesh with:

```bash
python tools/audit_mesh_topology_alignment.py \
  --reference refactor/audit_ref/default/mesh.nc \
  --candidate refactor/audit_ref/generated/mesh.nc
```
