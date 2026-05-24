# Runtime Preprocessing

This package owns host-side generation of files consumed by the runtime.

It is intentionally independent of execution backends:

- no JAX runtime kernels
- no time stepping
- no state-dependent computation

The current apps are:

- `python -m refactor.preprocessing.mesh`: generate a GENEX/PARALLAX-aligned `mesh.nc` from a numerical equilibrium file
  and runtime parameter file
- `python -m refactor.preprocessing.initial_restart`: generate either a full audit-scale initial restart file or sharded
  initial distribution files for production-style layouts

Both apps require an explicit `--backend numpy|cupy`.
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

Recommended initial restart generation:

```bash
python -m refactor.preprocessing.initial_restart \
  --backend numpy \
  --params refactor/audit_ref/default/params_in.txt \
  --equilibrium refactor/audit_ref/default/TCV-X21.nc \
  --mesh refactor/audit_ref/generated/mesh.nc \
  --output-restart refactor/audit_ref/generated/restart_initial.h5
```

Recommended sharded initial restart smoke test:

```bash
python -m refactor.preprocessing.initial_restart \
  --layout sharded \
  --backend numpy \
  --params refactor/audit_ref/default/params_in.txt \
  --equilibrium refactor/audit_ref/default/TCV-X21.nc \
  --mesh refactor/audit_ref/generated/mesh.nc \
  --output-dir refactor/audit_ref/generated/restart_initial_sharded
```

The sharded layout uses `params_parallelization` to map global
`f(phi, sp, mesh, vp, mu)` slices onto rank-local HDF5 files.  It does not
require MPI-enabled HDF5; under an MPI launcher each process writes its own
`rank_XXXXXX.h5` file.  For local smoke tests without a launcher, add
`--serial-all-ranks` to write every rank shard from one process.

For local JAX collective reduction smoke tests, expose enough CPU devices and
select the JAX sharded reduction path:

```bash
XLA_FLAGS=--xla_force_host_platform_device_count=8 \
python -m refactor.preprocessing.initial_restart \
  --layout sharded \
  --sharded-reduction jax \
  --backend numpy \
  --params refactor/audit_ref/default/params_in.txt \
  --equilibrium refactor/audit_ref/default/TCV-X21.nc \
  --mesh refactor/audit_ref/generated/mesh.nc \
  --output-dir refactor/audit_ref/generated/restart_initial_sharded \
  --serial-all-ranks
```

The JAX reduction path computes the quasineutrality electron-rescale moment
with `jax.lax.psum` across the logical rank shards.  It currently targets
single-process local device-mesh tests and multi-process JAX distributed jobs.
For a two-process local distributed smoke test:

```bash
XLA_FLAGS=--xla_force_host_platform_device_count=4 \
JAX_ENABLE_X64=true \
python -m refactor.preprocessing.initial_restart \
  --layout sharded \
  --sharded-reduction jax \
  --backend numpy \
  --params refactor/audit_ref/default/params_in.txt \
  --equilibrium refactor/audit_ref/default/TCV-X21.nc \
  --mesh refactor/audit_ref/generated/mesh.nc \
  --output-dir refactor/audit_ref/generated/restart_initial_sharded \
  --jax-distributed
```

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
