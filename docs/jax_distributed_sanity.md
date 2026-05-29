# JAX Distributed Sanity Check on Slurm

This note records the working configuration and the failure modes observed when
testing `tools/jax_distributed_sanity.py` on Slurm-managed A100 nodes.

The purpose of the sanity check is narrow:

- initialize JAX distributed from Slurm environment variables;
- construct a global JAX device mesh;
- create a sharded global array;
- materialize each rank's local shard;
- run one tiny cross-rank reduction through NCCL.

It does not read mesh files, does not write restart files, and does not test the
full runtime.

## Working Launch Pattern

The robust pattern on the tested cluster is:

- do not use Slurm `--gpu-bind=single:1`;
- let each rank see all GPUs on its local node through `CUDA_VISIBLE_DEVICES`;
- select one GPU per rank through `GENEJAX_JAX_LOCAL_DEVICE_IDS=${SLURM_LOCALID}`;
- load NCCL explicitly;
- let `tools/jax_distributed_sanity.py` infer the coordinator host and port.

The script infers the coordinator port as:

1. `--coordinator-port`, if passed;
2. `GENEJAX_JAX_COORDINATOR_PORT`, if set;
3. `20000 + SLURM_JOB_ID % 20000`, inside Slurm;
4. `28991` as a final fallback.

## One Node, Four GPUs

```bash
#!/bin/bash -l
#SBATCH -J jax_sanity
#SBATCH -o jax_sanity.%j.out
#SBATCH -e jax_sanity.%j.err
#SBATCH --exclusive
#SBATCH --constraint=gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:a100:4
#SBATCH --mem=256G
#SBATCH --cpus-per-task=18
#SBATCH --time=00:15:00

set -euo pipefail

cd ~/genejax
source ~/venvs/numba_cuda_waterboa/bin/activate_cuda_env.sh
module load nccl/2.28.3

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_ENABLE_X64=true
export NCCL_DEBUG=WARN
export TF_CPP_MIN_LOG_LEVEL=2

srun bash -lc '
  export GENEJAX_JAX_LOCAL_DEVICE_IDS=${SLURM_LOCALID}
  echo "[launch] rank=${SLURM_PROCID} local=${SLURM_LOCALID} host=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} local_device_ids=${GENEJAX_JAX_LOCAL_DEVICE_IDS}"

  python tools/jax_distributed_sanity.py \
    --mesh-shape 2,1,2,1 \
    --global-shape 8,2,16,20,10 \
    --no-print-shards
'
```

Expected high-level output:

```text
[sanity] process_count=4
[sanity] global_device_count=4
[sanity] mesh_shape=(2, 1, 2, 1)
[sanity] addressable_shards=1
[sanity] local_addressable_sum=...
[sanity] global_sum=1.280000e+05
[sanity] shutdown barrier complete
```

## Two Nodes, Eight GPUs

```bash
#!/bin/bash -l
#SBATCH -J jax_sanity_8gpu
#SBATCH -o jax_sanity_8gpu.%j.out
#SBATCH -e jax_sanity_8gpu.%j.err
#SBATCH --exclusive
#SBATCH --constraint=gpu
#SBATCH --partition=gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:a100:4
#SBATCH --mem=256G
#SBATCH --cpus-per-task=18
#SBATCH --time=00:15:00

set -euo pipefail

cd ~/genejax
source ~/venvs/numba_cuda_waterboa/bin/activate_cuda_env.sh
module load nccl/2.28.3

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_ENABLE_X64=true
export NCCL_DEBUG=WARN
export TF_CPP_MIN_LOG_LEVEL=2

srun bash -lc '
  export GENEJAX_JAX_LOCAL_DEVICE_IDS=${SLURM_LOCALID}
  echo "[launch] rank=${SLURM_PROCID} local=${SLURM_LOCALID} host=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} local_device_ids=${GENEJAX_JAX_LOCAL_DEVICE_IDS}"

  python tools/jax_distributed_sanity.py \
    --mesh-shape 2,1,2,2 \
    --global-shape 8,2,16,20,10 \
    --no-print-shards
'
```

Expected high-level output:

```text
[sanity] process_count=8
[sanity] global_device_count=8
[sanity] mesh_shape=(2, 1, 2, 2)
[sanity] global_sum=1.280000e+05
[sanity] shutdown barrier complete
```

The global sum remains the same because the dummy global array shape is fixed;
only the device partitioning changes.

## Incremental Debugging

Use these flags to isolate where a failure occurs:

```bash
--skip-local-sum --skip-reduction
```

This tests distributed initialization, device discovery, global mesh creation,
and sharded array construction only.

```bash
--skip-reduction
```

This additionally materializes each rank's local shard, but does not run a
cross-rank NCCL collective.

No skip flags runs the full sanity check, including the NCCL-backed global
reduction.

## Success Criteria

Treat the sanity check as successful when all of the following are true:

- each rank prints the expected `process_index`;
- `process_count` equals the Slurm task count;
- `global_device_count` equals the requested GPU count;
- `mesh_shape` product equals `global_device_count`;
- each rank prints one `addressable_shards=1`;
- each rank prints the same `global_sum`;
- each rank prints `shutdown barrier complete`;
- Slurm reports exit code `0:0`.

## Common Failure Modes

### Mesh product mismatch

```text
ValueError: mesh_shape product 4 != global device count 16
```

JAX sees more devices than the logical mesh contains. Either adjust
`--mesh-shape` so its product matches the global device count, or fix the launch
so each rank selects the intended GPU set.

### Missing NCCL

```text
Unable to load NCCL library. Multi-GPU collectives will not work.
```

JAX distributed initialization may still work, but NCCL collectives will fail.
Load NCCL, for example:

```bash
module load nccl/2.28.3
```

### Invalid device ordinal

```text
CUDA_ERROR_INVALID_DEVICE: invalid device ordinal
```

This usually means `GENEJAX_JAX_LOCAL_DEVICE_IDS` references a GPU ordinal that
is not visible inside that rank. It often happens when Slurm GPU binding makes
each rank see only one local GPU, but the script still passes physical ordinals
such as `1`, `2`, or `3`.

### Duplicate GPU detected

```text
Duplicate GPU detected : rank 1 and rank 0 both on CUDA device ...
```

Multiple ranks are using the same physical GPU from NCCL's perspective. On the
tested cluster this happened when all ranks used:

```bash
GENEJAX_JAX_LOCAL_DEVICE_IDS=0
```

while all ranks could see `CUDA_VISIBLE_DEVICES=0,1,2,3`.

The working fix was:

```bash
export GENEJAX_JAX_LOCAL_DEVICE_IDS=${SLURM_LOCALID}
```

with no Slurm `--gpu-bind=single:1`.

### WatchTasksAsync connection refused during shutdown

```text
WatchTasksAsync failed ... Failed to connect to remote host: Connection refused
```

If this appears after all ranks have printed `global_sum` and
`shutdown barrier complete`, and Slurm reports exit code `0:0`, it is shutdown
noise from JAX/PJRT background watch threads. It does not indicate that the
collective failed.

The sanity script performs a best-effort barrier before
`jax.distributed.shutdown()`:

```python
jax.experimental.multihost_utils.sync_global_devices("jax_distributed_sanity_done")
```

The warning may still appear during teardown.

## Practical Guidance

For this cluster, use this rule:

```bash
# No --gpu-bind=single:1
export GENEJAX_JAX_LOCAL_DEVICE_IDS=${SLURM_LOCALID}
```

This gives each rank a distinct GPU while keeping JAX/PJRT and NCCL's physical
device view consistent.

Keep `NCCL_DEBUG=INFO` only while debugging NCCL topology or device assignment.
For normal sanity runs, prefer:

```bash
export NCCL_DEBUG=WARN
export TF_CPP_MIN_LOG_LEVEL=2
```

