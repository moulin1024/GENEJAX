# Backend test CI

GitLab and GitHub each run three independent jobs: CPU, NVIDIA CUDA, and AMD
ROCm. All call `bash tools/ci/run_tests.sh cpu|cuda|rocm`, which installs GeneJAX,
requires the requested JAX backend, and invokes the default test suite once.
Failures are required job failures; accelerator jobs cannot fall back to CPU.
ROCm direct field solves use the [native JAX fallback](../field_solver/native_direct.md).
There are no GENEX builds, external fixture dependencies, separate audit gates,
module-size reports, or deployment steps.

CPU exposes two virtual JAX CPU devices. The suite checks actual array sharding
on these devices and separately emulates two local phi ranks in the workflow.
The workflow parity test uses five phi planes (uneven slices), deterministic
perturbations, and three RK4 steps. It compares distribution, phi, apar, bpar,
and epar after every step against the single-process run, at relative tolerance
1e-10 and absolute tolerance 1e-12. This is local emulation, not an MPI or
multihost communication test. The four-axis `jax_distributed` tests remain
opt-in; GPU-only MMS tests run in both accelerator jobs and skip on CPU.
The existing parity test was strengthened without adding test cases.

## Runner setup

GitLab uses `mpcdf-shared` for CPU and `gpu-nvidia` + `gpu-nvidia-cc80` for CUDA.
The NVIDIA runner must expose its GPUs and host driver to Docker containers;
CUDA userspace libraries are installed by `jax[cuda12]`.

AMD defaults to runner tag `gpu-amd` and image `rocm/jax:latest`. Set project
CI variables `GENEJAX_AMD_RUNNER_TAG` and `GENEJAX_AMD_IMAGE` to the actual runner
and a compatible image, preferably pinned to a tested tag or digest. The image
must include Python >=3.11 and matching JAX, jaxlib, and ROCm plugins. The
launcher preserves that JAX installation. Configure the GitLab Docker runner
to pass `/dev/kfd` and `/dev/dri` into the job with device permissions, or use
the AMD container runtime. These host settings cannot be provisioned by YAML.
An AMD runner has not been verified from this repository.

GitHub uses a hosted Ubuntu CPU runner and self-hosted Linux x64 GPU runners
labeled `gpu-nvidia` and `gpu-amd`. Both must support Docker; the NVIDIA host
needs NVIDIA Container Toolkit. AMD device passthrough is specified in the
workflow. The repository variable `GENEJAX_AMD_IMAGE` can override its AMD image.
The GitHub GPU runners also require provisioning; GitLab runner registrations
do not make them available to GitHub.

AMD setup follows the [ROCm JAX container documentation](https://hub.docker.com/r/rocm/jax).
The jobs fail or remain pending when the corresponding hardware is unavailable;
there are no optional hardware jobs or `allow_failure` bypasses.

## Results and local validation

Each job publishes `.validation/ci/<backend>/pytest.xml` and `backend.json`
(JAX versions and detected devices). Temporary test data stays under
`.validation/ci/<backend>/`; no test code is copied to `/tmp`.

The launcher refuses to run outside CI or a Slurm allocation. On the cluster,
use an allocated compute node with a disposable Python environment, since the
launcher installs dependencies. Never run the suite on a login node. For an
existing environment without installation, use `tools/sbatch_tests.sh` as
described in [the test README](../../tests/README.md).
