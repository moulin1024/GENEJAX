#!/usr/bin/env bash
# Shared by GitLab and GitHub; execute only on CI workers or compute allocations.
set -euo pipefail

if [[ "${CI:-}" != "true" && -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Run this launcher on a CI worker or in a Slurm allocation, not a login node." >&2
  exit 2
fi

backend="${1:?Usage: bash tools/ci/run_tests.sh cpu|cuda|rocm}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
python_bin="${GENEJAX_TEST_PYTHON:-python3}"
export JAX_ENABLE_X64=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# Keep pip builds as well as test scratch data in the checkout.
export TMPDIR="$repo_root/.validation/ci/tmp"
mkdir -p "$TMPDIR"
case "$backend" in
  cpu)
    export JAX_PLATFORMS=cpu
    export JAX_NUM_CPU_DEVICES=2
    export XLA_FLAGS="${XLA_FLAGS:-} --xla_force_host_platform_device_count=2"
    "$python_bin" -m pip install '.[cpu,dev]'
    ;;
  cuda)
    export JAX_PLATFORMS=cuda
    "$python_bin" -m pip install 'jax[cuda12]' '.[dev]'
    ;;
  rocm)
    export JAX_PLATFORMS=rocm
    # Keep the compatible JAX/jaxlib/ROCm plugins supplied by the AMD image.
    "$python_bin" -m pip install '.[dev]'
    ;;
  *) echo "Unknown backend: $backend (expected cpu, cuda, or rocm)" >&2; exit 2 ;;
esac

report_dir="$repo_root/.validation/ci/$backend"
mkdir -p "$report_dir/tmp"
export TMPDIR="$report_dir/tmp"
"$python_bin" - "$backend" "$report_dir/backend.json" <<'PYTHON'
import json
from pathlib import Path
import sys

import jax
import jaxlib

backend, output = sys.argv[1:]
# Explicit lookup must fail if the requested plugin/device cannot initialize.
devices = jax.devices(backend)
expected_platform = "cpu" if backend == "cpu" else "gpu"
if not devices or any(device.platform != expected_platform for device in devices):
    raise RuntimeError(f"Expected {backend} devices, got {devices}")
if backend == "cpu" and len(devices) != 2:
    raise RuntimeError(f"CPU CI requires two virtual devices, got {devices}")
report = {
    "requested_backend": backend,
    "default_backend": jax.default_backend(),
    "jax": jax.__version__,
    "jaxlib": jaxlib.__version__,
    "devices": [str(device) for device in devices],
}
Path(output).write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
PYTHON

# One suite invocation: GPU-only tests skip on CPU; real multiprocess tests
# remain opt-in. CPU runs the local phi-emulation and virtual-device tests.
"$python_bin" -m pytest -o addopts="" -q -m "not jax_distributed" \
  --junitxml="$report_dir/pytest.xml" --basetemp="$report_dir/pytest-tmp"
