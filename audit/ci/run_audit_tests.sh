#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
audit_dir="$(cd "${script_dir}/.." && pwd)"
repo_root="$(cd "${audit_dir}/.." && pwd)"

toolchain="${GENEJAX_CI_TOOLCHAIN:-mpcdf_image-cpu-intel}"
audit_output_dir="${GENEJAX_CI_AUDIT_OUTPUT_DIR:-audit/output/genex-public-audit-config}"
venv_dir="${GENEJAX_CI_PYTHON_VENV:-audit/build/audit-python-venv}"
pip_packages="${GENEJAX_CI_PIP_PACKAGES:-jax}"
jax_platforms="${GENEJAX_CI_JAX_PLATFORMS:-cpu}"
jax_enable_x64="${GENEJAX_CI_JAX_ENABLE_X64:-1}"

if [[ "${venv_dir}" != /* ]]; then
  venv_dir="${repo_root}/${venv_dir}"
fi

ensure_module_command() {
  if type module >/dev/null 2>&1; then
    return 0
  fi

  local init_script
  for init_script in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /usr/share/Modules/init/bash; do
    if [[ -r "${init_script}" ]]; then
      # shellcheck source=/dev/null
      source "${init_script}"
      break
    fi
  done

  type module >/dev/null 2>&1
}

cd "${repo_root}"

if [[ "${GENEJAX_CI_SKIP_MODULE_LOAD:-0}" != "1" ]]; then
  ensure_module_command || {
    echo "The environment module command is not available." >&2
    exit 1
  }
  # shellcheck source=/dev/null
  source "${audit_dir}/confix/load_modules.sh" "${toolchain}"
fi

if ! command -v python >/dev/null 2>&1; then
  echo "python was not found after loading ${toolchain}" >&2
  exit 1
fi

if [[ ! -f "${venv_dir}/pyvenv.cfg" ]]; then
  python -m venv --system-site-packages "${venv_dir}"
fi

# shellcheck source=/dev/null
source "${venv_dir}/bin/activate"

read -r -a pip_package_args <<< "${pip_packages}"
python -m pip install -U "${pip_package_args[@]}"

if [[ ",${jax_platforms}," == *",cuda,"* ]]; then
  cuda_wheel_libs="$(
    python - <<'PY'
from pathlib import Path
import site

names = (
    "cublas",
    "cuda_cccl",
    "cuda_cupti",
    "cuda_nvcc",
    "cuda_nvrtc",
    "cuda_runtime",
    "cudnn",
    "cufft",
    "cusolver",
    "cusparse",
    "nccl",
    "nvjitlink",
    "nvshmem",
)
paths = []
for root in site.getsitepackages():
    nvidia = Path(root) / "nvidia"
    for name in names:
        lib_dir = nvidia / name / "lib"
        if lib_dir.is_dir():
            paths.append(str(lib_dir))
print(":".join(paths))
PY
  )"
  if [[ -n "${cuda_wheel_libs}" ]]; then
    export LD_LIBRARY_PATH="${cuda_wheel_libs}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    echo "Prepended CUDA wheel libraries to LD_LIBRARY_PATH"
  fi
fi

if [[ -n "${GENEJAX_CI_REQUIRE_JAX_PLATFORM:-}" ]]; then
  JAX_PLATFORMS="${jax_platforms}" \
  JAX_ENABLE_X64="${jax_enable_x64}" \
  python - <<'PY'
import os
import sys

import jax

required = {
    item.strip()
    for item in os.environ["GENEJAX_CI_REQUIRE_JAX_PLATFORM"].split(",")
    if item.strip()
}
backend = jax.default_backend()
devices = jax.devices()
observed = {backend, *(getattr(device, "platform", "") for device in devices)}
print(f"JAX backend: {backend}")
print("JAX devices: " + ", ".join(str(device) for device in devices))
print("JAX observed platforms: " + ", ".join(sorted(item for item in observed if item)))
if required.isdisjoint(observed):
    raise SystemExit(f"expected one of {sorted(required)!r}, got {sorted(observed)!r}")
PY
fi

if [[ "${GENEJAX_CI_SKIP_GENEX_AUDIT:-0}" == "1" ]]; then
  echo "Skipping GENEX correctness audit because GENEJAX_CI_SKIP_GENEX_AUDIT=1"
else
  GENEJAX_AUDIT_OUTPUT_DIR="${audit_output_dir}" \
  JAX_PLATFORMS="${jax_platforms}" \
  JAX_ENABLE_X64="${jax_enable_x64}" \
  python -m pytest \
    tests/test_audit_suite.py::test_mesh_audit \
    tests/test_audit_suite.py::test_initial_checkpoint_audit \
    tests/test_audit_suite.py::test_rk4_checkpoint_audit \
    -q
fi

if [[ "${GENEJAX_CI_RUN_PERFORMANCE_AUDIT:-0}" == "1" ]]; then
  GENEJAX_AUDIT_OUTPUT_DIR="${audit_output_dir}" \
  JAX_ENABLE_X64="${jax_enable_x64}" \
  GENEJAX_RUN_PERFORMANCE_AUDIT=1 \
  GENEJAX_PERFORMANCE_AUDIT_GPU_PLATFORM="${jax_platforms}" \
  python -m pytest tests/test_performance_audit.py::test_jax_gmg_cpu_gpu_performance_audit -q
fi
