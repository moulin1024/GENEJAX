#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
audit_dir="$(cd "${script_dir}/.." && pwd)"
repo_root="$(cd "${audit_dir}/.." && pwd)"

toolchain="${GENEJAX_CI_TOOLCHAIN:-mpcdf_image-cpu-intel}"
audit_output_dir="${GENEJAX_CI_AUDIT_OUTPUT_DIR:-audit/output/genex-public-audit-config}"
venv_dir="${GENEJAX_CI_PYTHON_VENV:-audit/build/audit-python-venv}"
pip_packages="${GENEJAX_CI_PIP_PACKAGES:-jax}"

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
  source "${audit_dir}/genex-public/confix/load_modules.sh" "${toolchain}"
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

GENEJAX_AUDIT_OUTPUT_DIR="${audit_output_dir}" \
JAX_PLATFORMS=cpu \
python -m pytest \
  tests/test_audit_suite.py::test_mesh_audit \
  tests/test_audit_suite.py::test_initial_checkpoint_audit \
  tests/test_audit_suite.py::test_rk4_checkpoint_audit \
  -q
