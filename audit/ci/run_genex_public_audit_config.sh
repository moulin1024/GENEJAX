#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
audit_dir="$(cd "${script_dir}/.." && pwd)"
repo_root="$(cd "${audit_dir}/.." && pwd)"

toolchain="${GENEJAX_CI_TOOLCHAIN:-mpcdf_image-cpu-intel}"
build_dir="${GENEJAX_CI_BUILD_DIR:-audit/build/genex-public-mpcdf_image-cpu-intel}"
config_dir="${GENEJAX_CI_AUDIT_CONFIG_DIR:-audit/config}"
output_dir="${GENEJAX_CI_AUDIT_OUTPUT_DIR:-audit/output/genex-public-audit-config}"
mpi_ranks="${GENEJAX_CI_AUDIT_MPI_RANKS:-1}"
omp_threads="${GENEJAX_CI_AUDIT_OMP_THREADS:-1}"
use_parallax_gpu_offload="${GENEJAX_CI_USE_PARALLAX_GPU_OFFLOAD:-0}"

if [[ "${build_dir}" != /* ]]; then
  build_dir="${repo_root}/${build_dir}"
fi
if [[ "${config_dir}" != /* ]]; then
  config_dir="${repo_root}/${config_dir}"
fi
if [[ "${output_dir}" != /* ]]; then
  output_dir="${repo_root}/${output_dir}"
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

require_file() {
  if [[ ! -f "$1" ]]; then
    echo "Missing required file: $1" >&2
    exit 1
  fi
}

signature_file="${build_dir}/.genejax_reference_output_signature_expected"
reused_file="${build_dir}/.genejax_reference_output_reused"
if [[ -f "${reused_file}" ]] &&
   [[ -f "${signature_file}" ]] &&
   [[ -f "${output_dir}/.genejax_reference_output_signature" ]] &&
   [[ "$(cat "${reused_file}")" == "$(cat "${signature_file}")" ]] &&
   [[ "$(cat "${output_dir}/.genejax_reference_output_signature")" == "$(cat "${signature_file}")" ]] &&
   [[ -f "${output_dir}/mesh.nc" ]] &&
   find "${output_dir}" -path '*/part_*/*' -name 'checkpoint_*.nc' -type f | grep -q .; then
  echo "Reusing restored GENEX reference output"
  echo "  output dir: ${output_dir}"
  echo "  signature: $(cat "${signature_file}")"
  find "${output_dir}" -maxdepth 3 -type f | sort
  exit 0
fi

cd "${repo_root}"

if [[ "${GENEJAX_CI_SKIP_MODULE_LOAD:-0}" != "1" ]]; then
  ensure_module_command || {
    echo "The environment module command is not available." >&2
    exit 1
  }
  # shellcheck source=/dev/null
  source "${audit_dir}/confix/load_modules.sh" "${toolchain}"
fi

genex_bin="${build_dir}/bin/genex"
if [[ ! -x "${genex_bin}" ]]; then
  echo "GENEX executable not found: ${genex_bin}" >&2
  exit 1
fi

require_file "${config_dir}/params_in.txt"
require_file "${config_dir}/params_ions.txt"
require_file "${config_dir}/params_electrons.txt"
require_file "${config_dir}/TCV-X21.nc"

rm -rf "${output_dir}"
mkdir -p "${output_dir}"
cp "${config_dir}/params_in.txt" "${output_dir}/params_in.txt"
cp "${config_dir}/params_ions.txt" "${output_dir}/params_ions.txt"
cp "${config_dir}/params_electrons.txt" "${output_dir}/params_electrons.txt"
cp "${config_dir}/TCV-X21.nc" "${output_dir}/TCV-X21.nc"

# Keep the repository config explicit for the CI copy: the correctness gate is
# the final 10-step checkpoint, not per-step diagnostics.
perl -0pi -e 's/n_timesteps\s*=\s*\d+/n_timesteps             = 10/' \
  "${output_dir}/params_in.txt"
perl -0pi -e 's/steps_diagnostics\s*=\s*\d+/steps_diagnostics       = 10/' \
  "${output_dir}/params_in.txt"
perl -0pi -e 's/steps_checkpoint\s*=\s*\d+/steps_checkpoint        = 10/' \
  "${output_dir}/params_in.txt"
perl -0pi -e 's/initial_perturbation\s*=\s*"[^"]*"/initial_perturbation = "deterministic_noise"/' \
  "${output_dir}/params_in.txt"
if [[ "${use_parallax_gpu_offload}" == "1" ]]; then
  parallax_gpu_offload_value=".true."
else
  parallax_gpu_offload_value=".false."
fi
perl -0pi -e "s/use_parallax_gpu_offload\s*=\s*\.\w+\./use_parallax_gpu_offload       = ${parallax_gpu_offload_value}/" \
  "${output_dir}/params_in.txt"
perl -0pi -e 's/use_parallax_gpu_data_explicit\s*=\s*\.\w+\./use_parallax_gpu_data_explicit = .false./' \
  "${output_dir}/params_in.txt"

if command -v python >/dev/null 2>&1; then
  python - <<'PY' "${output_dir}/params_in.txt" "${use_parallax_gpu_offload}"
import pathlib
import re
import sys

path = pathlib.Path(sys.argv[1])
use_parallax_gpu_offload = sys.argv[2] == "1"
text = path.read_text()
if not re.search(r'time_stepping_scheme\s*=\s*"rk4"', text):
    raise SystemExit(f"{path} does not configure GENEX time_stepping_scheme = \"rk4\"")
if not re.search(r'n_timesteps\s*=\s*10\b', text):
    raise SystemExit(f"{path} does not configure the 10-step checkpoint audit")
if not re.search(r'steps_diagnostics\s*=\s*10\b', text):
    raise SystemExit(f"{path} does not restrict diagnostics to the final 10-step audit state")
if not re.search(r'steps_checkpoint\s*=\s*10\b', text):
    raise SystemExit(f"{path} does not checkpoint at the final 10-step audit state")
if not re.search(r'initial_perturbation\s*=\s*"deterministic_noise"', text):
    raise SystemExit(f"{path} does not use deterministic initial noise for the audit")
expected_parallax = ".true." if use_parallax_gpu_offload else ".false."
if not re.search(rf'use_parallax_gpu_offload\s*=\s*{re.escape(expected_parallax)}', text):
    raise SystemExit(f"{path} does not configure use_parallax_gpu_offload={expected_parallax}")
print("Configured GENEX audit initial_perturbation=deterministic_noise")
print(f"Configured GENEX audit use_parallax_gpu_offload={use_parallax_gpu_offload}")
PY
fi

while IFS= read -r lib_dir; do
  if [[ -z "${LD_LIBRARY_PATH:-}" ]]; then
    export LD_LIBRARY_PATH="${lib_dir}"
  else
    export LD_LIBRARY_PATH="${lib_dir}:${LD_LIBRARY_PATH}"
  fi
done < <(find "${build_dir}" -type f -name '*.so*' -exec dirname {} \; | sort -u)

export OMP_NUM_THREADS="${omp_threads}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-false}"
export OMP_STACKSIZE="${OMP_STACKSIZE:-256M}"
export PARALLAX_TRACE_INTEGRATOR="${GENEJAX_CI_PARALLAX_TRACE_INTEGRATOR:-rk4}"
export PARALLAX_TRACE_RK4_SUBSTEPS="${GENEJAX_CI_PARALLAX_TRACE_RK4_SUBSTEPS:-1}"

echo "Running GENEX audit config"
echo "  executable: ${genex_bin}"
echo "  config dir: ${config_dir}"
echo "  output dir: ${output_dir}"
echo "  MPI ranks: ${mpi_ranks}"
echo "  OMP threads: ${OMP_NUM_THREADS}"
echo "  PARALLAX GPU/PAccX solver path: ${use_parallax_gpu_offload}"
echo "  PARALLAX_TRACE_INTEGRATOR: ${PARALLAX_TRACE_INTEGRATOR}"
echo "  PARALLAX_TRACE_RK4_SUBSTEPS: ${PARALLAX_TRACE_RK4_SUBSTEPS}"

(
  cd "${output_dir}"
  mpiexec -n "${mpi_ranks}" "${genex_bin}" -o ./ params_in.txt
)

require_file "${output_dir}/mesh.nc"
if ! find "${output_dir}" -path '*/part_*/*' -name 'checkpoint_*.nc' -type f | grep -q .; then
  echo "GENEX did not produce checkpoint_*.nc files under ${output_dir}/part_*" >&2
  exit 1
fi

find "${output_dir}" -maxdepth 3 -type f | sort
if [[ -f "${signature_file}" ]]; then
  cp "${signature_file}" "${output_dir}/.genejax_reference_output_signature"
fi
