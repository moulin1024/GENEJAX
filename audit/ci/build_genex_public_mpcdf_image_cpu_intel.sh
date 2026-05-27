#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
audit_dir="$(cd "${script_dir}/.." && pwd)"
repo_root="$(cd "${audit_dir}/.." && pwd)"

toolchain="${GENEJAX_CI_TOOLCHAIN:-mpcdf_image-cpu-intel}"
build_type="${GENEJAX_CI_BUILD_TYPE:-Release}"
build_dir="${GENEJAX_CI_BUILD_DIR:-audit/build/genex-public-mpcdf_image-cpu-intel}"
config_dir="${GENEJAX_CI_AUDIT_CONFIG_DIR:-audit/config}"
output_dir="${GENEJAX_CI_AUDIT_OUTPUT_DIR:-audit/output/genex-public-audit-config}"
jobs="${GENEJAX_CI_JOBS:-${CONFIX_PARALLEL_BUILD_PROCESSES:-4}}"
portable_cpu_chip="${GENEJAX_CI_PORTABLE_CPU_CHIP:-Genoa}"

if [[ "${build_dir}" != /* ]]; then
  build_dir="${repo_root}/${build_dir}"
fi
if [[ "${config_dir}" != /* ]]; then
  config_dir="${repo_root}/${config_dir}"
fi
if [[ "${output_dir}" != /* ]]; then
  output_dir="${repo_root}/${output_dir}"
fi
genex_src="${GENEJAX_CI_GENEX_SRC:-${build_dir}/_genejax_audit_overlays/genex-public}"

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "Missing required command: $1" >&2
    exit 1
  fi
}

first_available() {
  local candidate
  for candidate in "$@"; do
    if [[ -n "${candidate}" ]] && command -v "${candidate}" >/dev/null 2>&1; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done
  return 1
}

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

for required_dir in \
  "${audit_dir}/confix" \
  "${audit_dir}/genex-public"; do
  if [[ ! -d "${required_dir}" ]]; then
    echo "Missing audit checkout: ${required_dir}" >&2
    echo "Ensure GitLab initialized the top-level audit submodules." >&2
    exit 1
  fi
done

require_cmd cmake
if [[ "${genex_src}" == "${build_dir}/_genejax_audit_overlays/genex-public" ]]; then
  cmake \
    -DGENEJAX_AUDIT_DIR="${audit_dir}" \
    -DGENEJAX_REPO_ROOT="${repo_root}" \
    -DGENEJAX_BUILD_DIR="${build_dir}" \
    -P "${audit_dir}/cmake/prepare_genex_overlay.cmake"
fi
if [[ ! -d "${genex_src}" ]]; then
  echo "GENEX source directory not found: ${genex_src}" >&2
  exit 1
fi

if [[ "${GENEJAX_CI_SKIP_MODULE_LOAD:-0}" != "1" ]]; then
  ensure_module_command || {
    echo "The environment module command is not available." >&2
    exit 1
  }
  # shellcheck source=/dev/null
  source "${audit_dir}/confix/load_modules.sh" "${toolchain}"
fi

require_cmd git
require_cmd sha256sum

cc="$(first_available "${GENEJAX_C_COMPILER:-}" mpiicx mpiicc mpicc icx || true)"
cxx="$(first_available "${GENEJAX_CXX_COMPILER:-}" mpiicpx mpiicpc mpicxx icpx || true)"
fc="$(first_available "${GENEJAX_F90_COMPILER:-}" mpiifx mpiifort mpif90 ifx || true)"

if [[ -z "${cc}" || -z "${cxx}" || -z "${fc}" ]]; then
  echo "Could not find Intel/MPI C, C++, and Fortran compilers after loading ${toolchain}." >&2
  exit 1
fi

cmake_args=(
  -S "${genex_src}"
  -B "${build_dir}"
  -G "${GENEJAX_CI_CMAKE_GENERATOR:-Unix Makefiles}"
  -DCMAKE_BUILD_TYPE="${build_type}"
  -DCMAKE_C_COMPILER="${cc}"
  -DCMAKE_CXX_COMPILER="${cxx}"
  -DCMAKE_Fortran_COMPILER="${fc}"
  -DCMAKE_PROJECT_TOP_LEVEL_INCLUDES="${audit_dir}/cmake/use_audit_repositories.cmake"
  -DConfiX_DIR="${audit_dir}/confix/cmake"
  -UREAX_SET_FLAGS_FUNCTION
  -UPARALLAX_SET_FLAGS_FUNCTION
  -DCHIP="${portable_cpu_chip}"
  -DENABLE_GPU=OFF
  -DENABLE_PARALLAX_GPU=OFF
  -DENABLE_MKL=ON
  -DENABLE_UTESTS=OFF
  -DENABLE_SHARED_GENEX_LIB=ON
  -DPREBUILDER_REQUIRED=OFF
  -DPROFILER_TOOL=native
  -DPARALLAX_ENABLE_PACCX=OFF
  -DPARALLAX_ENABLE_MKL=ON
  -DPARALLAX_ENABLE_UTESTS=OFF
  -DENABLE_SHARED_PIM_LIB=ON
  -DREAX_ENABLE_MKL=ON
  -DMKL_THREADING=tbb_thread
)

if [[ -n "${INTEL_HOME:-}" && -d "${INTEL_HOME}/tbb/latest/lib/cmake/tbb" ]]; then
  cmake_args+=(-DTBB_DIR="${INTEL_HOME}/tbb/latest/lib/cmake/tbb")
fi

git_revision() {
  git -C "$1" rev-parse HEAD 2>/dev/null || printf 'missing-git'
}

file_digest() {
  sha256sum "$1" | awk '{print $1}'
}

optional_file_digest() {
  if [[ -f "$1" ]]; then
    file_digest "$1"
  else
    printf 'missing'
  fi
}

reference_output_signature="$(
  {
    printf 'toolchain=%s\n' "${toolchain}"
    printf 'build_type=%s\n' "${build_type}"
    printf 'portable_cpu_chip=%s\n' "${portable_cpu_chip}"
    printf 'mpi_ranks=%s\n' "${GENEJAX_CI_AUDIT_MPI_RANKS:-1}"
    printf 'omp_threads=%s\n' "${GENEJAX_CI_AUDIT_OMP_THREADS:-1}"
    printf 'trace_integrator=%s\n' "${GENEJAX_CI_PARALLAX_TRACE_INTEGRATOR:-rk4}"
    printf 'trace_rk4_substeps=%s\n' "${GENEJAX_CI_PARALLAX_TRACE_RK4_SUBSTEPS:-1}"
    printf 'genex-public=%s\n' "$(git_revision "${audit_dir}/genex-public")"
    printf 'audit/confix=%s\n' "$(git_revision "${audit_dir}/confix")"
    printf 'genex-public/parallax=%s\n' "$(git_revision "${audit_dir}/genex-public/parallax")"
    printf 'genex-public/reax=%s\n' "$(git_revision "${audit_dir}/genex-public/reax")"
    printf 'paccx=%s\n' "disabled"
    printf 'build-script=%s\n' "$(file_digest "${BASH_SOURCE[0]}")"
    printf 'run-script=%s\n' "$(file_digest "${audit_dir}/ci/run_genex_public_audit_config.sh")"
    printf 'audit-cmake-hook=%s\n' "$(file_digest "${audit_dir}/cmake/use_audit_repositories.cmake")"
    printf 'genex-overlay-script=%s\n' "$(file_digest "${audit_dir}/cmake/prepare_genex_overlay.cmake")"
    printf 'genex-direct-solver-patch=%s\n' "$(file_digest "${repo_root}/cmake/genex_parallax_direct_solver.patch")"
    printf 'genex-mms-rk4-trace-patch=%s\n' "$(file_digest "${repo_root}/cmake/genex_mms_rk4_trace_env.patch")"
    printf 'genex-reax-flags-include-patch=%s\n' "$(file_digest "${repo_root}/cmake/genex_reax_flags_include.patch")"
    printf 'parallax-rk4-patch=%s\n' "$(file_digest "${repo_root}/cmake/parallax_rk4_trace.patch")"
    printf 'params_in=%s\n' "$(optional_file_digest "${config_dir}/params_in.txt")"
    printf 'params_ions=%s\n' "$(optional_file_digest "${config_dir}/params_ions.txt")"
    printf 'params_electrons=%s\n' "$(optional_file_digest "${config_dir}/params_electrons.txt")"
    printf 'equilibrium=%s\n' "$(optional_file_digest "${config_dir}/TCV-X21.nc")"
  } | sha256sum | awk '{print $1}'
)"

reference_output_signature_file="${build_dir}/.genejax_reference_output_signature_expected"
reference_output_reused_file="${build_dir}/.genejax_reference_output_reused"
mkdir -p "${build_dir}"
printf '%s' "${reference_output_signature}" > "${reference_output_signature_file}"

try_restore_reference_output() {
  if [[ "${GENEJAX_CI_REUSE_REFERENCE_ARTIFACT:-1}" != "1" ]]; then
    return 1
  fi
  if [[ -z "${CI_API_V4_URL:-}" || -z "${CI_PROJECT_ID:-}" || -z "${CI_JOB_TOKEN:-}" || -z "${CI_DEFAULT_BRANCH:-}" ]]; then
    return 1
  fi
  if ! command -v curl >/dev/null 2>&1 || ! command -v python >/dev/null 2>&1; then
    return 1
  fi

  local archive="${build_dir}/genejax-reference-artifact.zip"
  local artifact_ref
  local encoded_ref
  local artifacts_url
  local restored=0
  local ref_candidates=()

  if [[ -n "${CI_COMMIT_REF_NAME:-}" ]]; then
    ref_candidates+=("${CI_COMMIT_REF_NAME}")
  fi
  if [[ "${CI_DEFAULT_BRANCH}" != "${CI_COMMIT_REF_NAME:-}" ]]; then
    ref_candidates+=("${CI_DEFAULT_BRANCH}")
  fi

  for artifact_ref in "${ref_candidates[@]}"; do
    encoded_ref="$(python - "${artifact_ref}" <<'PY'
import sys
from urllib.parse import quote
print(quote(sys.argv[1], safe=""))
PY
)"
    artifacts_url="${CI_API_V4_URL}/projects/${CI_PROJECT_ID}/jobs/artifacts/${encoded_ref}/download?job=build-genex-public-cpu-intel"
    echo "Trying to restore GENEX reference output from ${artifact_ref} artifact"
    if curl --fail --location --silent --show-error --header "JOB-TOKEN: ${CI_JOB_TOKEN}" "${artifacts_url}" --output "${archive}"; then
      restored=1
      break
    fi
  done

  if [[ "${restored}" != "1" ]]; then
    echo "No reusable GENEX reference artifact found."
    return 1
  fi

  rm -rf "${output_dir}"
  python - "${archive}" "${repo_root}" "${output_dir#${repo_root}/}" <<'PY'
import pathlib
import sys
import zipfile

archive = pathlib.Path(sys.argv[1])
repo_root = pathlib.Path(sys.argv[2]).resolve()
output_rel = pathlib.PurePosixPath(sys.argv[3])

with zipfile.ZipFile(archive) as zf:
    for info in zf.infolist():
        path = pathlib.PurePosixPath(info.filename)
        if path == output_rel or output_rel in path.parents:
            target = (repo_root / pathlib.Path(*path.parts)).resolve()
            if not str(target).startswith(str(repo_root) + "/"):
                raise SystemExit(f"unsafe artifact path: {info.filename}")
            zf.extract(info, repo_root)
PY

  if [[ ! -f "${output_dir}/.genejax_reference_output_signature" ]]; then
    echo "Downloaded reference artifact has no signature."
    return 1
  fi
  if [[ "$(cat "${output_dir}/.genejax_reference_output_signature")" != "${reference_output_signature}" ]]; then
    echo "Downloaded reference artifact signature does not match this checkout."
    rm -rf "${output_dir}"
    return 1
  fi

  printf '%s' "${reference_output_signature}" > "${reference_output_reused_file}"
  echo "Reusing GENEX reference output artifact"
  echo "  output dir: ${output_dir}"
  echo "  signature: ${reference_output_signature}"
  return 0
}

if try_restore_reference_output; then
  exit 0
fi

build_signature_file="${build_dir}/.genejax_reference_build_signature"
genex_bin="${build_dir}/bin/genex"
build_signature="$(
  {
    printf 'toolchain=%s\n' "${toolchain}"
    printf 'build_type=%s\n' "${build_type}"
    printf 'portable_cpu_chip=%s\n' "${portable_cpu_chip}"
    printf 'cc=%s\n' "${cc}"
    printf 'cxx=%s\n' "${cxx}"
    printf 'fc=%s\n' "${fc}"
    printf 'genex-public=%s\n' "$(git_revision "${audit_dir}/genex-public")"
    printf 'audit/confix=%s\n' "$(git_revision "${audit_dir}/confix")"
    printf 'genex-public/parallax=%s\n' "$(git_revision "${audit_dir}/genex-public/parallax")"
    printf 'genex-public/reax=%s\n' "$(git_revision "${audit_dir}/genex-public/reax")"
    printf 'paccx=%s\n' "disabled"
    printf 'build-script=%s\n' "$(file_digest "${BASH_SOURCE[0]}")"
    printf 'audit-cmake-hook=%s\n' "$(file_digest "${audit_dir}/cmake/use_audit_repositories.cmake")"
    printf 'genex-overlay-script=%s\n' "$(file_digest "${audit_dir}/cmake/prepare_genex_overlay.cmake")"
    printf 'genex-direct-solver-patch=%s\n' "$(file_digest "${repo_root}/cmake/genex_parallax_direct_solver.patch")"
    printf 'genex-mms-rk4-trace-patch=%s\n' "$(file_digest "${repo_root}/cmake/genex_mms_rk4_trace_env.patch")"
    printf 'genex-reax-flags-include-patch=%s\n' "$(file_digest "${repo_root}/cmake/genex_reax_flags_include.patch")"
    printf 'parallax-rk4-patch=%s\n' "$(file_digest "${repo_root}/cmake/parallax_rk4_trace.patch")"
    printf 'cmake-args:\n'
    printf '%s\n' "${cmake_args[@]}"
  } | sha256sum | awk '{print $1}'
)"

drop_stale_cmake_cache() {
  if [[ ! -f "${build_dir}/CMakeCache.txt" ]]; then
    return 0
  fi

  local cached_source
  local canonical_source
  cached_source="$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "${build_dir}/CMakeCache.txt")"
  canonical_source="$(cd "${genex_src}" && pwd -P)"

  if [[ -n "${cached_source}" && "${cached_source}" != "${canonical_source}" ]]; then
    echo "Removing stale GENEX CMake cache due to changed source directory."
    echo "  cached source: ${cached_source}"
    echo "  current source: ${canonical_source}"
    cmake -E rm -rf \
      "${build_dir}/CMakeCache.txt" \
      "${build_dir}/CMakeFiles" \
      "${build_dir}/Makefile" \
      "${build_dir}/cmake_install.cmake" \
      "${build_dir}/install_manifest.txt" \
      "${build_signature_file}" \
      "${build_dir}/_deps"
  fi
}

drop_stale_cmake_cache

if [[ "${GENEJAX_CI_REBUILD_REFERENCE:-0}" != "1" ]] &&
   [[ -x "${genex_bin}" ]] &&
   [[ -f "${build_signature_file}" ]] &&
   [[ "$(cat "${build_signature_file}")" == "${build_signature}" ]]; then
  echo "Reusing cached GENEX public build"
  echo "  build dir: ${build_dir}"
  echo "  signature: ${build_signature}"
  exit 0
fi

echo "Configuring GENEX public build"
echo "  toolchain: ${toolchain}"
echo "  build dir: ${build_dir}"
echo "  C compiler: ${cc}"
echo "  CXX compiler: ${cxx}"
echo "  Fortran compiler: ${fc}"
echo "  portable CPU chip: ${portable_cpu_chip}"

cmake "${cmake_args[@]}"
cmake --build "${build_dir}" --parallel "${jobs}"
mkdir -p "${build_dir}"
printf '%s' "${build_signature}" > "${build_signature_file}"
