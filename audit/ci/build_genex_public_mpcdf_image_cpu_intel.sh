#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
audit_dir="$(cd "${script_dir}/.." && pwd)"
repo_root="$(cd "${audit_dir}/.." && pwd)"

toolchain="${GENEJAX_CI_TOOLCHAIN:-mpcdf_image-cpu-intel}"
build_type="${GENEJAX_CI_BUILD_TYPE:-Release}"
build_dir="${GENEJAX_CI_BUILD_DIR:-audit/build/genex-public-mpcdf_image-cpu-intel}"
jobs="${GENEJAX_CI_JOBS:-${CONFIX_PARALLEL_BUILD_PROCESSES:-4}}"
portable_cpu_chip="${GENEJAX_CI_PORTABLE_CPU_CHIP:-Genoa}"

if [[ "${build_dir}" != /* ]]; then
  build_dir="${repo_root}/${build_dir}"
fi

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

if [[ "${GENEJAX_CI_SKIP_MODULE_LOAD:-0}" != "1" ]]; then
  ensure_module_command || {
    echo "The environment module command is not available." >&2
    exit 1
  }
  # shellcheck source=/dev/null
  source "${audit_dir}/confix/load_modules.sh" "${toolchain}"
fi

require_cmd cmake
require_cmd git

for required_dir in \
  "${audit_dir}/genex-public" \
  "${audit_dir}/confix" \
  "${audit_dir}/parallax" \
  "${audit_dir}/reax" \
  "${audit_dir}/paccx" \
  "${audit_dir}/pim"; do
  if [[ ! -d "${required_dir}" ]]; then
    echo "Missing audit checkout: ${required_dir}" >&2
    echo "Ensure GitLab initialized the top-level audit submodules." >&2
    exit 1
  fi
done

cc="$(first_available "${GENEJAX_C_COMPILER:-}" mpiicx mpiicc mpicc icx || true)"
cxx="$(first_available "${GENEJAX_CXX_COMPILER:-}" mpiicpx mpiicpc mpicxx icpx || true)"
fc="$(first_available "${GENEJAX_F90_COMPILER:-}" mpiifx mpiifort mpif90 ifx || true)"

if [[ -z "${cc}" || -z "${cxx}" || -z "${fc}" ]]; then
  echo "Could not find Intel/MPI C, C++, and Fortran compilers after loading ${toolchain}." >&2
  exit 1
fi

cmake_args=(
  -S "${audit_dir}/genex-public"
  -B "${build_dir}"
  -G "${GENEJAX_CI_CMAKE_GENERATOR:-Unix Makefiles}"
  -DCMAKE_BUILD_TYPE="${build_type}"
  -DCMAKE_C_COMPILER="${cc}"
  -DCMAKE_CXX_COMPILER="${cxx}"
  -DCMAKE_Fortran_COMPILER="${fc}"
  -DCMAKE_PROJECT_TOP_LEVEL_INCLUDES="${audit_dir}/cmake/use_audit_repositories.cmake"
  -DConfiX_DIR="${audit_dir}/confix/cmake"
  -DCHIP="${portable_cpu_chip}"
  -DENABLE_GPU=OFF
  -DENABLE_PARALLAX_GPU=ON
  -DPARALLAX_OFFLOAD_BACKEND=multicore
  -DENABLE_MKL=ON
  -DENABLE_UTESTS=OFF
  -DENABLE_SHARED_GENEX_LIB=ON
  -DPREBUILDER_REQUIRED=OFF
  -DPROFILER_TOOL=native
  -DPARALLAX_ENABLE_PACCX=ON
  -DPARALLAX_ENABLE_MKL=ON
  -DPARALLAX_ENABLE_UTESTS=OFF
  -DENABLE_SHARED_PIM_LIB=ON
  -DREAX_ENABLE_MKL=ON
  -DPACCX_ENABLE_CODE=ON
  -DPACCX_ENABLE_OPENMP=ON
  -DPACCX_ENABLE_CUDA=OFF
  -DPACCX_ENABLE_HIP=OFF
  -DPACCX_ENABLE_MKL_DIRECT=ON
  -DPACCX_ENABLE_CUSPARSE_DIRECT=OFF
  -DPACCX_ENABLE_SLU_DIRECT=OFF
  -DPACCX_ENABLE_SLU_MT_DIRECT=OFF
  -DPACCX_ENABLE_AMGX=OFF
  -DPACCX_ENABLE_ROCALUTION=OFF
  -DPACCX_ENABLE_HYPRE=OFF
  -DPACCX_ENABLE_TESTING=OFF
  -DPACCX_ENABLE_DOC=OFF
  -DPACCX_ENABLE_DEBUG_MESSAGES=OFF
  -DMKL_THREADING=tbb_thread
)

if [[ -n "${INTEL_HOME:-}" && -d "${INTEL_HOME}/tbb/latest/lib/cmake/tbb" ]]; then
  cmake_args+=(-DTBB_DIR="${INTEL_HOME}/tbb/latest/lib/cmake/tbb")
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
