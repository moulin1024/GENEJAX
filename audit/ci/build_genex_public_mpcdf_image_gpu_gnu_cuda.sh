#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
audit_dir="$(cd "${script_dir}/.." && pwd)"
repo_root="$(cd "${audit_dir}/.." && pwd)"

toolchain="${GENEJAX_CI_TOOLCHAIN:-mpcdf_image-gpu-gnu_cuda}"
build_type="${GENEJAX_CI_BUILD_TYPE:-Release}"
build_dir="${GENEJAX_CI_BUILD_DIR:-audit/build/genex-public-mpcdf_image-gpu-gnu_cuda}"
jobs="${GENEJAX_CI_JOBS:-${CONFIX_PARALLEL_BUILD_PROCESSES:-4}}"
portable_cpu_chip="${GENEJAX_CI_PORTABLE_CPU_CHIP:-Genoa}"
portable_gpu_chip="${GENEJAX_CI_PORTABLE_GPU_CHIP:-80}"
offload_backend="${GENEJAX_CI_OFFLOAD_BACKEND:-multicore,openmpx}"
parallax_offload_backend="${GENEJAX_CI_PARALLAX_OFFLOAD_BACKEND:-multicore,cuda}"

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

git_revision() {
  git -C "$1" rev-parse HEAD 2>/dev/null || printf 'missing-git'
}

file_digest() {
  sha256sum "$1" | awk '{print $1}'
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
require_cmd sha256sum

cc="$(first_available "${GENEX_C_COMPILER:-}" "${GENEJAX_C_COMPILER:-}" mpicc gcc || true)"
cxx="$(first_available "${GENEX_CXX_COMPILER:-}" "${GENEJAX_CXX_COMPILER:-}" mpicxx g++ || true)"
fc="$(first_available "${GENEX_F90_COMPILER:-}" "${GENEJAX_F90_COMPILER:-}" mpifort mpif90 gfortran || true)"

if [[ -z "${cc}" || -z "${cxx}" || -z "${fc}" ]]; then
  echo "Could not find GNU/MPI C, C++, and Fortran compilers after loading ${toolchain}." >&2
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
  -UREAX_SET_FLAGS_FUNCTION
  -UPARALLAX_SET_FLAGS_FUNCTION
  -DCHIP="${portable_cpu_chip}"
  -DGPU_CHIP="${portable_gpu_chip}"
  -DCUDA_TARGET_ARCH="${portable_gpu_chip}"
  -DENABLE_GPU=ON
  -DENABLE_OPENMPX=ON
  -DENABLE_PARALLAX_GPU=ON
  -DENABLE_MKL=ON
  -DENABLE_UTESTS=OFF
  -DENABLE_SHARED_GENEX_LIB=ON
  -DPREBUILDER_REQUIRED=OFF
  -DPROFILER_TOOL=native
  -DOFFLOAD_BACKEND="${offload_backend}"
  -DPARALLAX_OFFLOAD_BACKEND="${parallax_offload_backend}"
  -DPARALLAX_ENABLE_PACCX=ON
  -DPARALLAX_ENABLE_MKL=ON
  -DPARALLAX_ENABLE_UTESTS=OFF
  -DPARALLAX_ENABLE_SHARED_LIB=ON
  -DENABLE_SHARED_PIM_LIB=ON
  -DREAX_ENABLE_MKL=ON
  -DREAX_ENABLE_UTESTS=OFF
  -DREAX_ENABLE_SHARED_LIB=ON
  -DPACCX_ENABLE_CODE=ON
  -DPACCX_ENABLE_CUDA=ON
  -DPACCX_ENABLE_CUSPARSE_DIRECT=ON
  -DPACCX_ENABLE_MKL_DIRECT=OFF
  -DPACCX_ENABLE_SLU_DIRECT=OFF
  -DPACCX_ENABLE_SLU_MT_DIRECT=OFF
  -DPACCX_ENABLE_AMGX=OFF
  -DPACCX_ENABLE_ROCALUTION=OFF
  -DPACCX_ENABLE_HYPRE=OFF
  -DPACCX_ENABLE_EXTERNAL_ONLY=OFF
  -DPACCX_ENABLE_TESTING=OFF
  -DPACCX_ENABLE_DOC=OFF
)

build_signature_file="${build_dir}/.genejax_reference_build_signature"
genex_bin="${build_dir}/bin/genex"
build_signature="$(
  {
    printf 'toolchain=%s\n' "${toolchain}"
    printf 'build_type=%s\n' "${build_type}"
    printf 'portable_cpu_chip=%s\n' "${portable_cpu_chip}"
    printf 'portable_gpu_chip=%s\n' "${portable_gpu_chip}"
    printf 'cc=%s\n' "${cc}"
    printf 'cxx=%s\n' "${cxx}"
    printf 'fc=%s\n' "${fc}"
    printf 'genex-public=%s\n' "$(git_revision "${audit_dir}/genex-public")"
    printf 'audit/confix=%s\n' "$(git_revision "${audit_dir}/confix")"
    printf 'genex-public/parallax=%s\n' "$(git_revision "${audit_dir}/genex-public/parallax")"
    printf 'genex-public/reax=%s\n' "$(git_revision "${audit_dir}/genex-public/reax")"
    printf 'build-script=%s\n' "$(file_digest "${BASH_SOURCE[0]}")"
    printf 'audit-cmake-hook=%s\n' "$(file_digest "${audit_dir}/cmake/use_audit_repositories.cmake")"
    printf 'genex-direct-solver-patch=%s\n' "$(file_digest "${repo_root}/cmake/genex_parallax_direct_solver.patch")"
    printf 'genex-static-rhs-gpu-patch=%s\n' "$(file_digest "${repo_root}/cmake/genex_static_rhs_gpu_consistency.patch")"
    printf 'genex-runtime-audit-patch=%s\n' "$(file_digest "${repo_root}/cmake/genex_runtime_audit.patch")"
    printf 'parallax-rk4-patch=%s\n' "$(file_digest "${repo_root}/cmake/parallax_rk4_trace.patch")"
    printf 'cmake-args:\n'
    printf '%s\n' "${cmake_args[@]}"
  } | sha256sum | awk '{print $1}'
)"

if [[ "${GENEJAX_CI_REBUILD_REFERENCE:-0}" != "1" ]] &&
   [[ -x "${genex_bin}" ]] &&
   [[ -f "${build_signature_file}" ]] &&
   [[ "$(cat "${build_signature_file}")" == "${build_signature}" ]]; then
  echo "Reusing cached GENEX public GPU build"
  echo "  build dir: ${build_dir}"
  echo "  signature: ${build_signature}"
  exit 0
fi

echo "Configuring GENEX public GPU build"
echo "  toolchain: ${toolchain}"
echo "  build dir: ${build_dir}"
echo "  C compiler: ${cc}"
echo "  CXX compiler: ${cxx}"
echo "  Fortran compiler: ${fc}"
echo "  CPU chip: ${portable_cpu_chip}"
echo "  GPU chip: ${portable_gpu_chip}"
echo "  OFFLOAD_BACKEND: ${offload_backend}"
echo "  PARALLAX_OFFLOAD_BACKEND: ${parallax_offload_backend}"

cmake "${cmake_args[@]}"
cmake --build "${build_dir}" --parallel "${jobs}"

if [[ ! -x "${genex_bin}" ]] && [[ -x "${build_dir}/src/genex" ]]; then
  mkdir -p "${build_dir}/bin"
  ln -sfn "../src/genex" "${genex_bin}"
fi

if [[ ! -x "${genex_bin}" ]]; then
  echo "GENEX executable not found after build: ${genex_bin}" >&2
  exit 1
fi

mkdir -p "${build_dir}"
printf '%s' "${build_signature}" > "${build_signature_file}"
