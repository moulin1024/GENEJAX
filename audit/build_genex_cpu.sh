#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: audit/build_genex_cpu.sh [options]

Build audit/genex-public on macOS without GPU support and without MKL.
The PARALLAX field-solver path is built through PAccX with SuperLU enabled,
so runtime parameter files should select the PARALLAX/PAccX C++ solver and
dirsolver_type = 'SLU' instead of the MKL direct solver.

The build uses the GENEX superbuild layout. Other than the local ConfiX
checkout, dependencies are populated by the GENEX/PARALLAX superbuild. Audit
hooks patch PARALLAX only after the PARALLAX project is configured.

Options:
  --build-dir DIR      CMake build directory.
                       Default: audit/build/genex-public-macos-superlu
  --install-dir DIR    CMake install prefix.
                       Default: audit/install/genex-public-macos-superlu
  --superlu-dir DIR    Optional SuperLU install prefix. If omitted, PAccX owns
                       SuperLU resolution through its superbuild configuration.
  --jobs N            Parallel build jobs. Default: sysctl hw.ncpu.
  --clean             Remove the build directory before configuring.
  --configure-only    Stop after CMake configure.
  -h, --help          Show this help.
EOF
}

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
audit_dir="$(cd "${script_dir}" && pwd)"
genex_src="${audit_dir}/genex-public"

build_dir="${audit_dir}/build/genex-public-macos-superlu"
install_dir="${audit_dir}/install/genex-public-macos-superlu"
superlu_dir=""
jobs="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
clean=0
configure_only=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-dir)
      build_dir="$2"
      shift 2
      ;;
    --install-dir)
      install_dir="$2"
      shift 2
      ;;
    --superlu-dir)
      superlu_dir="$2"
      shift 2
      ;;
    --jobs)
      jobs="$2"
      shift 2
      ;;
    --clean)
      clean=1
      shift
      ;;
    --configure-only)
      configure_only=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "Missing required command: $1" >&2
    exit 1
  fi
}

absolute_path() {
  mkdir -p "$(dirname "$1")"
  printf '%s/%s\n' "$(cd "$(dirname "$1")" && pwd)" "$(basename "$1")"
}

require_cmd cmake
require_cmd git
require_cmd make

if [[ ! -d "${genex_src}" ]]; then
  echo "GENEX source directory not found: ${genex_src}" >&2
  exit 1
fi

if [[ ! -f "${genex_src}/parallax/CMakeLists.txt" ]]; then
  echo "Missing PARALLAX checkout: ${genex_src}/parallax" >&2
  echo "Initialize the GenEx submodule before building:" >&2
  echo "  git -C ${genex_src} submodule update --init parallax" >&2
  exit 1
fi

if [[ ! -f "${genex_src}/reax/CMakeLists.txt" ]]; then
  echo "Missing REAX checkout: ${genex_src}/reax" >&2
  echo "Initialize the GenEx submodule before building:" >&2
  echo "  git -C ${genex_src} submodule update --init reax" >&2
  exit 1
fi

if ! command -v mpif90 >/dev/null 2>&1; then
  echo "mpif90 was not found. Install/load MPI with Fortran support first." >&2
  echo "For Homebrew this is typically: brew install open-mpi gcc" >&2
  exit 1
fi

if ! command -v mpicxx >/dev/null 2>&1; then
  echo "mpicxx was not found. Install/load MPI with C++ support first." >&2
  exit 1
fi

build_dir="$(absolute_path "${build_dir}")"
install_dir="$(absolute_path "${install_dir}")"

if [[ "${clean}" -eq 1 ]]; then
  rm -rf "${build_dir}"
fi

export PIP_NO_BUILD_ISOLATION="${PIP_NO_BUILD_ISOLATION:-1}"
export GIT_LFS_SKIP_SMUDGE="${GIT_LFS_SKIP_SMUDGE:-1}"

cmake_args=(
  -S "${genex_src}"
  -B "${build_dir}"
  -G "Unix Makefiles"
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_INSTALL_PREFIX="${install_dir}"
  -DCMAKE_Fortran_COMPILER=mpif90
  -DCMAKE_C_COMPILER=mpicc
  -DCMAKE_CXX_COMPILER=mpicxx
  -DCMAKE_PROJECT_TOP_LEVEL_INCLUDES="${audit_dir}/cmake/use_audit_repositories.cmake"
  -UREAX_SET_FLAGS_FUNCTION
  -UPARALLAX_SET_FLAGS_FUNCTION
  -DConfiX_DIR="${audit_dir}/confix/cmake"
  -DENABLE_GPU=OFF
  -DENABLE_PARALLAX_GPU=ON
  -DENABLE_LATEST_PARALLAX=OFF
  -DPARALLAX_OFFLOAD_BACKEND=multicore
  -DENABLE_MKL=OFF
  -DENABLE_UTESTS=OFF
  -DPREBUILDER_REQUIRED=OFF
  -DPROFILER_TOOL=native
  -DPARALLAX_ENABLE_PACCX=ON
  -DPARALLAX_ENABLE_MKL=OFF
  -DPARALLAX_ENABLE_UTESTS=OFF
  -DENABLE_SHARED_PIM_LIB=OFF
  -DREAX_ENABLE_MKL=OFF
  -DPACCX_ENABLE_CODE=ON
  -DPACCX_ENABLE_OPENMP=OFF
  -DPACCX_ENABLE_CUDA=OFF
  -DPACCX_ENABLE_HIP=OFF
  -DPACCX_ENABLE_MKL_DIRECT=OFF
  -DPACCX_ENABLE_CUSPARSE_DIRECT=OFF
  -DPACCX_ENABLE_SLU_DIRECT=ON
  -DPACCX_ENABLE_SLU_MT_DIRECT=OFF
  -DPACCX_ENABLE_AMGX=OFF
  -DPACCX_ENABLE_ROCALUTION=OFF
  -DPACCX_ENABLE_HYPRE=OFF
  -DPACCX_ENABLE_TESTING=OFF
  -DPACCX_ENABLE_DOC=OFF
  -DPACCX_ENABLE_DEBUG_MESSAGES=OFF
)

if [[ -n "${superlu_dir}" ]]; then
  if [[ ! -d "${superlu_dir}" ]]; then
    echo "SuperLU directory does not exist: ${superlu_dir}" >&2
    exit 1
  fi
  if [[ ! -f "${superlu_dir}/lib/cmake/superlu/superluConfig.cmake" ]] &&
     [[ ! -f "${superlu_dir}/lib64/cmake/superlu/superluConfig.cmake" ]]; then
    echo "SuperLU CMake config not found under ${superlu_dir}/lib{,64}/cmake/superlu" >&2
    exit 1
  fi
  cmake_args+=(-DSLU_HOME="${superlu_dir}")
  echo "Using SuperLU from: ${superlu_dir}"
else
  echo "No SuperLU prefix provided; PAccX will resolve SuperLU through its superbuild configuration."
fi

signature_file="${build_dir}/.genejax_configure_signature"
signature="$(
  printf '%s\n' "${cmake_args[@]}"
  printf 'GIT_LFS_SKIP_SMUDGE=%s\n' "${GIT_LFS_SKIP_SMUDGE}"
)"

if [[ -f "${build_dir}/CMakeCache.txt" ]]; then
  cached_source="$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "${build_dir}/CMakeCache.txt")"
  canonical_source="$(cd "${genex_src}" && pwd -P)"

  if [[ -n "${cached_source}" && "${cached_source}" != "${canonical_source}" ]]; then
    echo "Removing stale GENEX build directory."
    echo "  cached source: ${cached_source}"
    echo "  current source: ${canonical_source}"
    rm -rf "${build_dir}"
  elif [[ ! -f "${signature_file}" ]] || [[ "$(cat "${signature_file}")" != "${signature}" ]]; then
    echo "Removing stale GENEX build directory due to changed configure inputs."
    rm -rf "${build_dir}"
  fi
fi

mkdir -p "${build_dir}" "${install_dir}"

echo "Configuring GENEX in ${build_dir}"
cmake "${cmake_args[@]}"
printf '%s' "${signature}" > "${signature_file}"

# ConfiX currently calls `sed -i` in a GNU-compatible form. On macOS/BSD sed
# that can leave PATH-only build-info modules with empty git fields such as
# `character(len=)`, which gfortran rejects. Normalize those generated files
# before compilation; this does not change the source tree.
find "${build_dir}" -name '*_info_m.f90' -type f -exec \
  perl -0pi -e 's/character\(len=\), parameter ::/character(len=1), parameter ::/g' {} +

if [[ "${configure_only}" -eq 1 ]]; then
  echo "Configure complete."
  exit 0
fi

echo "Building GENEX with ${jobs} jobs"
cmake --build "${build_dir}" --parallel "${jobs}"

echo "Installing GENEX into ${install_dir}"
cmake --install "${build_dir}"

cat <<EOF

Build complete.
Executable: ${build_dir}/bin/genex
Install prefix: ${install_dir}

Runtime note:
  Select the PARALLAX/PAccX C++ field solver in the parameter file and set
  dirsolver_type = 'SLU' so SuperLU is used instead of the unavailable MKL
  direct solver.
EOF
