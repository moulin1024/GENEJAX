#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: audit/build_genex_public_macos_superlu.sh [options]

Build audit/genex-public on macOS without GPU support and without MKL.
The PARALLAX field-solver path is built through PAccX with SuperLU enabled,
so runtime parameter files should select the PARALLAX/PAccX C++ solver and
dirsolver_type = 'SLU' instead of the MKL direct solver.

The build uses the sibling repositories under audit/. It does not initialize
nested submodule clones inside audit/genex-public.

Options:
  --build-dir DIR      CMake build directory.
                       Default: audit/build/genex-public-macos-superlu
  --install-dir DIR    CMake install prefix.
                       Default: audit/install/genex-public-macos-superlu
  --superlu-dir DIR    SuperLU install prefix. If omitted, the script tries
                       Homebrew's superlu prefix, then lets PAccX fetch SuperLU.
  --jobs N            Parallel build jobs. Default: sysctl hw.ncpu.
  --clean             Remove the build directory before configuring.
  --configure-only    Stop after CMake configure.
  -h, --help          Show this help.
EOF
}

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
audit_dir="$(cd "${script_dir}" && pwd)"
repo_root="$(cd "${audit_dir}/.." && pwd)"
genex_src="${GENEX_SRC:-}"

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

if ! command -v mpif90 >/dev/null 2>&1; then
  echo "mpif90 was not found. Install/load MPI with Fortran support first." >&2
  echo "For Homebrew this is typically: brew install open-mpi gcc" >&2
  exit 1
fi

if ! command -v mpicxx >/dev/null 2>&1; then
  echo "mpicxx was not found. Install/load MPI with C++ support first." >&2
  exit 1
fi

if [[ -z "${superlu_dir}" ]] && command -v brew >/dev/null 2>&1; then
  if brew --prefix superlu >/dev/null 2>&1; then
    brew_superlu_dir="$(brew --prefix superlu)"
    if [[ -d "${brew_superlu_dir}" ]]; then
      superlu_dir="${brew_superlu_dir}"
    fi
  fi
fi

build_dir="$(absolute_path "${build_dir}")"
install_dir="$(absolute_path "${install_dir}")"

if [[ "${clean}" -eq 1 ]]; then
  rm -rf "${build_dir}"
fi

mkdir -p "${build_dir}" "${install_dir}"

if [[ -z "${genex_src}" ]]; then
  genex_src="${build_dir}/_genejax_audit_overlays/genex-public"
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
  -DConfiX_DIR="${audit_dir}/confix/cmake"
  -DENABLE_GPU=OFF
  -DENABLE_PARALLAX_GPU=ON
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
  cmake_args+=(-DSLU_HOME="${superlu_dir}")
  echo "Using SuperLU from: ${superlu_dir}"
else
  echo "No SuperLU prefix provided/found; PAccX will fetch and build SuperLU."
fi

echo "Configuring GENEX in ${build_dir}"
cmake "${cmake_args[@]}"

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
