#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE_DIR="${SOURCE_DIR:-${ROOT_DIR}/genex}"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build-genex-macos-paccx-slu-gcc}"
PACCX_SOURCE_DIR="${PACCX_SOURCE_DIR:-${SOURCE_DIR}/parallax/paccx}"
JOBS="${JOBS:-4}"

OPENBLAS_LIB="${OPENBLAS_LIB:-/opt/homebrew/opt/openblas/lib/libopenblas.dylib}"

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "error: required command not found: $1" >&2
    exit 1
  fi
}

require_file() {
  if [[ ! -e "$1" ]]; then
    echo "error: required file not found: $1" >&2
    exit 1
  fi
}

patch_confix_sed_i_for_macos() {
  local file="$1"
  [[ -f "${file}" ]] || return 0

  perl -0pi -e \
    's/sed -i '\''\$\{_range\}'\'' \$\{_generated_filename\}/sed -i.bak '\''\$\{_range\}'\'' \$\{_generated_filename\} \&\& rm -f \$\{_generated_filename\}.bak/g' \
    "${file}"
}

require_cmd cmake
require_cmd git
require_cmd mpifort
require_cmd mpicc
require_cmd mpicxx
require_cmd perl
require_cmd gcc-15
require_cmd g++-15

if command -v ninja >/dev/null 2>&1; then
  CMAKE_GENERATOR="${CMAKE_GENERATOR:-Ninja}"
else
  echo "error: ninja not found; install it with: brew install ninja" >&2
  exit 1
fi

require_file "${OPENBLAS_LIB}"
require_file "${SOURCE_DIR}/CMakeLists.txt"
require_file "${PACCX_SOURCE_DIR}/CMakeLists.txt"

PACCX_SOURCE_DIR="$(cd "${PACCX_SOURCE_DIR}" && pwd -P)"
if [[ "${PACCX_SOURCE_DIR}" == *"/_deps/paccx-src"* ]]; then
  echo "error: refusing to use CMake-fetched PAccX source: ${PACCX_SOURCE_DIR}" >&2
  echo "       use the checked-out source under genex/parallax/paccx" >&2
  exit 1
fi

export OMPI_CC="${OMPI_CC:-gcc-15}"
export OMPI_CXX="${OMPI_CXX:-g++-15}"

echo "==> MPI C compiler backend: $(mpicc --showme:command)"
echo "==> MPI CXX compiler backend: $(mpicxx --showme:command)"

echo "==> Initializing GENEX submodules"
git -C "${SOURCE_DIR}" submodule update --init --recursive

echo "==> Applying macOS-compatible ConfiX sed -i patch"
patch_confix_sed_i_for_macos "${SOURCE_DIR}/confix/cmake/ImportBuildInfoToSource.cmake"
patch_confix_sed_i_for_macos "${SOURCE_DIR}/parallax/confix/cmake/ImportBuildInfoToSource.cmake"
patch_confix_sed_i_for_macos "${SOURCE_DIR}/reax/confix/cmake/ImportBuildInfoToSource.cmake"
patch_confix_sed_i_for_macos "${SOURCE_DIR}/reax/parallax/confix/cmake/ImportBuildInfoToSource.cmake"

echo "==> Configuring GENEX CPU build with PAccX + SuperLU direct solver"
echo "==> Using checked-out PAccX source: ${PACCX_SOURCE_DIR}"
cmake -U REAX_SET_FLAGS_FUNCTION \
  -U FETCHCONTENT_FULLY_DISCONNECTED \
  -U FETCHCONTENT_SOURCE_DIR_PACCX \
  -U FETCHCONTENT_UPDATES_DISCONNECTED_PACCX \
  -S "${SOURCE_DIR}" \
  -B "${BUILD_DIR}" \
  -G "${CMAKE_GENERATOR}" \
  -DCMAKE_Fortran_COMPILER=mpifort \
  -DCMAKE_C_COMPILER=mpicc \
  -DCMAKE_CXX_COMPILER=mpicxx \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_UTESTS=OFF \
  -DENABLE_GPU=OFF \
  -DENABLE_PARALLAX_GPU=ON \
  -DENABLE_MKL=OFF \
  -DREAX_ENABLE_MKL=OFF \
  -DPARALLAX_ENABLE_MKL=OFF \
  -DPARALLAX_ENABLE_PACCX=ON \
  -DFETCHCONTENT_FULLY_DISCONNECTED:BOOL=ON \
  -DFETCHCONTENT_SOURCE_DIR_PACCX:PATH="${PACCX_SOURCE_DIR}" \
  -DFETCHCONTENT_UPDATES_DISCONNECTED_PACCX:BOOL=ON \
  -DPACCX_ENABLE_CODE=ON \
  -DPACCX_ENABLE_OPENMP=ON \
  -DPACCX_ENABLE_CUDA=OFF \
  -DPACCX_ENABLE_HIP=OFF \
  -DPACCX_ENABLE_MKL_DIRECT=OFF \
  -DPACCX_ENABLE_CUSPARSE_DIRECT=OFF \
  -DPACCX_ENABLE_SLU_DIRECT=ON \
  -DPACCX_ENABLE_SLU_MT_DIRECT=OFF \
  -DPACCX_ENABLE_TESTING=OFF \
  -DPACCX_ENABLE_DOC=OFF \
  -DPACCX_ENABLE_DEBUG_MESSAGES=OFF \
  -DBLA_VENDOR=OpenBLAS \
  -DBLAS_LIBRARIES="${OPENBLAS_LIB}" \
  -DLAPACK_LIBRARIES="${OPENBLAS_LIB}" \
  -DCMAKE_SHARED_LINKER_FLAGS="${OPENBLAS_LIB}"

if [[ -f "${BUILD_DIR}/CMakeCache.txt" ]]; then
  cache_paccx_source="$(
    awk -F= '/^(FETCHCONTENT_SOURCE_DIR_PACCX|PAccX_SOURCE_DIR):/ {print $2}' "${BUILD_DIR}/CMakeCache.txt" \
      | sort -u
  )"
  if [[ "${cache_paccx_source}" != "${PACCX_SOURCE_DIR}" ]]; then
    echo "error: CMake cache is not using the checked-out PAccX source" >&2
    echo "expected: ${PACCX_SOURCE_DIR}" >&2
    echo "actual:" >&2
    echo "${cache_paccx_source}" >&2
    exit 1
  fi
fi

echo "==> Building GENEX"
cmake --build "${BUILD_DIR}" --target genex -j "${JOBS}"

echo "==> Smoke check"
"${BUILD_DIR}/src/genex"

echo "==> Built: ${BUILD_DIR}/src/genex"
