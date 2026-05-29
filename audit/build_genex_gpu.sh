#!/usr/bin/env bash

set -euo pipefail

AUDIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${AUDIT_DIR}/.." && pwd)"

GENEX_SRC="${GENEX_SRC:-${AUDIT_DIR}/genex-public}"
CONFIX_SRC="${CONFIX_SRC:-${AUDIT_DIR}/confix}"

BUILD_ROOT="${BUILD_ROOT:-${AUDIT_DIR}/build}"
INSTALL_ROOT="${INSTALL_ROOT:-${AUDIT_DIR}/install}"
BUILD_DIR="${BUILD_DIR:-${BUILD_ROOT}/genex-gpu}"
INSTALL_DIR="${INSTALL_DIR:-${INSTALL_ROOT}/genex-gpu}"
BUILD_JOBS="${BUILD_JOBS:-16}"
FORCE_CONFIGURE="${FORCE_CONFIGURE:-0}"
CONFIGURE_ONLY="${CONFIGURE_ONLY:-0}"
ENABLE_LATEST_PARALLAX="${ENABLE_LATEST_PARALLAX:-OFF}"

BUILD_TYPE="${BUILD_TYPE:-Release}"
PRECISION="${PRECISION:-double}"
CHIP="${CHIP:-native}"
GPU_VENDOR="${GPU_VENDOR:-NVIDIA}"
GPU_NAME="${GPU_NAME:-A40}"
GPU_CHIP="${GPU_CHIP:-86}"
CUDA_TARGET_ARCH="${CUDA_TARGET_ARCH:-86}"
NVHPC_CUDA_VERSION="${NVHPC_CUDA_VERSION:-13.0}"
OFFLOAD_BACKEND="${OFFLOAD_BACKEND:-multicore;openmpx}"
PARALLAX_OFFLOAD_BACKEND="${PARALLAX_OFFLOAD_BACKEND:-multicore;amgx}"

if [[ -z "${OPENMPI_BIN:-}" ]]; then
    for candidate in \
        /usr/bin \
        /usr/lib/x86_64-linux-gnu/openmpi/bin \
        /usr/lib64/openmpi/bin \
        /usr/local/openmpi/bin; do
        if [[ -x "${candidate}/mpifort" ]]; then
            OPENMPI_BIN="${candidate}"
            break
        fi
    done
fi

if [[ -z "${OPENMPI_BIN:-}" ]]; then
    detected_mpifort="$(command -v mpifort || true)"
    if [[ -n "${detected_mpifort}" && "${detected_mpifort}" != *"/nvidia/hpc_sdk/"* ]]; then
        OPENMPI_BIN="$(dirname "${detected_mpifort}")"
    fi
fi

if [[ -z "${OPENMPI_BIN:-}" || ! -x "${OPENMPI_BIN}/mpifort" ]]; then
    echo "Missing non-NVHPC OpenMPI wrappers."
    echo "Set OPENMPI_BIN to the directory containing OpenMPI mpifort/mpicc/mpicxx."
    exit 1
fi

if [[ "${OPENMPI_BIN}" == *"/nvidia/hpc_sdk/"* ]]; then
    echo "Refusing to use NVHPC SDK MPI wrappers from ${OPENMPI_BIN}."
    echo "Set OPENMPI_BIN to a non-NVHPC OpenMPI installation."
    exit 1
fi

MPI_Fortran_COMPILER="${MPI_Fortran_COMPILER:-${OPENMPI_BIN}/mpifort}"
MPI_C_COMPILER="${MPI_C_COMPILER:-${OPENMPI_BIN}/mpicc}"
MPI_CXX_COMPILER="${MPI_CXX_COMPILER:-${OPENMPI_BIN}/mpicxx}"
MPIEXEC_EXECUTABLE="${MPIEXEC_EXECUTABLE:-${OPENMPI_BIN}/mpiexec}"
MPI_Fortran_MODULE_DIR="${MPI_Fortran_MODULE_DIR:-$(find /usr/lib/x86_64-linux-gnu/fortran -path '*openmpi/mpi.mod' -printf '%h\n' -quit 2>/dev/null || true)}"
MPI_Fortran_HEADER_DIR="${MPI_Fortran_HEADER_DIR:-$(find /usr/lib/x86_64-linux-gnu/openmpi/include -name mpif.h -printf '%h\n' -quit 2>/dev/null || true)}"
MPI_Fortran_INCLUDE_DIRS="${MPI_Fortran_INCLUDE_DIRS:-${MPI_Fortran_MODULE_DIR};${MPI_Fortran_HEADER_DIR}}"
MPI_CXX_HEADER_DIR="${MPI_CXX_HEADER_DIR:-$(find /usr/lib/x86_64-linux-gnu/openmpi/include -name mpi.h -printf '%h\n' -quit 2>/dev/null || true)}"
MPI_CXX_OPENMPI_INCLUDE_DIR="${MPI_CXX_OPENMPI_INCLUDE_DIR:-$(find /usr/lib/x86_64-linux-gnu/openmpi/include -path '*/openmpi/ompi' -printf '%h\n' -quit 2>/dev/null || true)}"
MPI_CXX_INCLUDE_DIRS="${MPI_CXX_INCLUDE_DIRS:-${MPI_CXX_HEADER_DIR};${MPI_CXX_OPENMPI_INCLUDE_DIR}}"

Fortran_COMPILER="${Fortran_COMPILER:-/usr/bin/gfortran}"
C_COMPILER="${C_COMPILER:-/opt/nvidia/hpc_sdk/Linux_x86_64/25.11/compilers/bin/nvc}"
CXX_COMPILER="${CXX_COMPILER:-/opt/nvidia/hpc_sdk/Linux_x86_64/25.11/compilers/bin/nvc++}"

AMGX_INCLUDE_DIR="${AMGX_INCLUDE_DIR:-/home/moulin/Workspace/AMGX/include}"
AMGX_LIBRARY="${AMGX_LIBRARY:-/home/moulin/Workspace/AMGX/lib/libamgxsh.so}"

export MKL_HOME="${MKL_HOME:-/opt/intel/oneapi/mkl/latest}"
MKL_DIR="${MKL_DIR:-${MKL_HOME}/lib/cmake/mkl}"

CONFIX_CMAKE_DIR="${CONFIX_CMAKE_DIR:-${CONFIX_SRC}/cmake}"
if [[ ! -f "${CONFIX_CMAKE_DIR}/AllConfiXMacros.cmake" ]]; then
    echo "Missing ConfiX at ${CONFIX_CMAKE_DIR}."
    echo "Clone or copy the ConfiX repo to ${CONFIX_SRC}, or set CONFIX_CMAKE_DIR."
    exit 1
fi

for source_dir in "${GENEX_SRC}"; do
    if [[ ! -d "${source_dir}" ]]; then
        echo "Missing source directory: ${source_dir}"
        exit 1
    fi
done

if [[ "${ENABLE_LATEST_PARALLAX}" != "ON" && "${ENABLE_LATEST_PARALLAX}" != "1" && ! -f "${GENEX_SRC}/parallax/CMakeLists.txt" ]]; then
    echo "Missing PARALLAX checkout: ${GENEX_SRC}/parallax"
    echo "Initialize the GenEx submodule before building:"
    echo "  git -C ${GENEX_SRC} submodule update --init parallax"
    echo "Or set ENABLE_LATEST_PARALLAX=ON to let CMake fetch PARALLAX from GitLab."
    exit 1
fi

export CONFIX_TOOLCHAIN_PATH="${CONFIX_TOOLCHAIN_PATH:-${CONFIX_CMAKE_DIR}/toolchains/mpcdf_raven}"
export PIP_NO_BUILD_ISOLATION="${PIP_NO_BUILD_ISOLATION:-1}"

cmake_args=(
    -S "${GENEX_SRC}"
    -B "${BUILD_DIR}"
    -G Ninja
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}"
    -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}"
    -DCMAKE_Fortran_COMPILER="${Fortran_COMPILER}"
    -DCMAKE_C_COMPILER="${C_COMPILER}"
    -DCMAKE_CXX_COMPILER="${CXX_COMPILER}"
    -DMPI_Fortran_COMPILER="${MPI_Fortran_COMPILER}"
    -DMPI_C_COMPILER="${MPI_C_COMPILER}"
    -DMPI_CXX_COMPILER="${MPI_CXX_COMPILER}"
    -DMPIEXEC_EXECUTABLE="${MPIEXEC_EXECUTABLE}"
    -DMPI_USE_MPIEXEC="${MPIEXEC_EXECUTABLE}"
    -DMPI_Fortran_ADDITIONAL_INCLUDE_DIRS="${MPI_Fortran_INCLUDE_DIRS}"
    -DMPI_Fortran_MODULE_DIR="${MPI_Fortran_MODULE_DIR}"
    -DMPI_Fortran_F77_HEADER_DIR="${MPI_Fortran_HEADER_DIR}"
    -DMPI_C_ADDITIONAL_INCLUDE_DIRS="${MPI_CXX_INCLUDE_DIRS}"
    -DMPI_CXX_ADDITIONAL_INCLUDE_DIRS="${MPI_CXX_INCLUDE_DIRS}"
    -DMPI_C_HEADER_DIR="${MPI_CXX_HEADER_DIR}"
    -DMPI_CXX_HEADER_DIR="${MPI_CXX_HEADER_DIR}"
    -DConfiX_DIR="${CONFIX_CMAKE_DIR}"
    -DMKL_DIR="${MKL_DIR}"
    -DPRECISION="${PRECISION}"
    -DCHIP="${CHIP}"
    -DGPU_VENDOR="${GPU_VENDOR}"
    -DGPU_NAME="${GPU_NAME}"
    -DGPU_CHIP="${GPU_CHIP}"
    -DCUDA_TARGET_ARCH="${CUDA_TARGET_ARCH}"
    -DNVHPC_CUDA_VERSION="${NVHPC_CUDA_VERSION}"
    -DAMGX_INCLUDE_DIR="${AMGX_INCLUDE_DIR}"
    -DAMGX_LIBRARY="${AMGX_LIBRARY}"
    -DCMAKE_PROJECT_TOP_LEVEL_INCLUDES="${AUDIT_DIR}/cmake/use_audit_repositories.cmake"
    -UREAX_SET_FLAGS_FUNCTION
    -UPARALLAX_SET_FLAGS_FUNCTION
    -DENABLE_GPU=ON
    -DENABLE_OPENMPX=ON
    -DENABLE_PARALLAX_GPU=ON
    -DENABLE_SHARED_GENEX_LIB=ON
    -DENABLE_UTESTS=OFF
    -DENABLE_MKL=ON
    -DOFFLOAD_BACKEND="${OFFLOAD_BACKEND}"
    -DPARALLAX_OFFLOAD_BACKEND="${PARALLAX_OFFLOAD_BACKEND}"
    -DENABLE_LATEST_PARALLAX="${ENABLE_LATEST_PARALLAX}"
    -DPARALLAX_ENABLE_UTESTS=OFF
    -DPARALLAX_ENABLE_SHARED_LIB=ON
    -DPARALLAX_ENABLE_PACCX=ON
    -DPARALLAX_ENABLE_MKL=ON
    -DREAX_ENABLE_UTESTS=OFF
    -DREAX_ENABLE_SHARED_LIB=ON
    -DREAX_ENABLE_MKL=ON
    -DPACCX_ENABLE_CODE=ON
    -DPACCX_ENABLE_CUDA=ON
    -DPACCX_ENABLE_AMGX=ON
    -DPACCX_ENABLE_DOC=OFF
    -DPACCX_ENABLE_TESTING=OFF
    -DPACCX_ENABLE_MKL_DIRECT=OFF
    -DPACCX_ENABLE_CUSPARSE_DIRECT=ON
    -DPACCX_ENABLE_SLU_DIRECT=OFF
    -DPACCX_ENABLE_SLU_MT_DIRECT=OFF
    -DPACCX_ENABLE_EXTERNAL_ONLY=OFF
)

signature_file="${BUILD_DIR}/.genejax_configure_signature"
signature="$(printf '%s\n' "${cmake_args[@]}")"

if [[ "${FORCE_CONFIGURE}" == "1" ]]; then
    cmake -E rm -rf "${BUILD_DIR}"
elif [[ -f "${BUILD_DIR}/CMakeCache.txt" ]]; then
    cached_source="$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "${BUILD_DIR}/CMakeCache.txt")"
    canonical_source="$(cd "${GENEX_SRC}" && pwd -P)"

    if [[ -n "${cached_source}" && "${cached_source}" != "${canonical_source}" ]]; then
        echo "Removing stale GenEx build directory."
        echo "  cached source: ${cached_source}"
        echo "  current source: ${canonical_source}"
        cmake -E rm -rf "${BUILD_DIR}"
    elif [[ ! -f "${signature_file}" ]] || [[ "$(cat "${signature_file}")" != "${signature}" ]]; then
        echo "Removing stale GenEx build directory due to changed configure inputs."
        cmake -E rm -rf "${BUILD_DIR}"
    fi
fi

echo "Configuring GenEx GPU superbuild in ${BUILD_DIR}"
cmake "${cmake_args[@]}"
mkdir -p "${BUILD_DIR}"
printf '%s' "${signature}" > "${signature_file}"

if [[ "${CONFIGURE_ONLY}" == "1" ]]; then
    echo "Configure complete."
    exit 0
fi

echo "Building GenEx GPU superbuild with ${BUILD_JOBS} jobs"
cmake --build "${BUILD_DIR}" --parallel "${BUILD_JOBS}"

echo "Installing GenEx GPU superbuild into ${INSTALL_DIR}"
cmake --install "${BUILD_DIR}"
