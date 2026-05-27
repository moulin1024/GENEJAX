#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

BUILD_DIR="${BUILD_DIR:-../audit/build/genex-public-macos-superlu}"
GENEX_BIN="${GENEX_BIN:-${BUILD_DIR}/bin/genex}"
NP="${NP:-1}"
CHECK_ONLY="${CHECK_ONLY:-0}"
RUNTIME_LIMIT="${RUNTIME_LIMIT:-}"

if [[ ! -x "${GENEX_BIN}" ]]; then
    echo "GENEX executable not found: ${GENEX_BIN}" >&2
    echo "Set BUILD_DIR or GENEX_BIN to the local GENEX build." >&2
    exit 1
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-false}"
export OMP_STACKSIZE="${OMP_STACKSIZE:-256M}"

#export PARALLAX_MAP_BACKEND=tracx
#export PARALLAX_FIELDLINE_INTEGRATOR=rk8   # 或 rk45
#export PARALLAX_TRACX_BACKEND=cuda
#export PARALLAX_FIELDLINE_SUBSTEPS=1

if [[ "${CHECK_ONLY}" == "1" ]]; then
    echo "Checking params_in.txt with ${GENEX_BIN}"
    "${GENEX_BIN}" -c params_in.txt
    exit 0
fi

rm -f mesh.nc
rm -rf part*

echo "Running ${GENEX_BIN} with ${NP} MPI ranks and ${OMP_NUM_THREADS} OpenMP threads per rank"
genex_args=(-o ./)
if [[ -n "${RUNTIME_LIMIT}" ]]; then
    genex_args+=(-t "${RUNTIME_LIMIT}")
fi
genex_args+=(params_in.txt)

mpiexec -n "${NP}" "${GENEX_BIN}" "${genex_args[@]}"

# nsys profile \
#  --trace=cuda,nvtx,mpi \
#  -o genex_profile ${BUILD_DIR}/bin/genex -o ./ params_in.txt
