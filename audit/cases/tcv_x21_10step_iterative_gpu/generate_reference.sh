#!/usr/bin/env bash
set -euo pipefail

CASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${CASE_DIR}/../../.." && pwd)"
INPUT_DIR="${CASE_DIR}/input"
REFERENCE_DIR="${CASE_DIR}/reference"
REFERENCE_SIGNATURE_FILE="${REFERENCE_DIR}/.genejax_reference_signature"

GENEX_BIN="${GENEX_BIN:-${ROOT_DIR}/audit/install/genex-gpu/bin/genex}"
MPIEXEC="${MPIEXEC:-mpiexec}"
NP="${NP:-1}"
FORCE="${FORCE:-0}"

if [[ ! -x "${GENEX_BIN}" ]]; then
    echo "GENEX executable not found: ${GENEX_BIN}" >&2
    echo "Set GENEX_BIN=/path/to/genex or build the audit GenEx target first." >&2
    exit 1
fi

digest_stream() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 | awk '{print $1}'
    else
        python -c 'import hashlib,sys; print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())'
    fi
}

file_digest() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        python - "$1" <<'PY'
import hashlib
import pathlib
import sys

print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())
PY
    fi
}

expected_signature="$(
    {
        printf 'case=%s\n' "$(basename "${CASE_DIR}")"
        printf 'np=%s\n' "${NP}"
        printf 'omp_threads=%s\n' "${OMP_NUM_THREADS:-4}"
        printf 'genex_bin=%s\n' "$(file_digest "${GENEX_BIN}")"
        printf 'generate_reference=%s\n' "$(file_digest "${BASH_SOURCE[0]}")"
        printf 'params_in=%s\n' "$(file_digest "${INPUT_DIR}/params_in.txt")"
        printf 'params_electrons=%s\n' "$(file_digest "${INPUT_DIR}/params_electrons.txt")"
        printf 'params_ions=%s\n' "$(file_digest "${INPUT_DIR}/params_ions.txt")"
        printf 'equilibrium=%s\n' "$(file_digest "${ROOT_DIR}/audit/config/TCV-X21.nc")"
    } | digest_stream
)"

reference_is_complete() {
    for required in \
        "${REFERENCE_DIR}/params_in.txt" \
        "${REFERENCE_DIR}/mesh.nc" \
        "${REFERENCE_DIR}/TCV-X21.nc" \
        "${REFERENCE_DIR}/checkpoints/part_1/checkpoint_1.nc" \
        "${REFERENCE_DIR}/checkpoints/part_2/checkpoint_1.nc"; do
        if [[ ! -e "${required}" ]]; then
            return 1
        fi
    done
    return 0
}

if [[ "${FORCE}" != "1" ]] && reference_is_complete; then
    if [[ -f "${REFERENCE_SIGNATURE_FILE}" ]] && [[ "$(cat "${REFERENCE_SIGNATURE_FILE}")" == "${expected_signature}" ]]; then
        echo "Reusing cached 10-step reference in ${REFERENCE_DIR}"
        echo "  signature: ${expected_signature}"
        exit 0
    fi
    echo "Cached reference is stale; regenerating ${REFERENCE_DIR}"
    rm -rf "${REFERENCE_DIR}"
fi

if [[ "${FORCE}" == "1" ]]; then
    rm -rf "${REFERENCE_DIR}"
fi
mkdir -p "${REFERENCE_DIR}"

cp "${INPUT_DIR}/params_in.txt" "${REFERENCE_DIR}/params_in.txt"
cp "${INPUT_DIR}/params_electrons.txt" "${REFERENCE_DIR}/params_electrons.txt"
cp "${INPUT_DIR}/params_ions.txt" "${REFERENCE_DIR}/params_ions.txt"
ln -sfn "${ROOT_DIR}/audit/config/TCV-X21.nc" "${REFERENCE_DIR}/TCV-X21.nc"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-false}"
export OMP_STACKSIZE="${OMP_STACKSIZE:-256M}"

(
    cd "${REFERENCE_DIR}"
    rm -f mesh.nc
    rm -rf part_* checkpoints
    echo "Running ${GENEX_BIN} into ${REFERENCE_DIR}"
    "${MPIEXEC}" -n "${NP}" "${GENEX_BIN}" -o ./ params_in.txt
)

if [[ -d "${REFERENCE_DIR}/part_1" || -d "${REFERENCE_DIR}/part_2" ]]; then
    mkdir -p "${REFERENCE_DIR}/checkpoints"
    mv "${REFERENCE_DIR}"/part_* "${REFERENCE_DIR}/checkpoints/"
fi

for required in \
    "${REFERENCE_DIR}/params_in.txt" \
    "${REFERENCE_DIR}/mesh.nc" \
    "${REFERENCE_DIR}/TCV-X21.nc" \
    "${REFERENCE_DIR}/checkpoints/part_1/checkpoint_1.nc" \
    "${REFERENCE_DIR}/checkpoints/part_2/checkpoint_1.nc"; do
    if [[ ! -e "${required}" ]]; then
        echo "Missing expected reference artifact: ${required}" >&2
        exit 1
    fi
done

printf '%s' "${expected_signature}" > "${REFERENCE_SIGNATURE_FILE}"
echo "Generated 10-step reference in ${REFERENCE_DIR}"
