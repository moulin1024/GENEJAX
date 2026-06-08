#!/usr/bin/env bash
set -euo pipefail

CASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${CASE_DIR}/../../.." && pwd)"
REFERENCE_DIR="${CASE_DIR}/reference"
REPORT_DIR="${CASE_DIR}/reports"
PYTHON="${PYTHON:-python}"
FIELD_SOLVER="${FIELD_SOLVER:-jax_direct}"
OHMS_LAW_BACKEND="${OHMS_LAW_BACKEND:-${FIELD_SOLVER}}"
INITIAL_FIELD_SOLVER="${INITIAL_FIELD_SOLVER:-${FIELD_SOLVER}}"

for required in \
    "${REFERENCE_DIR}/params_in.txt" \
    "${REFERENCE_DIR}/mesh.nc" \
    "${REFERENCE_DIR}/TCV-X21.nc" \
    "${REFERENCE_DIR}/checkpoints/part_1/checkpoint_1.nc" \
    "${REFERENCE_DIR}/checkpoints/part_2/checkpoint_1.nc"; do
    if [[ ! -e "${required}" ]]; then
        echo "Missing reference artifact: ${required}" >&2
        echo "Run ${CASE_DIR}/generate_reference.sh first." >&2
        exit 1
    fi
done

mkdir -p "${REPORT_DIR}"

cd "${ROOT_DIR}"
GENEJAX_AUDIT_OUTPUT_DIR="${REFERENCE_DIR}" \
GENEJAX_WORKFLOW_REPORT_DIR="${REPORT_DIR}" \
GENEJAX_AUDIT_FIELD_SOLVER="${FIELD_SOLVER}" \
GENEJAX_AUDIT_OHMS_LAW_BACKEND="${OHMS_LAW_BACKEND}" \
GENEJAX_AUDIT_INITIAL_FIELD_SOLVER="${INITIAL_FIELD_SOLVER}" \
"${PYTHON}" -m pytest \
    tests/regression/test_audit_suite.py::test_direct_ten_step_genex_genejax_checkpoint_audit \
    -q
