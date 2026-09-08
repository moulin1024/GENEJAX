#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python -m pip install -e "${repo_root}"
cd "${repo_root}"
# Fixture-dependent production tests were removed; retain the native MMS gate.
python -m pytest -o addopts="" -q tests/test_gmg_field_solver_mms.py
