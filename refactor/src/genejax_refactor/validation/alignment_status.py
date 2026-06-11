"""Static production-alignment status report."""

from __future__ import annotations

from pathlib import Path
from typing import Any

ALIGNMENT_TOLERANCE = 1.0e-10

_CASES = (
    {
        "name": "genex_tcv_direct_1level",
        "path": Path("case/genex_tcv_direct_1level"),
        "solver": "direct",
        "runtime": "single_process",
        "audit_role": "production_direct",
        "tolerance_target": ALIGNMENT_TOLERANCE,
    },
    {
        "name": "gmg_annulus_mms",
        "path": Path("refactor/tests/test_gmg_field_solver_mms.py"),
        "solver": "gmg",
        "runtime": "manufactured_solution",
        "audit_role": "solver_quality",
        "tolerance_target": "mms_report_thresholds",
    },
    {
        "name": "structured_jshard_smoke",
        "path": Path("case/structured_jshard_smoke"),
        "solver": "direct",
        "runtime": "phi_local",
        "audit_role": "local_sharded_parity",
        "tolerance_target": ALIGNMENT_TOLERANCE,
    },
)


def build_alignment_status(repo_root: Path) -> dict[str, Any]:
    """Return a JSON-friendly snapshot of production alignment surfaces."""

    root = Path(repo_root)
    return {
        "schema": "genejax_refactor.alignment_status.v1",
        "oracle": "GENEX direct output + refactor GMG MMS",
        "tolerance": ALIGNMENT_TOLERANCE,
        "cases": tuple(_case_status(root, case) for case in _CASES),
        "surfaces": {
            "refactor_v1": "complete",
            "single_process_direct": "production_audit",
            "single_process_gmg": "implemented_mms_audited",
            "output_cadence": "implemented",
            "restart_single_process": "implemented",
            "sharded_runtime": "phi_local_parity_audited",
            "sharded_gmg": "distribution_axis_default_audited",
            "sharded_restart": "phi_local_restart_audited",
            "jax_sharding_phi": "audited",
            "jax_sharding_v_parallel": "audited",
            "jax_sharding_mu": "audited",
            "jax_sharding_species": "audited",
            "jax_sharding_mesh": "planned_field_solver_domain_decomposition",
            "jax_distributed": "process_local_source_reduce_audited",
            "field_source_reduce": "direct_runtime_audited",
            "distributed_field_solver": "planned",
        },
    }


def _case_status(root: Path, case: dict[str, Any]) -> dict[str, Any]:
    case_root = root / case["path"]
    if case["runtime"] == "manufactured_solution":
        existing = {"mms_test": case_root.exists()}
        return {
            "name": case["name"],
            "case_root": str(case_root),
            "solver": case["solver"],
            "runtime": case["runtime"],
            "audit_role": case["audit_role"],
            "tolerance_target": case["tolerance_target"],
            "files": {"mms_test": str(case_root)},
            "existing": existing,
            "ready": existing["mms_test"],
        }
    files = {
        "params": case_root / "params_in.txt",
        "mesh": case_root / "mesh.nc",
        "initial_checkpoint": case_root / "part_1" / "checkpoint_1.nc",
        "initial_fields": case_root / "part_1" / "em_fields.nc",
        "final_checkpoint": case_root / "part_2" / "checkpoint_1.nc",
        "final_fields": case_root / "part_2" / "em_fields.nc",
    }
    existing = {name: path.exists() for name, path in files.items()}
    return {
        "name": case["name"],
        "case_root": str(case_root),
        "solver": case["solver"],
        "runtime": case["runtime"],
        "audit_role": case["audit_role"],
        "tolerance_target": case["tolerance_target"],
        "files": {name: str(path) for name, path in files.items()},
        "existing": existing,
        "ready": all(existing.values()) if case["runtime"] != "phi_local" else existing["params"] and existing["mesh"],
    }
