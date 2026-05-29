#!/usr/bin/env python
"""Audit the math-first physics facade against the executable JAX path."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genejax.jax.model_adapter import (  # noqa: E402
    plasma_from_jax_state,
    plasma_to_jax_state,
    system_from_static,
)
from genejax.gyrokinetics.state import with_fields  # noqa: E402
from genejax.gyrokinetics import (  # noqa: E402
    rk4_step as physics_rk4_step,
    solve_field_equations,
)
from genejax.jax import (  # noqa: E402
    make_solver_state,
    rk4_step as execution_rk4_step,
    solve_fields_for_state,
)
from genejax.workflows.jax_runtime import (  # noqa: E402
    build_jax_static_context,
    initialize_jax_state,
    solve_diagnostics_to_dict,
    step_diagnostics_to_dict,
)
from genejax.workflows.context import build_static_context_from_ref  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=Path("data/audit_ref/default/params_in.txt"))
    parser.add_argument("--mesh", type=Path, default=Path("data/audit_ref/default/mesh.nc"))
    parser.add_argument("--equilibrium", type=Path, default=Path("data/audit_ref/default/TCV-X21.nc"))
    parser.add_argument("--output", type=Path, default=Path("data/audit_ref/reports/physics_facade_audit.json"))
    parser.add_argument("--phi-index", type=int, default=0)
    parser.add_argument("--spline-backend", choices=("scipy", "parallax-numpy"), default="parallax-numpy")
    parser.add_argument("--rk4-substeps", type=int, default=1)
    parser.add_argument("--atol", type=float, default=1.0e-12)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    host_context = build_static_context_from_ref(
        params_path=args.params,
        mesh_path=args.mesh,
        equilibrium_path=args.equilibrium,
        phi_index=args.phi_index,
        spline_backend=args.spline_backend,
        rk4_substeps=args.rk4_substeps,
    )
    static = build_jax_static_context(host_context, n_phi=int(host_context.run.mesh.n_points_phi))
    system = system_from_static(static)
    solver_state = make_solver_state()

    zero_field_state = initialize_jax_state(host_context, static)
    execution_initial, execution_initial_diag = solve_fields_for_state(zero_field_state, static, solver_state)
    execution_initial_info = solve_diagnostics_to_dict(execution_initial_diag)

    physics_initial = plasma_from_jax_state(zero_field_state)
    initial_fields, physics_initial_info = solve_field_equations(physics_initial, system)
    physics_initial = with_fields(physics_initial, initial_fields)
    physics_initial_jax = plasma_to_jax_state(physics_initial)

    physics_next, physics_info = physics_rk4_step(physics_initial, system)
    execution_next, execution_step_diag = execution_rk4_step(execution_initial, static, solver_state)
    execution_info = step_diagnostics_to_dict(execution_step_diag)
    physics_next_jax = plasma_to_jax_state(physics_next)

    comparisons = {
        "initial_phi": _compare(physics_initial_jax.phi, execution_initial.phi, args.atol),
        "initial_apar": _compare(physics_initial_jax.apar, execution_initial.apar, args.atol),
        "initial_bpar": _compare(physics_initial_jax.bpar, execution_initial.bpar, args.atol),
        "next_distribution": _compare(physics_next_jax.f, execution_next.f, args.atol),
        "next_phi": _compare(physics_next_jax.phi, execution_next.phi, args.atol),
        "next_apar": _compare(physics_next_jax.apar, execution_next.apar, args.atol),
        "next_bpar": _compare(physics_next_jax.bpar, execution_next.bpar, args.atol),
    }
    passed = all(item["passed"] for item in comparisons.values())
    report = {
        "schema": "genejax.gyrokinetics.facade_audit.v1",
        "passed": passed,
        "atol": args.atol,
        "shape": {
            "distribution": tuple(int(item) for item in execution_next.f.shape),
            "fields": tuple(int(item) for item in execution_next.phi.shape),
        },
        "comparisons": comparisons,
        "diagnostics": {
            "physics_initial_fields": physics_initial_info,
            "execution_initial_fields": execution_initial_info,
            "physics_step": physics_info,
            "execution_step": execution_info,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(_json_value(report), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {args.output}")
    print(f"passed={passed}")
    for label, item in comparisons.items():
        print(f"{label}: max_abs={item['max_abs']:.6e} passed={item['passed']}")
    return 0 if passed else 1


def _compare(left, right, atol: float) -> dict[str, Any]:
    left_np = np.asarray(left, dtype=np.float64)
    right_np = np.asarray(right, dtype=np.float64)
    diff = np.abs(left_np - right_np)
    max_abs = float(np.max(diff)) if diff.size else 0.0
    return {
        "passed": bool(max_abs <= atol),
        "atol": float(atol),
        "max_abs": max_abs,
        "shape": tuple(int(item) for item in left_np.shape),
    }


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        if hasattr(value, "to_dict"):
            return _json_value(value.to_dict())
        return _json_value(value.__dict__)
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if hasattr(value, "shape"):
        arr = np.asarray(value)
        if arr.shape == ():
            return arr.item()
        return arr.tolist()
    return value


if __name__ == "__main__":
    raise SystemExit(main())
