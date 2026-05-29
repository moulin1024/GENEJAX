"""Host conversion helpers for JAX runtime diagnostics."""

from __future__ import annotations

import numpy as np

from genejax.jax.types import JaxSolveDiagnostics, JaxStepDiagnostics


def step_diagnostics_to_dict(value: JaxStepDiagnostics) -> dict[str, object]:
    """Convert one-step JAX diagnostics to a host dict for reports/JSON."""

    host = _host_diagnostics(value)
    stages = [
        {
            "stage": index + 1,
            "rhs_max_abs": host["stages"]["rhs_max_abs"][index],
            "field_solve": {
                "max_residual_norm": host["stages"]["field_solve"]["max_residual_norm"][index],
                "max_relative_residual": host["stages"]["field_solve"]["max_relative_residual"][index],
                "iterations": host["stages"]["field_solve"]["iterations"][index],
            },
            "ohms_law": {
                "max_residual_norm": host["stages"]["ohms_law"]["max_residual_norm"][index],
                "max_relative_residual": host["stages"]["ohms_law"]["max_relative_residual"][index],
                "iterations": host["stages"]["ohms_law"]["iterations"][index],
            },
        }
        for index in range(len(host["stages"]["rhs_max_abs"]))
    ]
    return {
        "schema": "genejax.jax.rk4_step.v3",
        "dt": host["dt"],
        "rhs_max_abs": host["rhs_max_abs"],
        "stages": stages,
        "final_field_solve": host["final_field_solve"],
    }


def scan_diagnostics_to_dict_list(value: JaxStepDiagnostics) -> list[dict[str, object]]:
    """Convert scan-stacked JAX diagnostics into a list of per-step host dicts."""

    host = _host_diagnostics(value)
    n_steps = len(host["rhs_max_abs"])
    out: list[dict[str, object]] = []
    for step_index in range(n_steps):
        stages = [
            {
                "stage": stage_index + 1,
                "rhs_max_abs": host["stages"]["rhs_max_abs"][step_index][stage_index],
                "field_solve": {
                    "max_residual_norm": host["stages"]["field_solve"]["max_residual_norm"][step_index][stage_index],
                    "max_relative_residual": host["stages"]["field_solve"]["max_relative_residual"][step_index][stage_index],
                    "iterations": host["stages"]["field_solve"]["iterations"][step_index][stage_index],
                },
                "ohms_law": {
                    "max_residual_norm": host["stages"]["ohms_law"]["max_residual_norm"][step_index][stage_index],
                    "max_relative_residual": host["stages"]["ohms_law"]["max_relative_residual"][step_index][stage_index],
                    "iterations": host["stages"]["ohms_law"]["iterations"][step_index][stage_index],
                },
            }
            for stage_index in range(len(host["stages"]["rhs_max_abs"][step_index]))
        ]
        out.append(
            {
                "schema": "genejax.jax.rk4_step.v3",
                "dt": host["dt"][step_index],
                "rhs_max_abs": host["rhs_max_abs"][step_index],
                "stages": stages,
                "final_field_solve": {
                    "max_residual_norm": host["final_field_solve"]["max_residual_norm"][step_index],
                    "max_relative_residual": host["final_field_solve"]["max_relative_residual"][step_index],
                    "iterations": host["final_field_solve"]["iterations"][step_index],
                },
            }
        )
    return out


def solve_diagnostics_to_dict(value: JaxSolveDiagnostics) -> dict[str, object]:
    """Convert solver diagnostics to a host dict for reports/JSON."""

    host = _host_diagnostics(value)
    return {
        "schema": "genejax.jax.solve_fields.v2",
        **host,
    }


def _host_diagnostics(value):
    if hasattr(value, "_asdict"):
        return {key: _host_diagnostics(item) for key, item in value._asdict().items()}
    if isinstance(value, dict):
        return {key: _host_diagnostics(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_host_diagnostics(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_host_diagnostics(item) for item in value)
    if hasattr(value, "shape"):
        arr = np.asarray(value)
        if arr.shape == ():
            return arr.item()
        return arr
    return value
