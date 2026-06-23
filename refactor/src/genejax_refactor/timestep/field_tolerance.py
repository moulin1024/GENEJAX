"""Diagnostics for RK field-solve tolerance budgets."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

_DEFAULT_SAFETY = 0.1
_DEFAULT_RHO_FLOOR = 1.0e-3
_DEFAULT_RHO_CAP = 1.0
_DEFAULT_RESIDUAL_TO_RHS_GAIN = 1.0
_TINY = 1.0e-300


def estimate_field_tolerance_from_rhs(
    rhs: Any,
    previous_rhs: Any | None,
    *,
    stage_index: int,
    dt: float,
    safety: float = _DEFAULT_SAFETY,
    rho_floor: float = _DEFAULT_RHO_FLOOR,
    rho_cap: float = _DEFAULT_RHO_CAP,
    residual_to_rhs_gain: float = _DEFAULT_RESIDUAL_TO_RHS_GAIN,
) -> dict[str, Any]:
    """Estimate a relative field tolerance target from RK stage RHS variation.

    This is a diagnostic only. The current solver tolerance is not modified.
    The estimate uses the perturbed-RK budget ``relative RHS defect ~ rho^4``,
    where ``rho`` is estimated from adjacent RK stage RHS differences.
    """

    common = {
        "schema": "genejax_refactor.field_tol_estimate.v1",
        "stage_index": int(stage_index),
        "dt": float(dt),
        "safety": float(safety),
        "rho_floor": float(rho_floor),
        "rho_cap": float(rho_cap),
        "residual_to_rhs_gain": float(residual_to_rhs_gain),
        "order_condition": "relative_stage_rhs_defect <= safety * rho^4",
        "norm": "unweighted_l2_distribution_rhs",
    }
    if previous_rhs is None:
        return {
            **common,
            "available": False,
            "reason": "first_stage_no_previous_rhs",
            "rhs_norm": _safe_norm(rhs),
            "previous_rhs_norm": None,
            "rhs_delta_norm": None,
            "rho_raw": None,
            "rho_used": None,
            "target_rhs_defect_rel": None,
            "estimated_field_tol": None,
        }

    rhs_shape = tuple(jnp.asarray(rhs).shape)
    previous_shape = tuple(jnp.asarray(previous_rhs).shape)
    if rhs_shape != previous_shape:
        return {
            **common,
            "available": False,
            "reason": "rhs_shape_mismatch",
            "rhs_shape": rhs_shape,
            "previous_rhs_shape": previous_shape,
            "rhs_norm": _safe_norm(rhs),
            "previous_rhs_norm": _safe_norm(previous_rhs),
            "rhs_delta_norm": None,
            "rho_raw": None,
            "rho_used": None,
            "target_rhs_defect_rel": None,
            "estimated_field_tol": None,
        }

    rhs_norm = _safe_norm(rhs)
    previous_norm = _safe_norm(previous_rhs)
    rhs_delta_norm = _safe_norm(jnp.asarray(rhs, dtype=jnp.float64) - jnp.asarray(previous_rhs, dtype=jnp.float64))
    if rhs_norm <= _TINY:
        return {
            **common,
            "available": False,
            "reason": "zero_rhs_norm",
            "rhs_norm": rhs_norm,
            "previous_rhs_norm": previous_norm,
            "rhs_delta_norm": rhs_delta_norm,
            "rho_raw": None,
            "rho_used": None,
            "target_rhs_defect_rel": None,
            "estimated_field_tol": None,
        }

    rho_raw = rhs_delta_norm / max(rhs_norm, _TINY)
    rho_used = min(max(rho_raw, float(rho_floor)), float(rho_cap))
    target_rhs_defect_rel = float(safety) * rho_used**4
    estimated_field_tol = target_rhs_defect_rel / max(float(residual_to_rhs_gain), _TINY)
    return {
        **common,
        "available": True,
        "reason": None,
        "rhs_norm": rhs_norm,
        "previous_rhs_norm": previous_norm,
        "rhs_delta_norm": rhs_delta_norm,
        "rho_raw": float(rho_raw),
        "rho_used": float(rho_used),
        "target_rhs_defect_rel": float(target_rhs_defect_rel),
        "estimated_field_tol": float(estimated_field_tol),
    }


def _safe_norm(value: Any) -> float:
    array = jnp.asarray(value, dtype=jnp.float64)
    return float(jnp.linalg.norm(jnp.ravel(array)))
