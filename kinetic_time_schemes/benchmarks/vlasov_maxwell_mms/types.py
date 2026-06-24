"""Benchmark-level configuration and diagnostic records."""

from __future__ import annotations

from dataclasses import dataclass

from ...mms.vlasov_maxwell.problem import Array

@dataclass(frozen=True)
class RunConfig:
    dt: float
    tfinal: float
    predictor: str
    startup: str
    stage_corrector: str
    local_ohm_alpha: float
    subspace_rank: int
    attention_memory_rank: int
    spatial_response_rank: int
    subspace_ridge: float
    subspace_tolerance: float
    subspace_theta: float
    subspace_update: str
    response_mode: str
    ohm_response_mode: str
    attention_temperature: float
    attention_recency: float
    attention_prior_lambda: float
    attention_select: str
    theta_mode: str
    gate_eta_off: float
    gate_eta_on: float
    gate_ohm_eta_off: float
    gate_ohm_eta_on: float
    gate_residual_good: float
    gate_residual_bad: float
    gate_source_floor: float
    fallback_mode: str
    fallback_action: str
    fallback_eta: float
    fallback_ohm_eta: float
    fallback_residual: float
    fallback_hold_steps: int
    recovery_mode: str
    recovery_rank: int
    rhs_projection_rank: int
    recovery_theta: float
    recovery_temperature: float
    recovery_recency: float
    recovery_eta_off: float
    recovery_eta_on: float
    recovery_limiter: float
    recovery_floor: float

@dataclass
class RunDiagnostics:
    method: str
    dt: float
    steps: int
    field_solves: int
    rel_f: float
    rel_density: float
    rel_current: float
    rel_phi: float
    rel_apar: float
    rel_epar: float
    stable: bool


@dataclass
class ResponseBasis:
    fields: list[Array]
    sources: list[Array]


@dataclass
class RecoveryMemory:
    times: list[float]
    fields: list[Array]
    sources: list[Array]


@dataclass
class ProjectedRhsMemory:
    times: list[float]
    coeffs: list[Array]
    sources: list[Array]


class StageFallbackSignal(RuntimeError):
    """Raised to restart the current step with full stage field solves."""


PREDICTOR_ORDER = {
    "constant": 0,
    "linear": 1,
    "quadratic": 2,
    "cubic": 3,
}
