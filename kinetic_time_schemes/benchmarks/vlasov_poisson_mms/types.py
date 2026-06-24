"""Benchmark-level records for the Vlasov-Poisson MMS."""

from __future__ import annotations

from dataclasses import dataclass

from ...mms.vlasov_poisson.problem import Array


@dataclass(frozen=True)
class RunConfig:
    dt: float
    tfinal: float
    predictor: str
    startup: str
    subspace_rank: int
    subspace_ridge: float
    subspace_tolerance: float
    subspace_theta: float


@dataclass
class RunDiagnostics:
    method: str
    dt: float
    steps: int
    field_solves: int
    rel_f: float
    rel_density: float
    rel_phi: float
    rel_efield: float
    stable: bool


@dataclass
class ResponseBasis:
    fields: list[Array]
    sources: list[Array]


PREDICTOR_ORDER = {
    "constant": 0,
    "linear": 1,
    "quadratic": 2,
    "cubic": 3,
}
