"""Placeholder operator metadata for Vlasov initialization."""

from __future__ import annotations

from .fieldline import FieldlineMapping
from .types import OperatorBundle


def build_operators(fieldline_mapping: FieldlineMapping | None) -> OperatorBundle:
    return OperatorBundle(
        boundary_condition="genex-dirichlet-fixed-boundary-zero-noncompute-fields",
        parallel_connection=(
            "csr-fieldline-mapping" if fieldline_mapping is not None else "not-initialized"
        ),
        rhs_static="parallel-advection-ready",
        rhs_dynamic="not-implemented",
        moments="density-temperature-from-distribution",
        collisions="none",
        sources="none",
    )
