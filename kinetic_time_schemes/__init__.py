"""Generic kinetic time-scheme primitives.

The package-level API is centered on Galerkin field reconstruction.  Concrete
MMS benchmarks and ad hoc comparison schemes live under ``kinetic_time_schemes.mms``.
"""

from .galerkin import (
    GalerkinMemory,
    append_memory_pair,
    least_squares_field_response,
    orthonormalize,
    projected_operator_response,
    residual_minimizing_correction,
    source_projection_residual,
    weighted_dot,
    weighted_norm,
)
from .history import lagrange_predict
from .integrators import (
    rk4_step,
    smooth_endpoint_weight,
)

__all__ = [
    "append_memory_pair",
    "GalerkinMemory",
    "lagrange_predict",
    "least_squares_field_response",
    "orthonormalize",
    "projected_operator_response",
    "residual_minimizing_correction",
    "rk4_step",
    "source_projection_residual",
    "smooth_endpoint_weight",
    "weighted_dot",
    "weighted_norm",
]
