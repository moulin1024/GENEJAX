"""Decomposed GENEX static-RHS helpers.

The complete static RHS is still exposed through
``vlasov.timestep.static_rhs.compute_full_genex_static_rhs`` for compatibility.
This package contains smaller pieces used to profile and progressively replace
the monolithic direct translation with cheaper kernels.
"""

from .profile import (
    StaticRhsMemoryEstimate,
    estimate_static_rhs_working_set,
    profile_static_rhs_phase,
)
from .stages import (
    StaticRhsStageInputs,
    active_runtime_arrays,
    compute_fieldline_derivative_weights,
    compute_fieldline_distribution_plane,
    compute_fieldline_scalar_plane,
    compute_arakawa_bracket_probe,
    compute_arakawa_streaming_probe,
    compute_rz_distribution_derivative,
    compute_vp_distribution_derivative,
)

__all__ = [
    "StaticRhsMemoryEstimate",
    "StaticRhsStageInputs",
    "active_runtime_arrays",
    "compute_fieldline_derivative_weights",
    "compute_fieldline_distribution_plane",
    "compute_fieldline_scalar_plane",
    "compute_arakawa_bracket_probe",
    "compute_arakawa_streaming_probe",
    "compute_rz_distribution_derivative",
    "compute_vp_distribution_derivative",
    "estimate_static_rhs_working_set",
    "profile_static_rhs_phase",
]
