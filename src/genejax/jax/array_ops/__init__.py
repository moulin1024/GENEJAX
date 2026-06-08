"""Reusable JAX array computation primitives."""

from .vp_stencils import (
    CENTERED_4TH_OFFSETS,
    HYPERDIFFUSION_4TH_OFFSETS,
    centered_derivative_4th,
    hyperdiffusion_4th,
    shifted_derivative_reduction,
    shifted_hyperdiffusion_reduction,
    vp_neighbor_arrays,
    vp_shift_slices,
)

__all__ = [
    "CENTERED_4TH_OFFSETS",
    "HYPERDIFFUSION_4TH_OFFSETS",
    "centered_derivative_4th",
    "hyperdiffusion_4th",
    "shifted_derivative_reduction",
    "shifted_hyperdiffusion_reduction",
    "vp_neighbor_arrays",
    "vp_shift_slices",
]
