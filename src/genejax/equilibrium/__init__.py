"""Magnetic-equilibrium interfaces and numerical-equilibrium helpers."""

from __future__ import annotations

from .interface import (
    EquilibriumMetadata,
    MagneticEquilibrium,
    NumericalEquilibrium,
    load_equilibrium,
    load_numerical_equilibrium,
)
from .numerical_2d import read_numerical_equilibrium_2d
from .params import read_int_order_from_params, read_normalization_from_params
from .reference import (
    TWO_PI,
    FluxRegion,
    NumericalEquilibriumReference,
    evaluate_components,
    evaluate_derived_geometry,
    evaluate_fields,
    in_divertor_vessel,
    norm_b_cartesian,
    numerical_target_mask,
    points_inside_polygon,
    poloidal_theta,
    read_reference_equilibrium,
    rk4_fieldline_length,
    rk4_trace,
)
from .types import (
    DISTRICT_CLOSED,
    DISTRICT_CORE,
    DISTRICT_DOME,
    DISTRICT_OUT,
    DISTRICT_PRIVFLUX,
    DISTRICT_SOL,
    DISTRICT_WALL,
    SOLVED_DISTRICTS,
    GridLimits,
    NumericalEquilibrium2D,
)

__all__ = [
    "DISTRICT_CLOSED",
    "DISTRICT_CORE",
    "DISTRICT_DOME",
    "DISTRICT_OUT",
    "DISTRICT_PRIVFLUX",
    "DISTRICT_SOL",
    "DISTRICT_WALL",
    "SOLVED_DISTRICTS",
    "EquilibriumMetadata",
    "FluxRegion",
    "GridLimits",
    "MagneticEquilibrium",
    "NumericalEquilibrium",
    "NumericalEquilibrium2D",
    "NumericalEquilibriumReference",
    "TWO_PI",
    "evaluate_components",
    "evaluate_derived_geometry",
    "evaluate_fields",
    "in_divertor_vessel",
    "load_equilibrium",
    "load_numerical_equilibrium",
    "norm_b_cartesian",
    "numerical_target_mask",
    "points_inside_polygon",
    "poloidal_theta",
    "read_numerical_equilibrium_2d",
    "read_int_order_from_params",
    "read_normalization_from_params",
    "read_reference_equilibrium",
    "rk4_fieldline_length",
    "rk4_trace",
]
