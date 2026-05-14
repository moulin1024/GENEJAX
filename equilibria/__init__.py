"""Equilibrium-domain utilities for GENEJAX."""

__all__ = [
    "build_bilinear_mapping",
    "build_equilibrium_domain",
    "build_lagrange_mapping",
    "fieldline_rhs",
    "interpolation_order_from_mapping_order",
    "lagrange_weights",
    "load_domain",
    "load_equilibrium_field",
    "mapping_order_from_interpolation_order",
    "run_pipeline",
    "trace_rk4",
    "write_mapping_h5",
]


def __getattr__(name: str):
    if name == "build_equilibrium_domain":
        from .domain import build_equilibrium_domain

        return build_equilibrium_domain
    if name in {
        "build_bilinear_mapping",
        "build_lagrange_mapping",
        "fieldline_rhs",
        "interpolation_order_from_mapping_order",
        "lagrange_weights",
        "load_domain",
        "load_equilibrium_field",
        "mapping_order_from_interpolation_order",
        "trace_rk4",
        "write_mapping_h5",
    }:
        from . import fieldline_mapping

        return getattr(fieldline_mapping, name)
    if name == "run_pipeline":
        from .field_pipeline import run_pipeline

        return run_pipeline
    raise AttributeError(name)
