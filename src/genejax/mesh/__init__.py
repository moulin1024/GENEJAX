"""Numerical-equilibrium initialization utilities for the refactor package."""

from __future__ import annotations

_EXPORT_MODULES = {
    "DISTRICT_CLOSED": ".types",
    "DISTRICT_CORE": ".types",
    "DISTRICT_DOME": ".types",
    "DISTRICT_OUT": ".types",
    "DISTRICT_PRIVFLUX": ".types",
    "DISTRICT_SOL": ".types",
    "DISTRICT_WALL": ".types",
    "SOLVED_DISTRICTS": ".types",
    "DomainGrid": ".types",
    "EquilibriumMeshProducts": ".mesh_products",
    "FluxRegion": ".types",
    "GeometryFields": ".types",
    "GridLimits": ".types",
    "MeshPlane": ".parallax_mapping",
    "NumericalEquilibrium2D": ".types",
    "NumericalEquilibriumReference": "genejax.equilibrium",
    "build_audit_payload": ".audit",
    "build_domain_grid": ".domain_grid",
    "build_equilibrium_mesh_products": ".mesh_products",
    "build_map_csr": ".parallax_mapping",
    "build_maps_on_mesh": ".parallax_mapping",
    "build_not_in_target": ".parallax_mapping",
    "build_parcon_array": ".parallax_mapping",
    "classify_districts": ".domain_grid",
    "evaluate_derived_geometry": "genejax.equilibrium",
    "evaluate_fields": "genejax.equilibrium",
    "ghost_node_mask": ".domain_grid",
    "grid_from_spacing": ".domain_grid",
    "mesh_plane_from_netcdf": ".parallax_mapping",
    "mesh_plane_from_netcdf_group": ".parallax_mapping",
    "parallax_mesh_audit": ".audit",
    "polygon_mask": ".domain_grid",
    "precision_audit_against_legacy": ".audit",
    "read_equilibrium_reference_for_mesh": ".mesh_products",
    "read_int_order_from_params": ".audit",
    "read_normalization_from_params": ".audit",
    "read_numerical_equilibrium_2d": "genejax.equilibrium",
    "read_reference_equilibrium": "genejax.equilibrium",
    "rho_from_psi": ".domain_grid",
    "rk4_fieldline_length": "genejax.equilibrium",
    "rk4_trace": "genejax.equilibrium",
    "sample_domain_geometry": ".geometry_fields",
    "sample_geometry_fields": ".geometry_fields",
    "sample_psi": ".domain_grid",
    "write_audit_output": ".audit",
    "write_parallax_mesh_audit": ".audit",
}

__all__ = list(_EXPORT_MODULES)


def __getattr__(name):
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(name)

    from importlib import import_module

    module = import_module(module_name, __name__) if module_name.startswith(".") else import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value
