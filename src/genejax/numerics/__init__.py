"""Numerical discretization, solvers, and IVP integration methods."""

from __future__ import annotations

_EXPORT_MODULES = {
    "ButcherTableau": ".time_integration",
    "CLASSICAL_RK4": ".time_integration",
    "CLASSICAL_RK4_STEPPER": ".time_integration",
    "COLLISION_MOMENT_BASIS": ".velocity_space",
    "ParallaxBSpline2D": ".bspline",
    "ParallaxBSpline2DCuPy": ".bspline",
    "ExplicitRungeKutta": ".time_integration",
    "FIELD_MOMENT_BASIS": ".velocity_space",
    "GYRO_VP_MOMENT_BASIS": ".velocity_space",
    "KINETIC_MOMENT_BASIS": ".velocity_space",
    "MomentBasis": ".velocity_space",
    "PHI_SPECIES_MESH_VP_MU": ".velocity_space",
    "PLANE_SPECIES_MESH_VP_MU": ".velocity_space",
    "Rk4Tableau": ".time_integration",
    "StepResult": ".time_integration",
    "VelocityQuadrature": ".velocity_space",
    "dbvalu": ".bspline",
    "explicit_runge_kutta_step": ".time_integration",
    "make_velocity_quadrature": ".velocity_space",
    "parallax_auto_knots": ".bspline",
    "reduce_species_velocity": ".velocity_space",
    "solve_ampere": ".fields",
    "solve_linear_field_system": ".fields",
    "solve_ohms_law": ".fields",
    "solve_quasineutrality": ".fields",
    "velocity_moment_weights": ".velocity_space",
    "velocity_moments": ".velocity_space",
}

__all__ = list(_EXPORT_MODULES)


def __getattr__(name):
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(name)

    from importlib import import_module

    module = import_module(module_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
