"""Gyrokinetic state, equations, operators, and timestep semantics."""

from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "CollisionMoments": ".moments",
    "CsrFieldSystem": ".field_equations",
    "ElectromagneticFields": ".state",
    "EquationDiagnostics": ".diagnostics",
    "FieldEquationRequest": ".field_equations",
    "FieldGeometry": ".system",
    "FieldSolverPolicy": ".field_equations",
    "Geometry": ".system",
    "GyrokineticSystem": ".system",
    "KineticDistribution": ".state",
    "KineticMoments": ".moments",
    "MatrixFreeFieldSystem": ".field_equations",
    "MaxwellFieldEquationRequests": ".field_equations",
    "MaxwellMoments": ".moments",
    "MaxwellSources": ".fields",
    "Numerics": ".system",
    "OhmLawMoments": ".moments",
    "PlasmaFields": ".state",
    "PlasmaState": ".state",
    "RhsDiagnostics": ".diagnostics",
    "Rk4StageDiagnostics": ".diagnostics",
    "SpeciesSet": ".system",
    "StepDiagnostics": ".diagnostics",
    "VelocitySpace": ".system",
    "collision_moments": ".operators",
    "collision_parameters": ".operators",
    "collision_rhs": ".operators",
    "fields_from_plasma": ".state",
    "genex_gyrokinetic_stage": ".timestep",
    "genex_gyrokinetic_stage_term": ".timestep",
    "gyrokinetic_rhs": ".equations.rhs",
    "inductive_parallel_acceleration": ".operators",
    "kinetic_moments": ".operators",
    "maxwell_moments": ".operators",
    "maxwell_sources": ".equations.fields",
    "maxwell_sources_from_moments": ".fields",
    "ohms_law_moments": ".operators",
    "ohms_law_sources": ".operators",
    "pre_inductive_gyrokinetic_rhs": ".operators",
    "rk4_integrate": ".timestep",
    "rk4_step": ".timestep",
    "solve_ampere": ".solvers",
    "solve_field_equations": ".equations.fields",
    "solve_linear_field_system": ".solvers",
    "solve_ohms_law": ".solvers",
    "solve_parallel_electric_field": ".equations.fields",
    "solve_quasineutrality": ".solvers",
    "static_phase_space_advection": ".operators",
    "with_distribution": ".state",
    "with_fields": ".state",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value
