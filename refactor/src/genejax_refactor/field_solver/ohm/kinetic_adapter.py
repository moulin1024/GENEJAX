"""Adapters from typed kinetic RHS records to Ohm-law field inputs."""

from __future__ import annotations

from genejax_refactor.field_solver.ohm.builders import build_ohm_inputs_from_distribution
from genejax_refactor.kinetic.types import KineticRHSComponents


def build_ohm_inputs_from_kinetic_pre_dynamic(
    distribution,
    pre_dynamic: KineticRHSComponents,
    arrays,
):
    """Build Ohm inputs from a typed pre-dynamic kinetic RHS record."""

    if pre_dynamic.pre_dynamic is None:
        raise ValueError("pre_dynamic.pre_dynamic is required to build Ohm inputs")
    return build_ohm_inputs_from_distribution(distribution, pre_dynamic.pre_dynamic, arrays)
