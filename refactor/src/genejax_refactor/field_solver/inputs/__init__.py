"""Field-source input contracts for field-equation adapters."""

from genejax_refactor.field_solver.inputs.builders import (
    build_maxwell_field_inputs,
    build_maxwell_field_inputs_vp_streaming,
    build_ohm_inputs,
    maxwell_field_inputs_kernel,
)
from genejax_refactor.field_solver.inputs.types import MaxwellFieldInputs, OhmInputs

__all__ = [
    "MaxwellFieldInputs",
    "OhmInputs",
    "build_maxwell_field_inputs",
    "build_maxwell_field_inputs_vp_streaming",
    "build_ohm_inputs",
    "maxwell_field_inputs_kernel",
]
