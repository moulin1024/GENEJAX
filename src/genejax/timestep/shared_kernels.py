"""Model-bound source and induction kernels shared by timestep runners."""

import jax

from genejax.field_solver.inputs.builders import maxwell_field_inputs_kernel
from genejax.kinetic import build_dynamic_kinetic_rhs
from genejax.kinetic.types import KineticTermInputs


def build_maxwell_input_kernel(arrays):
    @jax.jit
    def run(distribution):
        return maxwell_field_inputs_kernel(distribution, arrays)

    return run


def build_induction_rhs_kernel(arrays, plan):
    def run(pre_dynamic_rhs, distribution, epar):
        dynamic = build_dynamic_kinetic_rhs(
            KineticTermInputs(
                distribution=distribution, fields={"epar": epar}, static_arrays=arrays,
            ),
            induction_plan=plan,
        )
        return pre_dynamic_rhs + dynamic.dynamic

    return jax.jit(run, donate_argnums=(0,))
