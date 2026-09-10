"""Opt-in section timings around the unchanged production RK4 kernels."""

from genejax.field_solver.inputs import build_maxwell_field_inputs
from genejax.field_solver.runtime import solve_fields_for_state
from genejax.runtime.profiling import StepProfiler
from genejax.timestep.sectioned_runner import SectionedRk4Runner


class ProfiledSectionedRk4Runner(SectionedRk4Runner):
    """Time production kernels while preserving static RHS/collision fusion."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.profiler = StepProfiler()
        self.field_solver = self.profiler.measure("maxwell_solver", self.field_solver)
        self.ohm_solver = self.profiler.measure("ohm_solver", self.ohm_solver)
        self.pre_dynamic_kernel = self.profiler.measure(
            "static_rhs_collision", self.pre_dynamic_kernel,
        )

        for attribute, component in (
            ("_field_inputs", "maxwell_inputs_stage"),
            ("ohm_input_runner", "ohm_inputs"),
            ("total_rhs_kernel", "induction_rhs"),
            ("stage_update_kernel", "rk_stage_update"),
            ("state_update_kernel", "rk_accumulation_initial"),
            ("accumulated_update_kernel", "rk_accumulation_update"),
        ):
            setattr(self, attribute, self.profiler.measure(component, getattr(self, attribute)))
        self.endpoint_input_builder = self.profiler.measure(
            "maxwell_inputs_endpoint", build_maxwell_field_inputs,
        )

    def _solve_endpoint_fields(self, state, guess):
        return solve_fields_for_state(
            self.static_model, state, initial_guess=guess, materialize=False,
            field_solver=self.field_solver, field_input_builder=self.endpoint_input_builder,
        )

    def step(self, plan, state):
        return self.profiler.step(super().step, plan, state)
