"""Opt-in section timings around the unchanged production RK4/FERK4 kernels."""

from __future__ import annotations

from genejax.field_solver.inputs import build_maxwell_field_inputs
from genejax.field_solver.runtime import solve_fields_for_state
from genejax.observers import attach_section_profiler
from genejax.timestep.sectioned_runner import SectionedRk4Runner


class ProfiledSectionedRk4Runner(SectionedRk4Runner):
    """Time production kernels while preserving static RHS/collision fusion."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        attach_section_profiler(self, endpoint_input_builder=build_maxwell_field_inputs)

    def _solve_endpoint_fields(self, state, guess):
        return solve_fields_for_state(
            self.static_model,
            state,
            initial_guess=guess,
            materialize=False,
            field_solver=self.field_solver,
            field_input_builder=self.endpoint_input_builder,
        )

    def step(self, plan, state):
        return self.profiler.step(super().step, plan, state)


class ProfiledFerk4Runner(ProfiledSectionedRk4Runner):
    """FERK4 runner with the same section timings as the RK4 profiler."""

    def __init__(self, *args, **kwargs):
        from genejax.timestep.ferk4_runner import Ferk4Runner

        Ferk4Runner.__init__(self, *args, **kwargs)
        attach_section_profiler(self, endpoint_input_builder=build_maxwell_field_inputs)

    def step(self, plan, state):
        from genejax.timestep.ferk4_runner import Ferk4Runner

        return self.profiler.step(Ferk4Runner.step, plan, state)
