"""FERK4 history, solve schedule and nonlinear temporal order."""

from dataclasses import replace
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from genejax.field_solver.stage import FieldSolveDiagnostics, FieldSolveOutputs
from genejax.state import DynamicState, FieldState
from genejax.timestep.ferk4_runner import (
    ENDPOINT_WEIGHTS,
    HALF_STEP_WEIGHTS,
    Ferk4Runner,
    predict_fields,
    predict_field_pair,
)


@pytest.mark.parametrize("node,weights", [(0.5, HALF_STEP_WEIGHTS), (1.0, ENDPOINT_WEIGHTS)])
def test_cubic_prediction(node, weights):
    for degree in range(4):
        history = [
            FieldState(**{k: jnp.asarray(t**degree) for k in ("phi", "apar", "bpar", "epar")})
            for t in (-3.0, -2.0, -1.0, 0.0)
        ]
        actual = predict_fields(history, weights)
        np.testing.assert_allclose(actual.phi, node**degree, atol=1.0e-14)


def test_batched_field_prediction_and_diagnostics():
    from genejax.timestep.bounded_runner import _unpack_maxwell_diagnostics, _unpack_ohm_diagnostics
    rng = np.random.default_rng(721)
    names = ("phi", "apar", "bpar", "epar")
    history = [FieldState(**{name: jnp.asarray(rng.normal(size=(4, 7))) for name in names})
               for _ in range(4)]
    for actual, weights in zip(predict_field_pair(history), (HALF_STEP_WEIGHTS, ENDPOINT_WEIGHTS)):
        expected = predict_fields(history, weights)
        for name in names:
            np.testing.assert_allclose(getattr(actual, name), getattr(expected, name), rtol=1e-14, atol=1e-14)
    ds = jnp.asarray([[.5, .01, 7], [1.5, .03, 9]])
    np.testing.assert_array_equal(_unpack_maxwell_diagnostics(ds), ds)
    np.testing.assert_array_equal(_unpack_ohm_diagnostics(ds[0]), ds[0])


class ScalarFerk4(Ferk4Runner):
    """Nonlinear solved field E(u)=u, RHS=u E, exact u=1/(1-t)."""

    def __init__(self):
        self.history, self.endpoint_rhs, self.expected = [], None, None
        self.counts = dict(maxwell=0, ohm=0, rhs=0)
        self.static_model = SimpleNamespace(
            policies={"field": {"policy": SimpleNamespace(bpar_mode="zero")}},
            prescribed_sources=None,
            field_static=None,
            field_caches=None,
        )
        self.field_solver = self.solve
        self._field_inputs = lambda f, t: f
        self.ohm_input_runner = lambda f, pre: f
        self.ohm_solver = self.ohm
        self.pre_dynamic_kernel = self.rhs
        self.total_rhs_kernel = lambda pre, f, epar: pre + f * epar / 3
        self.state_update_kernel = lambda f, k, scale: f + scale * k
        self.stage_update_kernel = self.state_update_kernel
        self.accumulated_update_kernel = self.state_update_kernel
        self._stage_diagnostics = lambda d: d

    def solve(self, f, *args, **kwargs):
        self.counts["maxwell"] += 1
        return FieldSolveOutputs(
            phi=f, apar=f, bpar=f * 0, epar=None, diagnostics=FieldSolveDiagnostics(None, None)
        )

    def ohm(self, f, **kwargs):
        self.counts["ohm"] += 1
        return f, None

    def rhs(self, f, phi, *args):
        self.counts["rhs"] += 1
        return f * (phi + args[0]) / 3

    def _solve_endpoint_fields(self, state, guess):
        self.solve(state.distribution)
        return replace(
            state, fields=replace(state.fields, phi=state.distribution, apar=state.distribution)
        )


def initial():
    return DynamicState(
        time=0.0,
        step=0,
        distribution=jnp.asarray(1.0),
        fields=FieldState(
            phi=jnp.asarray(1.0),
            apar=jnp.asarray(1.0),
            bpar=jnp.asarray(0.0),
            epar=jnp.asarray(1.0),
        ),
    )


def test_ferk4_fourth_order_and_endpoint_reuse():
    errors = []
    for n in (20, 40, 80):
        runner = ScalarFerk4()
        plan = SimpleNamespace(dt=0.4 / n, execution=SimpleNamespace(axis="single"))
        state = initial()
        for step in range(n):
            before = runner.counts.copy()
            state = runner.step(plan, state).state
            if step >= 3:
                assert {k: runner.counts[k] - before[k] for k in before} == dict(
                    maxwell=1, ohm=1, rhs=4
                )
        errors.append(abs(float(state.distribution) - 1 / 0.6))
    assert errors[0] / errors[1] > 12
    assert errors[1] / errors[2] > 12


def test_changed_dt_and_restart_rebuild_history():
    runner = ScalarFerk4()
    plan = SimpleNamespace(dt=0.01, execution=SimpleNamespace(axis="single"))
    state = initial()
    for _ in range(5):
        state = runner.step(plan, state).state
    assert len(runner.history) == 4
    before = runner.counts.copy()
    plan.dt = 0.005
    result = runner.step(plan, state)
    assert len(runner.history) == 2
    assert runner.counts["maxwell"] - before["maxwell"] == 5
    fresh = ScalarFerk4().step(plan, state)
    np.testing.assert_allclose(result.state.distribution, fresh.state.distribution, rtol=1.0e-14)


def test_request_selects_ferk4_and_rejects_unsupported_solver(tmp_path):
    from genejax.workflows import RunRequest
    from test_run_workflow import _write_case

    params = _write_case(tmp_path, scheme="ferk4")
    request = RunRequest.from_paths(params, field_solver="hypre")
    assert request.run.time_loop.time_stepping_scheme == "ferk4"
    with pytest.raises(ValueError, match="ferk4 requires HYPRE"):
        RunRequest.from_paths(params, field_solver="direct")


def test_unprepared_ferk4_does_not_silently_run_rk4():
    from genejax.runtime import RuntimePlan
    from genejax.timestep.sectioned_runner import sectioned_rk4_runner_for_plan

    plan = RuntimePlan(static_model=None, dt=0.01, time_stepping_scheme="ferk4")
    with pytest.raises(ValueError, match="requires prepare_run"):
        sectioned_rk4_runner_for_plan(plan)
