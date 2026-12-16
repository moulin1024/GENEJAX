"""FERK4 field extrapolation, schedule, and nonlinear temporal order."""

from dataclasses import replace
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from genejax.backend.jax.stage_bundle import (
    ENDPOINT_WEIGHTS,
    HALF_STEP_WEIGHTS,
    predict_field_pair,
    predict_fields,
)
from genejax.field_solver.stage import FieldSolveDiagnostics
from genejax.state import DynamicState, FieldState
from genejax.timestep.integrators import FERK4Integrator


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
    history = [
        FieldState(**{name: jnp.asarray(rng.normal(size=(4, 7))) for name in names})
        for _ in range(4)
    ]
    for actual, weights in zip(predict_field_pair(history), (HALF_STEP_WEIGHTS, ENDPOINT_WEIGHTS)):
        expected = predict_fields(history, weights)
        for name in names:
            np.testing.assert_allclose(getattr(actual, name), getattr(expected, name), rtol=1e-14, atol=1e-14)
    ds = jnp.asarray([[0.5, 0.01, 7], [1.5, 0.03, 9]])
    np.testing.assert_array_equal(_unpack_maxwell_diagnostics(ds), ds)
    np.testing.assert_array_equal(_unpack_ohm_diagnostics(ds[0]), ds[0])


class _ScalarFerk4Bundle:
    """Nonlinear solved field E(u)=u, RHS=u*E, exact u=1/(1-t)."""

    def __init__(self):
        self.counts = dict(maxwell=0, ohm=0, rhs=0)
        self.source_bpar_mode = False

    def log_for(self, distribution):
        return 1.0

    def place_fields(self, fields):
        return fields

    def source_bpar(self, distribution, fields):
        return fields

    def _rhs(self, u, args):
        self.counts["rhs"] += 1
        phi, apar, _bpar, epar, _log = args
        return u * (phi + apar + epar) / 3.0

    def solve_maxwell(self, u, fields):
        self.counts["maxwell"] += 1
        return FieldState(phi=u, apar=u, bpar=u * 0.0, epar=fields.epar), FieldSolveDiagnostics(None, None)

    def solve_ohm(self, u, fields, log, *, retain_endpoint_rhs=False):
        self.counts["ohm"] += 1
        out = replace(fields, epar=u)
        retained = self._rhs(u, (out.phi, out.apar, out.bpar, out.epar, log)) if retain_endpoint_rhs else None
        return out, None, retained

    def rk4_first(self, original, args, w, s):
        k = self._rhs(original, args)
        return original + w * k, original + s * k

    def rk4_cached_first(self, original, cached, w, s):
        return original + w * cached, original + s * cached

    def rk4_advance(self, original, acc, stage, args, w, s):
        k = self._rhs(stage, args)
        return acc + w * k, original + s * k

    def rk4_final(self, stage, acc, args, w):
        return acc + w * self._rhs(stage, args)

    def synchronize(self, values):
        pass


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
        bundle = _ScalarFerk4Bundle()
        runner = FERK4Integrator(bundle, cache_endpoint_rhs=True, predict_fields_fn=predict_fields)
        plan = SimpleNamespace(dt=0.4 / n, execution=SimpleNamespace(axis="single"))
        state = initial()
        for step in range(n):
            before = bundle.counts.copy()
            state = runner.step(plan, state).state
            if step >= 3:
                assert {k: bundle.counts[k] - before[k] for k in before} == dict(
                    maxwell=1, ohm=1, rhs=4
                )
        errors.append(abs(float(state.distribution) - 1 / 0.6))
    assert errors[0] / errors[1] > 12
    assert errors[1] / errors[2] > 12


def test_changed_dt_and_restart_rebuild_history():
    bundle = _ScalarFerk4Bundle()
    runner = FERK4Integrator(bundle, cache_endpoint_rhs=True, predict_fields_fn=predict_fields)
    plan = SimpleNamespace(dt=0.01, execution=SimpleNamespace(axis="single"))
    state = initial()
    for _ in range(5):
        state = runner.step(plan, state).state
    assert len(runner.history) == 4
    before = bundle.counts.copy()
    plan.dt = 0.005
    result = runner.step(plan, state)
    assert len(runner.history) == 2
    assert bundle.counts["maxwell"] - before["maxwell"] == 5
    fresh = FERK4Integrator(_ScalarFerk4Bundle(), cache_endpoint_rhs=True, predict_fields_fn=predict_fields).step(
        plan, state
    )
    np.testing.assert_allclose(result.state.distribution, fresh.state.distribution, rtol=1.0e-14)


def test_request_selects_ferk4_and_rejects_unsupported_solver(tmp_path):
    from genejax.workflows import RunRequest
    from test_run_workflow import _write_case

    params = _write_case(tmp_path, scheme="ferk4")
    request = RunRequest.from_paths(params, field_solver="hypre")
    assert request.run.time_loop.time_stepping_scheme == "ferk4"
    with pytest.raises(ValueError, match="ferk4"):
        RunRequest.from_paths(params, field_solver="direct")
