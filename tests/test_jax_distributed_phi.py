from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

import genejax.jax.integrator as integrator
import genejax.jax.operators as operators
from genejax.jax.distributed import addressable_phi_shards, validate_phi_sharding_ready
from genejax.jax.operators import static_rhs_phi_sharded_spmd
from genejax.jax.types import JaxFieldInputs, JaxSolveDiagnostics, JaxState


class _Shard:
    def __init__(self, index):
        self.index = index


class _Array:
    shape = (8, 2, 5, 3, 4)
    addressable_shards = (
        _Shard((slice(4, 8), slice(None), slice(None), slice(None), slice(None))),
        _Shard((slice(0, 4), slice(None), slice(None), slice(None), slice(None))),
        _Shard((slice(0, 4), slice(None), slice(None), slice(None), slice(None))),
    )


class _Shape:
    def __init__(self, shape, ndim=None):
        self.shape = shape
        self.ndim = len(shape) if ndim is None else ndim


class _Mesh:
    shape = {"phi": 4}


class _SinglePhiMesh:
    shape = {"phi": 1}


_SOLVER = SimpleNamespace(field_solver="jax_direct", ohms_law_backend="jax_direct")


def test_addressable_phi_shards_deduplicates_and_sorts_ranges():
    shards = addressable_phi_shards(_Array())

    assert [(item.start, item.stop, item.local_size) for item in shards] == [
        (0, 4, 4),
        (4, 8, 4),
    ]
    assert shards[0].window_indices == (6, 7, 0, 1, 2, 3, 4, 5)
    assert shards[1].window_indices == (2, 3, 4, 5, 6, 7, 0, 1)


def test_validate_phi_sharding_ready_accepts_divisible_phi_only_state():
    state = JaxState(
        time=0.0,
        step_index=0,
        phi=_Shape((8, 5)),
        apar=_Shape((8, 5)),
        bpar=_Shape((8, 5)),
        f=_Shape((8, 2, 5, 3, 4)),
    )

    validate_phi_sharding_ready(state, phi_partitions=4)


def test_validate_phi_sharding_ready_rejects_nondivisible_phi_partitions():
    state = JaxState(
        time=0.0,
        step_index=0,
        phi=_Shape((8, 5)),
        apar=_Shape((8, 5)),
        bpar=_Shape((8, 5)),
        f=_Shape((8, 2, 5, 3, 4)),
    )

    with pytest.raises(ValueError, match="requires n_phi divisible"):
        validate_phi_sharding_ready(state, phi_partitions=3)


def test_validate_phi_sharding_ready_rejects_field_mesh_mismatch():
    state = JaxState(
        time=0.0,
        step_index=0,
        phi=_Shape((8, 6)),
        apar=_Shape((8, 6)),
        bpar=_Shape((8, 6)),
        f=_Shape((8, 2, 5, 3, 4)),
    )

    with pytest.raises(ValueError, match="does not match"):
        validate_phi_sharding_ready(state, phi_partitions=4)


def test_static_rhs_phi_sharded_spmd_rejects_too_small_local_phi_before_compile():
    f = _Shape((4, 2, 5, 3, 4))
    field = _Shape((4, 5))

    with pytest.raises(ValueError, match="at least 2 local phi planes"):
        static_rhs_phi_sharded_spmd(f, field, field, field, static=None, mesh=_Mesh())


def test_static_rhs_phi_sharded_spmd_uses_full_rhs_for_single_phi_partition(monkeypatch):
    calls = []

    def fake_static_rhs(f, phi, apar, bpar, static, *, dfdvp=None, hyp_vp=None):
        calls.append((f, phi, apar, bpar, static, dfdvp, hyp_vp))
        return "rhs"

    monkeypatch.setattr(operators, "static_rhs", fake_static_rhs)
    f = _Shape((1, 2, 5, 3, 4))
    field = _Shape((1, 5))

    out = static_rhs_phi_sharded_spmd(f, field, field, field, static="static", mesh=_SinglePhiMesh())

    assert out == "rhs"
    assert calls == [(f, field, field, field, "static", None, None)]


def test_static_rhs_phi_sharded_spmd_compresses_fields_before_sharded_path(monkeypatch):
    calls = []

    def fake_field_state_to_compressed(value, static):
        calls.append((value, static))
        return value

    monkeypatch.setattr(operators, "_field_state_to_compressed", fake_field_state_to_compressed)
    f = _Shape((5, 2, 7, 3, 4))
    field = _Shape((5, 3, 4))

    with pytest.raises(ValueError, match="requires n_phi divisible"):
        static_rhs_phi_sharded_spmd(f, field, field, field, static="static", mesh=_Mesh())

    assert calls == [(field, "static"), (field, "static"), (field, "static")]


def test_rk4_phi_sharded_spmd_uses_regular_step_for_single_phi_partition(monkeypatch):
    calls = []

    def fake_rk4_step(state, static, solver_state):
        calls.append((state, static, solver_state))
        return "next", "diag"

    monkeypatch.setattr(integrator, "rk4_step", fake_rk4_step)

    out = integrator.rk4_step_phi_sharded_spmd("state", "static", _SinglePhiMesh(), solver_state=_SOLVER)

    assert out == ("next", "diag")
    assert calls == [("state", "static", _SOLVER)]


def test_stage_fused_phi_runner_uses_regular_runner_for_single_phi_partition(monkeypatch):
    calls = []

    def fake_make_stage_fused_runner(static, *, solver_state, block_between_stages, split_accumulate):
        calls.append((static, solver_state, block_between_stages, split_accumulate))
        return "runner"

    monkeypatch.setattr(integrator, "make_stage_fused_runner", fake_make_stage_fused_runner)

    runner = integrator.make_stage_fused_phi_sharded_runner(
        "static",
        _SinglePhiMesh(),
        solver_state=_SOLVER,
        block_between_stages=True,
        split_accumulate=True,
        collect_diagnostics=False,
    )

    assert runner == "runner"
    assert calls == [("static", _SOLVER, True, True)]


def test_phi_sharded_field_solve_uses_regular_solve_for_single_phi_partition(monkeypatch):
    calls = []
    inputs = JaxFieldInputs(co_qn="co", b_qn="bq", b_amps_law="ba", b_bpar="bb")

    def fake_solve_fields(state, static, field_inputs, solver_state, *, initial_guess=None):
        calls.append((state, static, field_inputs, solver_state, initial_guess))
        return "phi", "apar", "bpar", "info"

    monkeypatch.setattr(integrator, "_solve_fields", fake_solve_fields)

    out = integrator._solve_fields_phi_sharded_spmd(
        "state",
        "static",
        inputs,
        "solver",
        _SinglePhiMesh(),
        initial_guess="guess",
        collect_diagnostics=False,
    )

    assert out == ("phi", "apar", "bpar", "info")
    assert calls == [("state", "static", inputs, "solver", "guess")]


def test_runtime_field_solve_equation_split_broadcasts_two_equations(monkeypatch):
    if len(jax.devices()) < 2:
        pytest.skip("requires at least two JAX devices")

    devices = np.asarray(jax.devices()[:2]).reshape((1, 2, 1, 1))
    mesh = Mesh(devices, ("phi", "sp", "vp", "mu"))
    field_sharding = NamedSharding(mesh, P("phi", None))
    field_shape = (4, 3)
    co_qn = jax.device_put(jnp.ones(field_shape), field_sharding)
    b_qn = jax.device_put(jnp.arange(12.0).reshape(field_shape), field_sharding)
    b_amps_law = jax.device_put(jnp.arange(12.0).reshape(field_shape) + 100.0, field_sharding)
    b_bpar = jax.device_put(jnp.arange(12.0).reshape(field_shape) + 200.0, field_sharding)
    zeros = jax.device_put(jnp.zeros(field_shape), field_sharding)
    state = JaxState(
        time=jnp.asarray(0.0),
        step_index=jnp.asarray(0),
        phi=zeros,
        apar=zeros,
        bpar=zeros,
        f=jnp.zeros((1,)),
    )
    static = SimpleNamespace(config=SimpleNamespace(with_bpar=True))
    solver = SimpleNamespace(
        field_solver="jax_direct",
        ohms_law_backend="jax_direct",
        field_solve_distribution="equation_split",
    )

    def fake_solve_field_equation(field_inputs, static, solver_state, *, equation, x0, manual_axis_names=()):
        del static, solver_state, x0, manual_axis_names
        if equation == "quasineutrality":
            return (
                field_inputs.b_qn + 10.0,
                JaxSolveDiagnostics(
                    max_residual_norm=jnp.asarray(1.0),
                    max_relative_residual=jnp.asarray(0.1),
                    iterations=jnp.asarray(3, dtype=jnp.int32),
                ),
            )
        if equation == "ampere":
            return (
                field_inputs.b_amps_law + 20.0,
                JaxSolveDiagnostics(
                    max_residual_norm=jnp.asarray(2.0),
                    max_relative_residual=jnp.asarray(0.2),
                    iterations=jnp.asarray(5, dtype=jnp.int32),
                ),
            )
        raise AssertionError(equation)

    monkeypatch.setattr(integrator, "_solve_field_equation", fake_solve_field_equation)

    phi, apar, bpar, info = integrator._solve_fields_phi_sharded_spmd(
        state,
        static,
        JaxFieldInputs(co_qn=co_qn, b_qn=b_qn, b_amps_law=b_amps_law, b_bpar=b_bpar),
        solver,
        mesh,
    )

    np.testing.assert_allclose(np.asarray(phi), np.asarray(b_qn + 10.0))
    np.testing.assert_allclose(np.asarray(apar), np.asarray(b_amps_law + 20.0))
    np.testing.assert_allclose(np.asarray(bpar), np.asarray(b_bpar))
    assert float(info.max_residual_norm) == pytest.approx(2.0)
    assert float(info.max_relative_residual) == pytest.approx(0.2)
    assert int(info.iterations) == 5


def test_phi_sharded_ohm_solve_uses_regular_solve_for_single_phi_partition(monkeypatch):
    calls = []

    def fake_solve_ohms(state, static, lambda_ohm, b_ohm, solver_state, *, initial_guess=None):
        calls.append((state, static, lambda_ohm, b_ohm, solver_state, initial_guess))
        return "epar", "info"

    monkeypatch.setattr(integrator, "_solve_ohms", fake_solve_ohms)

    out = integrator._solve_ohms_phi_sharded_spmd(
        "state",
        "static",
        "lambda",
        "b",
        "solver",
        _SinglePhiMesh(),
        initial_guess="guess",
        collect_diagnostics=False,
    )

    assert out == ("epar", "info")
    assert calls == [("state", "static", "lambda", "b", "solver", "guess")]
