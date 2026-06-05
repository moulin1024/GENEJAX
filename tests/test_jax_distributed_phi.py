from types import SimpleNamespace

import pytest

import genejax.jax.integrator as integrator
import genejax.jax.operators as operators
from genejax.jax.distributed import addressable_phi_shards, validate_phi_sharding_ready
from genejax.jax.operators import static_rhs_phi_sharded_spmd
from genejax.jax.types import JaxFieldInputs
from genejax.jax.types import JaxState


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
