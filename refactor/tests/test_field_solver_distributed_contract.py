from __future__ import annotations

import numpy as np
import pytest

from genejax_refactor.field_solver.distributed import (
    compute_local_maxwell_source,
    distributed_solver_not_implemented,
    owner_broadcast_field_inputs,
    reduce_maxwell_sources,
    slice_field_source_arrays_for_layout,
    source_reduce_field_inputs,
)
from genejax_refactor.field_solver.inputs import (
    MaxwellFieldInputs,
    OhmInputs,
    build_maxwell_field_inputs,
)
from genejax_refactor.runtime.materialization import local_rank_layouts, split_state_by_axis
from genejax_refactor.state import DynamicState


def test_owner_broadcast_field_inputs_contract() -> None:
    maxwell = _maxwell_inputs()
    ohm = OhmInputs(lambda_ohm=np.ones((2, 3)), b_ohm=np.ones((2, 3)) * 2.0)

    inputs = owner_broadcast_field_inputs(maxwell, ohm=ohm, axis="phi")

    assert inputs.mode == "owner_broadcast"
    assert inputs.maxwell is maxwell
    assert inputs.ohm is ohm
    assert inputs.axis == "phi"
    assert inputs.source_storage == "global"


def test_source_reduce_field_inputs_contract() -> None:
    maxwell = _maxwell_inputs()

    inputs = source_reduce_field_inputs(maxwell, axis="mesh")

    assert inputs.mode == "source_reduce"
    assert inputs.maxwell is maxwell
    assert inputs.ohm is None
    assert inputs.axis == "mesh"
    assert inputs.source_storage == "reduced"


def test_distributed_solver_slot_fails_explicitly() -> None:
    with pytest.raises(NotImplementedError, match="distributed field solver"):
        distributed_solver_not_implemented()


def test_reduce_maxwell_sources_uses_backend_reducer() -> None:
    maxwell = _maxwell_inputs()

    reduced = reduce_maxwell_sources(maxwell, reducer=lambda value: value + 1.0)

    np.testing.assert_array_equal(reduced.co_qn, maxwell.co_qn + 1.0)
    np.testing.assert_array_equal(reduced.b_qn, maxwell.b_qn + 1.0)
    np.testing.assert_array_equal(reduced.b_amps_law, maxwell.b_amps_law + 1.0)
    np.testing.assert_array_equal(reduced.b_bpar, maxwell.b_bpar + 1.0)


def test_compute_local_maxwell_source_delegates_to_builder() -> None:
    distribution = np.ones((2, 1, 3, 2, 2), dtype=np.float64)
    arrays = {
        "jacobian": np.ones(3),
        "abs_b": np.ones(3),
        "curl_normb_y": np.zeros(3),
        "is_compute": np.ones(3),
        "charge": np.ones(1),
        "prefac_co_qn": np.ones(1),
        "prefac_b_amp": np.ones(1),
        "prefac_b_bpar": np.ones(1),
        "prefac_bps": np.zeros(1),
        "vp": np.asarray([0.0, 1.0]),
        "mu": np.asarray([0.5, 1.5]),
        "vp_weights": np.ones(2),
        "mu_weights": np.ones(2),
    }

    source = compute_local_maxwell_source(distribution, arrays)

    assert source.co_qn.shape == (2, 3)
    assert source.b_qn.shape == (2, 3)
    assert source.b_amps_law.shape == (2, 3)
    assert source.b_bpar.shape == (2, 3)


@pytest.mark.parametrize("axis", ["v_parallel", "mu", "species"])
def test_source_reduced_maxwell_inputs_equal_full_builder(axis: str) -> None:
    distribution = np.arange(2 * 2 * 3 * 4 * 5, dtype=np.float64).reshape(2, 2, 3, 4, 5) / 100.0
    arrays = _source_arrays()
    full = build_maxwell_field_inputs(distribution, arrays)
    axis_sizes = {
        "phi": 2,
        "species": 2,
        "mesh": 3,
        "v_parallel": 4,
        "mu": 5,
    }
    state = DynamicState(time=0.0, step=0, distribution=distribution)
    rank_states = split_state_by_axis(
        state,
        local_rank_layouts(axis_sizes, axis=axis, parts=2),
        axis=axis,
    )
    reduced = None
    for rank_state in rank_states:
        local_arrays = slice_field_source_arrays_for_layout(
            arrays,
            rank_state.sharding_layout,
            axis=axis,
        )
        local = compute_local_maxwell_source(rank_state.distribution, local_arrays)
        reduced = local if reduced is None else _add_maxwell(reduced, local)

    np.testing.assert_allclose(reduced.co_qn, full.co_qn, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(reduced.b_qn, full.b_qn, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(reduced.b_amps_law, full.b_amps_law, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(reduced.b_bpar, full.b_bpar, rtol=1.0e-12, atol=1.0e-12)


def _maxwell_inputs() -> MaxwellFieldInputs:
    array = np.ones((2, 3), dtype=np.float64)
    return MaxwellFieldInputs(
        co_qn=array,
        b_qn=array * 2.0,
        b_amps_law=array * 3.0,
        b_bpar=array * 4.0,
    )


def _add_maxwell(left: MaxwellFieldInputs, right: MaxwellFieldInputs) -> MaxwellFieldInputs:
    return MaxwellFieldInputs(
        co_qn=left.co_qn + right.co_qn,
        b_qn=left.b_qn + right.b_qn,
        b_amps_law=left.b_amps_law + right.b_amps_law,
        b_bpar=left.b_bpar + right.b_bpar,
    )


def _source_arrays() -> dict[str, np.ndarray]:
    return {
        "jacobian": np.asarray([1.0, 2.0, 3.0]),
        "abs_b": np.asarray([2.0, 3.0, 4.0]),
        "curl_normb_y": np.asarray([0.1, 0.2, 0.3]),
        "is_compute": np.ones(3),
        "charge": np.asarray([1.0, -1.0]),
        "prefac_co_qn": np.asarray([0.5, 0.75]),
        "prefac_b_amp": np.asarray([0.25, 0.4]),
        "prefac_b_bpar": np.asarray([0.2, 0.3]),
        "prefac_bps": np.asarray([0.05, 0.07]),
        "vp": np.linspace(-1.0, 1.0, 4),
        "mu": np.linspace(0.2, 1.0, 5),
        "vp_weights": np.asarray([0.4, 0.6, 0.6, 0.4]),
        "mu_weights": np.asarray([0.2, 0.3, 0.4, 0.3, 0.2]),
    }
