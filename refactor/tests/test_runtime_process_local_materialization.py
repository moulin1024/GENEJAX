from __future__ import annotations

import numpy as np
import pytest

from genejax_refactor.runtime.materialization import (
    halo_visible_distribution_for_axis,
    local_state_for_process,
    materialize_global_state_from_process_outputs,
    process_local_context,
)
from genejax_refactor.state import DynamicState, FieldState


@pytest.mark.parametrize("axis", ["phi", "v_parallel", "mu", "species"])
@pytest.mark.parametrize("axis_size", [4, 5])
def test_process_local_state_roundtrip_single_process(axis: str, axis_size: int) -> None:
    axis_sizes = {
        "phi": axis_size if axis == "phi" else 4,
        "species": axis_size if axis == "species" else 2,
        "mesh": 5,
        "v_parallel": axis_size if axis == "v_parallel" else 3,
        "mu": axis_size if axis == "mu" else 2,
    }
    distribution = np.arange(
        axis_sizes["phi"]
        * axis_sizes["species"]
        * axis_sizes["mesh"]
        * axis_sizes["v_parallel"]
        * axis_sizes["mu"],
        dtype=np.float64,
    ).reshape(
        axis_sizes["phi"],
        axis_sizes["species"],
        axis_sizes["mesh"],
        axis_sizes["v_parallel"],
        axis_sizes["mu"],
    )
    fields = FieldState(
        phi=np.ones((axis_sizes["phi"], axis_sizes["mesh"])),
        apar=np.ones((axis_sizes["phi"], axis_sizes["mesh"])) * 2.0,
    )
    state = DynamicState(time=0.0, step=0, distribution=distribution, fields=fields)
    context = process_local_context(
        axis_sizes,
        axis=axis,
        process_index=0,
        process_count=1,
        primary_writer=True,
    )

    local_state = local_state_for_process(state, axis=axis, context=context)
    materialized = materialize_global_state_from_process_outputs(local_state, axis=axis, context=context)

    np.testing.assert_array_equal(local_state.distribution, distribution)
    np.testing.assert_array_equal(materialized.distribution, distribution)
    assert dict(local_state.sharding_layout.metadata)["storage"] == "process_local"
    assert dict(materialized.sharding_layout.metadata)["storage"] == "global_primary_materialized"


@pytest.mark.parametrize("axis", ["v_parallel", "mu"])
def test_velocity_axis_halo_view_matches_global_slice(axis: str) -> None:
    axis_sizes = {
        "phi": 2,
        "species": 2,
        "mesh": 3,
        "v_parallel": 5,
        "mu": 6,
    }
    distribution = np.arange(2 * 2 * 3 * 5 * 6, dtype=np.float64).reshape(2, 2, 3, 5, 6)
    state = DynamicState(time=0.0, step=0, distribution=distribution)
    context = process_local_context(
        axis_sizes,
        axis=axis,
        process_index=1,
        process_count=2,
        primary_writer=False,
    )
    local_state = local_state_for_process(state, axis=axis, context=context)
    halo = halo_visible_distribution_for_axis(
        local_state,
        axis=axis,
        width=1,
        global_distribution=distribution,
    )
    partition = context.local_layout.axis(axis)
    slices = [slice(None)] * distribution.ndim
    axis_index = 3 if axis == "v_parallel" else 4
    slices[axis_index] = slice(partition.halo_start, partition.halo_end)

    np.testing.assert_array_equal(halo, distribution[tuple(slices)])
