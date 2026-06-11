from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("jax")

from genejax_refactor.backend import jax_collectives  # noqa: E402
from genejax_refactor.backend.jax_collectives import (  # noqa: E402
    jax_broadcast_from_primary,
    jax_process_all_gather_axis_array,
    jax_process_halo_axis_array,
    jax_process_reduce_sum,
)


def test_jax_process_all_gather_axis_array_single_process_fallback() -> None:
    array = np.arange(12, dtype=np.float64).reshape(3, 4)

    gathered = jax_process_all_gather_axis_array(array, axis_index=0, process_count=1)

    np.testing.assert_array_equal(np.asarray(gathered), array)


def test_jax_process_reduce_sum_single_process_fallback() -> None:
    array = np.arange(6, dtype=np.float64).reshape(2, 3)

    reduced = jax_process_reduce_sum(array, process_count=1)

    np.testing.assert_array_equal(np.asarray(reduced), array)


def test_jax_broadcast_from_primary_single_process_fallback() -> None:
    array = np.arange(5, dtype=np.float64)

    broadcast = jax_broadcast_from_primary(array, process_count=1)

    np.testing.assert_array_equal(np.asarray(broadcast), array)


def test_jax_process_all_gather_axis_array_accepts_leading_process_axis(monkeypatch) -> None:
    gathered = np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4)
    monkeypatch.setattr(jax_collectives, "_process_allgather", lambda array, *, tiled: gathered)

    result = jax_process_all_gather_axis_array(np.zeros((3, 4)), axis_index=0, process_count=2)

    np.testing.assert_array_equal(np.asarray(result), gathered.reshape(6, 4))


def test_jax_process_reduce_sum_accepts_leading_process_axis(monkeypatch) -> None:
    gathered = np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4)
    monkeypatch.setattr(jax_collectives, "_process_allgather", lambda array, *, tiled: gathered)

    result = jax_process_reduce_sum(np.zeros((3, 4)), process_count=2)

    np.testing.assert_array_equal(np.asarray(result), gathered.sum(axis=0))


def test_jax_process_all_gather_axis_array_trims_padded_uneven_shards(monkeypatch) -> None:
    gathered = np.asarray(
        [
            [[1.0, 2.0], [3.0, 4.0]],
            [[5.0, 6.0], [0.0, 0.0]],
        ]
    )
    monkeypatch.setattr(jax_collectives, "_process_allgather", lambda array, *, tiled: gathered)

    result = jax_process_all_gather_axis_array(
        np.ones((1, 2)),
        axis_index=0,
        process_count=2,
        global_axis_size=3,
    )

    np.testing.assert_array_equal(
        np.asarray(result),
        np.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
    )


def test_jax_process_halo_axis_array_exchanges_boundary_slabs(monkeypatch) -> None:
    gathered = iter(
        (
            np.asarray([[0.0, 1.0], [10.0, 11.0], [20.0, 21.0]]),
            np.asarray([[1.0, 2.0], [11.0, 12.0], [21.0, 22.0]]),
        )
    )
    monkeypatch.setattr(jax_collectives, "_process_allgather", lambda array, *, tiled: next(gathered))

    result = jax_process_halo_axis_array(
        np.asarray([10.0, 11.0, 12.0]),
        axis_index=0,
        process_index=1,
        process_count=3,
        width=2,
    )

    np.testing.assert_array_equal(np.asarray(result), np.asarray([1.0, 2.0, 10.0, 11.0, 12.0, 20.0, 21.0]))
