from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("jax")

from genejax.backend import jax_collectives  # noqa: E402
from genejax.backend.jax_collectives import (  # noqa: E402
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
    sent = []
    incoming = iter(((np.array([2.]), np.array([20.])), (np.array([1.]), np.array([21.]))))

    def exchange(first, last, *, process_count):
        sent.append((np.asarray(first).item(), np.asarray(last).item()))
        return next(incoming)

    monkeypatch.setattr(jax_collectives, "_exchange_neighbor_slabs", exchange)
    result = jax_process_halo_axis_array(
        np.asarray([10.0, 11.0, 12.0]), axis_index=0,
        process_index=1, process_count=3, width=2,
    )
    np.testing.assert_array_equal(result, [1., 2., 10., 11., 12., 20., 21.])
    assert sent == [(10., 12.), (11., 11.)]


def test_halo_single_process_and_thin_shard(monkeypatch):
    for boundary, expected in (("periodic", [7., 7., 7., 7., 7.]), ("none", [0., 0., 7., 0., 0.])):
        result = jax_process_halo_axis_array(
            np.array([7.]), axis_index=0, process_index=0, process_count=1,
            width=2, boundary=boundary,
        )
        np.testing.assert_array_equal(result, expected)
    incoming = iter(((np.array([5.]), np.array([9.])), (np.array([3.]), np.array([11.]))))
    sent = []

    def exchange(first, last, *, process_count):
        sent.append((np.asarray(first).item(), np.asarray(last).item()))
        return next(incoming)

    monkeypatch.setattr(jax_collectives, "_exchange_neighbor_slabs", exchange)
    result = jax_process_halo_axis_array(
        np.array([7.]), axis_index=0, process_index=1, process_count=3,
        width=2, boundary="periodic",
    )
    np.testing.assert_array_equal(result, [3., 5., 7., 9., 11.])
    assert sent == [(7., 7.), (9., 5.)]
