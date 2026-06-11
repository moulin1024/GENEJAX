from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("jax")

from genejax_refactor.backend.jax_collectives import (  # noqa: E402
    jax_broadcast_from_primary,
    jax_process_all_gather_axis_array,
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
