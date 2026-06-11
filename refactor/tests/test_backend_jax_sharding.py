from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from genejax_refactor.backend.jax_sharding import (  # noqa: E402
    available_jax_device_count,
    build_single_axis_jax_sharding,
    materialize_jax_array,
    shard_host_array,
)


def test_jax_single_axis_sharding_materializes_host_array() -> None:
    if available_jax_device_count() < 2:
        pytest.skip("JAX exposes fewer than 2 devices")
    array = np.arange(8, dtype=np.float64).reshape(4, 2)

    sharded = shard_host_array(array, ("phi", "mesh"), axis="phi", parts=2)

    np.testing.assert_array_equal(materialize_jax_array(sharded), array)


def test_jax_single_axis_sharding_rejects_missing_axis() -> None:
    if available_jax_device_count() < 1:
        pytest.skip("JAX exposes no devices")

    with pytest.raises(ValueError, match="not present"):
        build_single_axis_jax_sharding(("phi", "mesh"), axis="species", parts=1)


def test_jax_single_axis_sharding_rejects_insufficient_devices() -> None:
    parts = available_jax_device_count() + 1

    with pytest.raises(ValueError, match="required"):
        build_single_axis_jax_sharding(("phi",), axis="phi", parts=parts)
