import jax
import jax.numpy as jnp
import numpy as np
import pytest
from genejax.backend.jax.field_owner import FieldOwner
from genejax.backend.jax import field_owner


def bridge(monkeypatch):
    monkeypatch.setenv("GENEJAX_PACK_FIELD_BRIDGE", "1")
    owner = FieldOwner(jax.devices()[0])
    calls = []
    def broadcast(value, *, is_source):
        assert is_source
        calls.append(np.asarray(value).copy())
        return np.asarray(value, dtype=np.uint64)
    monkeypatch.setattr(field_owner.multihost_utils, "broadcast_one_to_all", broadcast)
    return owner, calls


def test_packed_owner_preserves_bits_and_uses_one_broadcast(monkeypatch):
    owner, calls = bridge(monkeypatch)
    values = (np.asarray([[1., -0.], [np.inf, -3.]], dtype=np.float64),
              np.asarray(7, dtype=np.int64), np.asarray([1.25], dtype=np.float32))
    out = owner.call(lambda: values, tuple(np.zeros_like(x) for x in values))
    assert len(calls) == 1
    for actual, expected in zip(out, values):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        assert actual.tobytes() == expected.tobytes()


def test_packed_owner_propagates_failure_in_same_broadcast(monkeypatch):
    owner, calls = bridge(monkeypatch)
    def fail():
        raise ValueError("solver failure")
    with pytest.raises(RuntimeError, match="owner process") as exc:
        owner.call(fail, (np.zeros((2, 3)),))
    assert isinstance(exc.value.__cause__, ValueError)
    assert len(calls) == 1 and calls[0][0] == 0


def test_packed_gather_accepts_only_matching_fields(monkeypatch):
    owner, _ = bridge(monkeypatch)
    values = (jnp.arange(6.).reshape(2, 3), jnp.ones((2, 3)))
    for actual, expected in zip(owner.gather_many(values), values):
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="rank-2"):
        owner.gather_many((jnp.zeros((2, 2, 3, 4, 5)),))
