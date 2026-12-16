"""Field-sized host bridge to one global owner GPU; never transfers f."""
import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import multihost_utils

from genejax.model.policies import FieldDispatchPolicy


class FieldOwner:
    """Host-mediated gather/broadcast bridge delegating rank-2 field solves to one owner GPU."""

    def __init__(self, device, *, dispatch_policy: FieldDispatchPolicy | None = None):
        resolved = FieldDispatchPolicy.from_env() if dispatch_policy is None else dispatch_policy
        self.device = device
        self.primary = jax.process_index() == device.process_index
        self.packed = resolved.pack_field_bridge

    def gather_many(self, values):
        values = tuple(values)
        if not self.packed:
            return tuple(self.gather(x) for x in values)
        if not values or any(x.ndim != 2 or x.shape != values[0].shape
                             or x.dtype != values[0].dtype for x in values):
            raise ValueError("packed bridge requires matching rank-2 fields")
        # Concatenate only field-sized arrays; never a distribution. The
        # original phi partition is unchanged by concatenation in mesh rows.
        packed = self.gather(jnp.concatenate(values, axis=1))
        return tuple(np.split(packed, len(values), axis=1))

    def gather(self, value):
        if value.ndim != 2:
            raise ValueError("owner bridge accepts field-sized rank-2 arrays only")
        if isinstance(value, jax.Array) and not value.is_fully_addressable:
            return np.asarray(multihost_utils.process_allgather(value, tiled=True))
        return np.asarray(value)

    def call(self, fn, templates):
        if self.packed:
            return self._packed_call(fn, templates)
        error = None
        values = templates
        if self.primary:
            try:
                with jax.default_device(self.device):
                    values = tuple(np.asarray(x) for x in fn())
            except Exception as exc:
                error = exc
        ok = multihost_utils.broadcast_one_to_all(
            np.asarray(error is None, dtype=np.int32), is_source=self.primary)
        if not bool(ok):
            raise RuntimeError("field solve failed on the owner process") from error
        return multihost_utils.broadcast_one_to_all(values, is_source=self.primary)

    def _packed_call(self, fn, templates):
        templates = tuple(np.asarray(x) for x in templates)
        error = None
        size = sum(x.nbytes for x in templates)
        payload = np.zeros(8 + ((size + 7) // 8) * 8, dtype=np.uint8)
        if self.primary:
            try:
                with jax.default_device(self.device):
                    values = tuple(np.asarray(x) for x in fn())
                if len(values) != len(templates) or any(
                    x.shape != t.shape or x.dtype != t.dtype for x, t in zip(values, templates, strict=True)):
                    raise ValueError("owner field result does not match templates")
                offset = 8
                for value in values:
                    size = value.nbytes
                    payload[offset:offset + size] = np.ascontiguousarray(value).view(np.uint8).reshape(-1)
                    offset += size
                payload[0] = 1
            except Exception as exc:
                error = exc
        # Status travels in the same broadcast as the field payload. Bytes
        # preserve mixed diagnostic dtypes and exact floating-point bit patterns.
        # A byte reduction promotes to uint64 under x64 JAX, inflating traffic
        # eightfold. Transport aligned uint64 words instead. Only the owner
        # contributes nonzero words, so integer summation preserves every bit.
        payload = np.asarray(multihost_utils.broadcast_one_to_all(
            payload.view(np.uint64), is_source=self.primary), dtype=np.uint64).view(np.uint8)
        if payload[0] != 1:
            raise RuntimeError("field solve failed on the owner process") from error
        values, offset = [], 8
        for template in templates:
            size = template.nbytes
            values.append(payload[offset:offset + size].view(template.dtype).reshape(template.shape))
            offset += size
        return tuple(values)
