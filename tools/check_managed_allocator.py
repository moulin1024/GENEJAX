"""Fail closed unless every local JAX GPU uses CUDA managed allocations."""
import ctypes
import json
import jax
import jax.numpy as jnp
import numpy as np

driver = ctypes.CDLL("libcuda.so.1")
get_attribute = driver.cuPointerGetAttribute
get_attribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
get_attribute.restype = ctypes.c_int
records = []
for device in jax.local_devices():
    with jax.default_device(device):
        x = jnp.arange(32, dtype=jnp.float64)
        y = jax.jit(lambda a: 2 * a + 1)(x)
        y.block_until_ready()
        managed = ctypes.c_uint()
        # CU_POINTER_ATTRIBUTE_IS_MANAGED = 8 in the CUDA driver API.
        status = get_attribute(ctypes.byref(managed), 8, y.unsafe_buffer_pointer())
        if status != 0 or managed.value != 1:
            raise RuntimeError(f"device {device}: managed pointer check failed: {status}, {managed.value}")
        np.testing.assert_array_equal(np.asarray(y), 2 * np.arange(32) + 1)
        records.append({"device": str(device), "managed": True, "memory": device.memory_stats()})
if not records or any(d.platform != "gpu" for d in jax.local_devices()):
    raise RuntimeError("GPU devices required")
print(json.dumps({"phase": "managed_allocator_verified", "devices": records}), flush=True)
