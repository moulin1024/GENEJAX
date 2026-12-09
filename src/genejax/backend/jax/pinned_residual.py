"""Reusable CUDA-owned host tiles, never external writes to JAX-owned buffers.

Copies are synchronous by default; asynchronous stores retain the GPU source
until explicit completion. A logical tile is consumed before its physical slot
may be overwritten; slots persist between timesteps.
Each process owns only its addressable GPU shards and their local pinned slots.
Global shapes/sharding are metadata; residual transfers never cross hosts.
"""
import ctypes as ct

import jax
import numpy as np

from genejax.model.policies import MemoryPolicy


class PinnedTile:
    def __init__(self, pool, slot, shape, dtype, sharding, pending_source=None):
        self.pool, self.slot = pool, slot
        self.shape, self.dtype, self.sharding = shape, dtype, sharding
        self._deleted = False
        self._pending_source = pending_source

    def _check(self):
        if self._deleted or self.pool.closed:
            raise RuntimeError("host residual tile has been consumed")

    def block_until_ready(self):
        self._check()
        if self._pending_source is not None:
            for device, _, _ in self.slot['buffers']:
                self.pool._device(device)
                self.pool._call('cudaStreamSynchronize', self.pool.streams[device])
            self._pending_source.delete()
            self._pending_source = None
        return self

    def is_deleted(self):
        return self._deleted

    def delete(self):
        if not self._deleted:
            self.block_until_ready()
            self._deleted = True
            self.slot['used'] = False

    def __del__(self):
        self.delete()

    def to_device(self, sharding, wait=True):
        self.block_until_ready()
        if sharding != self.sharding:
            raise ValueError("residual ownership sharding changed")
        arrays = []
        for device, pointer, shape in self.slot['buffers']:
            size = int(np.prod(shape)) * self.dtype.itemsize
            raw = (ct.c_ubyte * size).from_address(pointer.value)
            view = np.ctypeslib.as_array(raw).view(self.dtype).reshape(shape)
            view.flags.writeable = False
            arrays.append(jax.device_put(view, device))
        # A caller using wait=False must retain this live handle and wait on
        # the returned array before releasing/reusing its physical host slot.
        if wait:
            jax.block_until_ready(arrays)
        return jax.make_array_from_single_device_arrays(self.shape, sharding, arrays)


class PinnedResidualPool:
    def __init__(self, *, limit_gb: int | None = None):
        self.local_devices = frozenset(jax.local_devices())
        if not self.local_devices or any(d.platform != 'gpu' for d in self.local_devices):
            raise ValueError("reusable pinned residuals require process-local GPUs")
        self.cuda = ct.CDLL('libcudart.so')
        signatures = {
            'cudaSetDevice': [ct.c_int],
            'cudaHostAlloc': [ct.POINTER(ct.c_void_p), ct.c_size_t, ct.c_uint],
            'cudaFreeHost': [ct.c_void_p],
            'cudaStreamCreateWithFlags': [ct.POINTER(ct.c_void_p), ct.c_uint],
            'cudaStreamSynchronize': [ct.c_void_p],
            'cudaStreamDestroy': [ct.c_void_p],
            'cudaMemcpyAsync': [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_void_p],
        }
        for name, signature in signatures.items():
            fn = getattr(self.cuda, name)
            fn.argtypes, fn.restype = signature, ct.c_int
        self.streams, self.slots = {}, []
        self.allocated_bytes = 0
        resolved_limit_gb = (
            MemoryPolicy.from_env().pinned_host_limit_gb if limit_gb is None else int(limit_gb)
        )
        self.limit_bytes = resolved_limit_gb * 2**30
        self.closed = False

    def _call(self, name, *args):
        status = getattr(self.cuda, name)(*args)
        if status:
            raise RuntimeError(f'{name} failed with CUDA error {status}')

    def _device(self, device):
        if device not in self.local_devices:
            raise ValueError('pinned residual pool cannot access a remote GPU')
        self._call('cudaSetDevice', device.local_hardware_id)
        if device not in self.streams:
            stream = ct.c_void_p()
            self._call('cudaStreamCreateWithFlags', ct.byref(stream), 1)
            self.streams[device] = stream
        return self.streams[device]

    def store(self, tile, wait=True):
        if self.closed:
            raise RuntimeError('pinned residual pool is closed')
        tile.block_until_ready()
        shards = tile.addressable_shards
        if not shards or any(s.device not in self.local_devices for s in shards):
            raise ValueError('host residual pool requires process-local addressable shards')
        # A distributed tile is intentionally not fully addressable. Allocate,
        # copy and account only this process's shards; keep global metadata for
        # make_array_from_single_device_arrays on reload, without any gather.
        for shard in shards:
            if tuple(shard.data.layout.device_local_layout.major_to_minor) != tuple(range(tile.ndim)):
                raise ValueError('pinned residual copies require default row-major shard layout')
        signature = tuple((s.device, s.data.shape, s.data.dtype) for s in shards)
        slot = next((s for s in self.slots if not s['used'] and s['signature'] == signature), None)
        if slot is None:
            total = sum(s.data.nbytes for s in shards)
            if self.allocated_bytes + total > self.limit_bytes:
                raise MemoryError('reusable pinned residual pool exceeds configured host limit')
            slot = dict(used=False, signature=signature, buffers=[])
            try:
                for shard in shards:
                    self._device(shard.device)
                    pointer = ct.c_void_p()
                    self._call('cudaHostAlloc', ct.byref(pointer), shard.data.nbytes, 1)
                    slot['buffers'].append((shard.device, pointer, shard.data.shape))
            except Exception:
                for _, pointer, _ in slot['buffers']:
                    self._call('cudaFreeHost', pointer)
                raise
            self.slots.append(slot)
            self.allocated_bytes += total
        slot['used'] = True
        # Source references stay alive until all explicitly owned streams finish.
        try:
            for shard, (device, pointer, _) in zip(shards, slot['buffers'], strict=True):
                stream = self._device(device)
                self._call('cudaMemcpyAsync', pointer,
                           ct.c_void_p(shard.data.unsafe_buffer_pointer()),
                           shard.data.nbytes, 2, stream)
        except Exception:
            # Drain any successfully submitted copies before releasing ownership.
            for device, _, _ in slot['buffers']:
                self._device(device)
                self._call('cudaStreamSynchronize', self.streams[device])
            slot['used'] = False
            raise
        host = PinnedTile(self, slot, tile.shape, tile.dtype, tile.sharding,
                          pending_source=tile)
        if wait:
            host.block_until_ready()
        return host

    def close(self):
        if self.closed:
            return
        if any(s['used'] for s in self.slots):
            raise RuntimeError('cannot free a pool with live residual handles')
        for slot in self.slots:
            for _, pointer, _ in slot['buffers']:
                self._call('cudaFreeHost', pointer)
        for device, stream in self.streams.items():
            self._call('cudaSetDevice', device.local_hardware_id)
            self._call('cudaStreamDestroy', stream)
        self.slots.clear()
        self.streams.clear()
        self.allocated_bytes = 0
        self.closed = True

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass  # Explicit close reports errors; interpreter shutdown cannot.
