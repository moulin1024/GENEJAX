"""Compare fresh JAX host buffers with reusable native pinned destinations."""
import argparse
import ctypes as ct
import json
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bytes-per-shard', type=int, default=2718553600)
    parser.add_argument('--blocks', type=int, default=16)
    parser.add_argument('--rounds', type=int, default=2)
    args = parser.parse_args()
    devices = jax.local_devices()
    if len(devices) != 4 or any(d.platform != 'gpu' for d in devices):
        parser.error('requires one four-GPU node')
    if args.bytes_per_shard % 8 or not 8 <= args.bytes_per_shard <= 2718553600:
        parser.error('shard bytes must be a positive multiple of eight, at most one target phi tile')
    if not 1 <= args.blocks <= 16 or not 1 <= args.rounds <= 5:
        parser.error('blocks must be 1..16 and rounds 1..5')
    count = args.bytes_per_shard // 8
    sharding = NamedSharding(Mesh(np.array(devices), ('gpu',)), P('gpu', None))
    arrays = [jax.jit(lambda value: jnp.full((1,count),value,dtype=jnp.float64),
                      device=d)(np.float64(i+.125)) for i,d in enumerate(devices)]
    source = jax.make_array_from_single_device_arrays((4,count),sharding,arrays)
    source.block_until_ready()
    host_sharding = sharding.with_memory_kind('pinned_host')
    print(json.dumps({'phase':'start','bytes_per_gpu':args.bytes_per_shard,
                      'blocks':args.blocks,'rounds':args.rounds}),flush=True)
    blocks = []
    for iteration in range(args.rounds+1):
        times = dict(submit=0., wait=0., release=0.)
        for i in range(args.blocks):
            begin = time.perf_counter()
            out = jax.device_put(source,host_sharding)
            times['submit'] += time.perf_counter()-begin
            begin = time.perf_counter()
            out.block_until_ready()
            times['wait'] += time.perf_counter()-begin
            if iteration == 0:
                blocks.append(out)
            else:
                begin = time.perf_counter()
                blocks[i].delete()
                times['release'] += time.perf_counter()-begin
                blocks[i] = out
        print(json.dumps({'phase':'jax_fresh','iteration':iteration,**times}),flush=True)
    for i,shard in enumerate(blocks[-1].addressable_shards):
        values = np.asarray(shard.data)
        np.testing.assert_array_equal(values[0,[0,count//2,count-1]],i+.125)
        del values
    for block in blocks:
        block.delete()
    del blocks, block, out

    cuda = ct.CDLL('libcudart.so')
    signatures = {
        'cudaSetDevice': [ct.c_int],
        'cudaHostAlloc': [ct.POINTER(ct.c_void_p),ct.c_size_t,ct.c_uint],
        'cudaFreeHost': [ct.c_void_p],
        'cudaStreamCreateWithFlags': [ct.POINTER(ct.c_void_p),ct.c_uint],
        'cudaStreamSynchronize': [ct.c_void_p],
        'cudaStreamDestroy': [ct.c_void_p],
        'cudaMemcpyAsync': [ct.c_void_p,ct.c_void_p,ct.c_size_t,ct.c_int,ct.c_void_p],
    }
    for name, signature in signatures.items():
        fn = getattr(cuda,name)
        fn.argtypes,fn.restype = signature,ct.c_int
    def call(name,*values):
        status = getattr(cuda,name)(*values)
        if status:
            raise RuntimeError(f'{name} failed with CUDA error {status}')
    pointers,streams = [],[]
    try:
        for i in range(4):
            call('cudaSetDevice',i)
            stream = ct.c_void_p()
            call('cudaStreamCreateWithFlags',ct.byref(stream),1)
            streams.append(stream)
        begin = time.perf_counter()
        for _ in range(args.blocks):
            row = []
            pointers.append(row)
            for i in range(4):
                call('cudaSetDevice',i)
                pointer = ct.c_void_p()
                call('cudaHostAlloc',ct.byref(pointer),args.bytes_per_shard,1)
                row.append(pointer)
        print(json.dumps({'phase':'native_allocate','seconds':time.perf_counter()-begin}),flush=True)
        sources = [ct.c_void_p(s.data.unsafe_buffer_pointer()) for s in source.addressable_shards]
        for iteration in range(args.rounds+1):
            begin = time.perf_counter()
            for row in pointers:
                for i in range(4):
                    call('cudaSetDevice',i)
                    call('cudaMemcpyAsync',row[i],sources[i],args.bytes_per_shard,2,streams[i])
                for i in range(4):
                    call('cudaSetDevice',i)
                    call('cudaStreamSynchronize',streams[i])
            print(json.dumps({'phase':'native_reuse','iteration':iteration,
                              'seconds':time.perf_counter()-begin}),flush=True)
        for row in pointers:
            for i,pointer in enumerate(row):
                for offset in (0,count//2,count-1):
                    assert ct.c_double.from_address(pointer.value+8*offset).value == i+.125
        print(json.dumps({'phase':'complete','values_verified':True}),flush=True)
    finally:
        for row in pointers:
            for pointer in row:
                call('cudaFreeHost',pointer)
        for i,stream in enumerate(streams):
            call('cudaSetDevice',i)
            call('cudaStreamDestroy',stream)


if __name__ == '__main__':
    main()
