"""Explicit, bounded residual transfers; no experimental XLA host offloader."""
import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from genejax.model.policies import MemoryPolicy, ObservabilityPolicy


@dataclass
class ResidualTiles:
    blocks: list
    shape: tuple

    def block_until_ready(self):
        jax.block_until_ready(self.blocks)
        return self


class StreamedResidualKernels:
    """Host register partitioned into one-local-phi-plane blocks.

    Prepare halo/moment state once per stage. The resident-tile stage preserves two
    old backward planes while updating f; the split methods remain a reference.
    All rank-local transfers are outside compiled kernels.
    memory_kind='unpinned_host' is used only by CPU tests of the orchestration.
    """
    def __init__(
        self,
        tiles,
        *,
        memory_kind="pinned_host",
        memory_policy: MemoryPolicy | None = None,
        observability_policy: ObservabilityPolicy | None = None,
    ):
        resolved_mem = MemoryPolicy.from_env() if memory_policy is None else memory_policy
        self._observability_policy = observability_policy
        self.tiles = tiles
        self.memory_kind = memory_kind
        self.pinned_pool = None
        if resolved_mem.pinned_reuse and memory_kind == "pinned_host":
            from .pinned_residual import PinnedResidualPool
            self.pinned_pool = PinnedResidualPool(limit_gb=resolved_mem.pinned_host_limit_gb)
        self.upload_prefetch = self.pinned_pool is not None and resolved_mem.upload_prefetch
        self.download_overlap = self.pinned_pool is not None and resolved_mem.download_overlap
        self.phi_parts = tiles.block.phi_parts
        d = P() if tiles.layout is None else tiles.layout.distribution_spec
        f = P() if tiles.layout is None else tiles.layout.field_spec
        packed = P() if tiles.layout is None else P(tuple(tiles.layout.mesh.axis_names))

        def prepare(current,phi,apar,bpar,log):
            return jax.tree.map(lambda x: jnp.asarray(x)[None], tiles._setup(current,phi,apar,bpar,log))
        self.prepare = tiles._lift(prepare,(d,f,f,f,f),packed)

        def derivative(current,context,epar,log,i):
            field,fh,eh,coeff = jax.tree.map(lambda x:x[0],context)
            return tiles._derivative(current,field,fh,eh,i,coeff,log,epar)[None]
        self.first_tile = tiles._lift(lambda current,ctx,epar,log,i,dt:
            dt*derivative(current,ctx,epar,log,i), (d,packed,f,f,P(),P()), d)
        self.advance_tile = tiles._lift(lambda current,ctx,epar,log,i,r,a,dt:
            a*r+dt*derivative(current,ctx,epar,log,i), (d,packed,f,f,P(),d,P(),P()),d,donate=(5,))
        self.update_tile = tiles._lift(lambda current,r,b,i:
            jax.lax.dynamic_update_index_in_dim(current,current[i]+b*r[0],i,axis=0),
            (d,d,P(),P()),d,donate=(0,))

        def unpack(context):
            return jax.tree.map(lambda x: x[0], context)

        self.previous_from_context = tiles._lift(lambda ctx: unpack(ctx)[1][0], (packed,), d)

        def rolling_rhs(current, context, epar, log, i, previous):
            field, fh, eh, coeff = unpack(context)
            return tiles._derivative(current, field, fh, eh, i, coeff, log, epar, previous)[None]

        self.rolling_first = tiles._lift(
            lambda current,ctx,epar,log,i,previous,dt:
                dt*rolling_rhs(current,ctx,epar,log,i,previous),
            (d,packed,f,f,P(),d,P()),d)
        self.rolling_advance = tiles._lift(
            lambda current,ctx,epar,log,i,previous,r,a,dt:
                a*r+dt*rolling_rhs(current,ctx,epar,log,i,previous),
            (d,packed,f,f,P(),d,d,P(),P()),d,donate=(6,))

        def rotate_previous(current, previous, i):
            # Save OLD f before donation updates its plane.
            return jnp.stack((previous[1], current[i]))
        # Keep conditional stencil reads outside the donated-f executable:
        # XLA 0.4.34 otherwise inserts a full-f copy despite output aliasing.
        self.rotate_previous = tiles._lift(rotate_previous,(d,d,P()),d,donate=(1,))

        def first(current,*args):
            phi,apar,bpar,epar,log,dt = args
            context = self.prepare(current,phi,apar,bpar,log)
            result = ResidualTiles([],current.shape)
            for i in range(current.shape[0]//self.phi_parts):
                tile = self.first_tile(current,context,epar,log,i,dt)
                result.blocks.append(self._store(tile))
            return result
        def advance(current,residual,*args):
            phi,apar,bpar,epar,log,a,dt = args
            context = self.prepare(current,phi,apar,bpar,log)
            for i,host in enumerate(residual.blocks):
                old = self._load(host,current.sharding)
                tile = self.advance_tile(current,context,epar,log,i,old,a,dt)
                residual.blocks[i] = self._store(tile)
                host.delete()
            return residual
        def update(current,residual,b):
            for i,host in enumerate(residual.blocks):
                tile = self._load(host,current.sharding)
                current = self.update_tile(current,tile,b,i)
                current.block_until_ready()
                tile.delete()
            return current

        def context_shape(current,args):
            return jax.eval_shape(self.prepare,current,*args[:3],args[4])
        def tile_shape(current):
            return jax.ShapeDtypeStruct((self.phi_parts,*current.shape[1:]),current.dtype)
        # These audits describe a single device tile kernel, not the Python
        # transfer loop or its separate preparation kernel.
        first.lower = lambda current,*args: self.first_tile.lower(
            current,context_shape(current,args),args[3],args[4],0,args[5])
        advance.lower = lambda current,residual,*args: self.advance_tile.lower(
            current,context_shape(current,args),args[3],args[4],0,tile_shape(current),args[5],args[6])
        update.lower = lambda current,residual,b: self.update_tile.lower(current,tile_shape(current),b,0)
        self.first,self.advance,self.update = first,advance,update

    def stage(self, current, residual, phi, apar, bpar, epar, log, a, b, dt, final=False):
        """Consume f and the old residual; no host residual survives stage five."""
        if final and residual is None:
            raise ValueError("final fused stage requires the previous residual")
        self.last_stage_timing = {}
        timed = (
            ObservabilityPolicy.from_env().timing_enabled
            if self._observability_policy is None
            else self._observability_policy.timing_enabled
        )
        def call(name, fn, *args, synchronize=True):
            begin = time.perf_counter() if timed else None
            result = fn(*args)
            if timed:
                if synchronize:
                    jax.block_until_ready(result)
                self.last_stage_timing[name] = self.last_stage_timing.get(name,0.) + time.perf_counter()-begin
            return result
        context = call("prepare", self.prepare, current, phi, apar, bpar, log)
        # Do not donate a view of the immutable stage halo context.
        previous = jnp.copy(self.previous_from_context(context))
        first = residual is None
        result = ResidualTiles([], current.shape) if first else residual
        prefetched = None
        downloading = None
        for i in range(current.shape[0] // self.phi_parts):
            host = None if first else result.blocks[i]
            if first:
                tile = call("rhs", self.rolling_first, current, context, epar, log, i, previous, dt)
            else:
                old = (call("upload", self._load, host, current.sharding) if prefetched is None else
                       call("upload_wait", lambda x: x.block_until_ready(), prefetched))
                prefetched = None
                if self.pinned_pool is not None:
                    # Upload is complete: release this logical handle before
                    # storing its replacement into the same physical host slot.
                    host.delete()
                if self.upload_prefetch and i+1 < len(result.blocks):
                    # This next host handle stays live in result.blocks until
                    # its upload is explicitly awaited on the next iteration.
                    prefetched = call("upload_submit", self._load, result.blocks[i+1],
                                      current.sharding, False, synchronize=False)
                tile = call("rhs", self.rolling_advance, current, context, epar, log, i, previous, old, a, dt)
            previous = call("update", self.rotate_previous, current, previous, i)
            previous.block_until_ready()  # finish the snapshot before overwriting f
            current = call("update", self.update_tile, current, tile, b, i)
            if final:
                jax.block_until_ready((current,previous))
                tile.delete()
                host.delete()
                result.blocks[i] = None
                continue
            if self.download_overlap:
                # The previous source remains owned while this tile computes.
                # Drain it before enqueueing another store: at most one extra
                # residual tile is retained for D2H overlap.
                if downloading is not None:
                    call("download_wait", lambda x: x.block_until_ready(), downloading)
                stored = call("download_submit", self._store, tile, False,
                              synchronize=False)
                downloading = stored
            else:
                stored = call("download", self._store, tile)
            if first:
                result.blocks.append(stored)
            else:
                result.blocks[i] = stored
                host.delete()
        if downloading is not None:
            call("download_wait", lambda x: x.block_until_ready(), downloading)
        jax.block_until_ready((current, previous))
        previous.delete()
        return current, None if final else result

    def _store(self,tile,wait=True):
        if self.pinned_pool is not None:
            return self.pinned_pool.store(tile,wait)
        target = tile.sharding.with_memory_kind(self.memory_kind)
        host = jnp.copy(tile) if target.memory_kind == tile.sharding.memory_kind else jax.device_put(tile,target)
        host.block_until_ready()
        tile.delete()
        return host

    @staticmethod
    def _load(host,device_sharding,wait=True):
        from .pinned_residual import PinnedTile
        if isinstance(host, PinnedTile):
            return host.to_device(device_sharding,wait)
        tile = (jnp.copy(host) if host.sharding.memory_kind == device_sharding.memory_kind
                else jax.device_put(host,device_sharding))
        if wait:
            tile.block_until_ready()
        return tile
