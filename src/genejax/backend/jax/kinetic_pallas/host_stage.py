"""Pure-Python/JAX pinned-host 2N LSRK residual stage (Pallas-Triton GPU + Pure-JAX CPU).

Stores the 2N LSRK residual register as a tuple of per-plane arrays placed on JAX's
native ``memory_kind="pinned_host"`` sharding (on GPU) or host memory (on CPU). Only
a 3-plane rolling ring buffer and double-buffered single-plane residual staging buffers
occupy GPU HBM at any time, with H2D prefetch and D2H writeback overlapped against
per-plane Pallas-Triton kinetic evaluation. Zero C++, zero CUDA, zero ctypes/FFI.
"""

from __future__ import annotations

import time
from typing import Any

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

from genejax.backend.jax.kinetic_pallas.kernels import call_host_plane_pallas
from genejax.backend.jax.kinetic_pallas.packing import build_scalars


def _plane_shardings(tiles: Any) -> tuple[Any, Any]:
    """Return ``(device_sharding, pinned_host_sharding)`` for a single-plane ``(1, sp, ...)`` buffer."""
    layout = tiles.layout
    is_gpu = jax.local_devices()[0].platform == "gpu"
    if layout is None:
        dev = jax.local_devices()[0]
        if is_gpu:
            from jax.sharding import SingleDeviceSharding

            return (
                SingleDeviceSharding(dev, memory_kind="device"),
                SingleDeviceSharding(dev, memory_kind="pinned_host"),
            )
        return None, None
    spec = layout.distribution_spec
    dev_sh = NamedSharding(layout.mesh, spec, memory_kind="device")
    pin_sh = NamedSharding(layout.mesh, spec, memory_kind="pinned_host") if is_gpu else dev_sh
    return dev_sh, pin_sh


class PallasHostResidualStage:
    """Native JAX pinned-host 2N LSRK stage with double-buffered H2D/compute/D2H."""

    def __init__(self, tiles: Any) -> None:
        self.tiles = tiles
        self.last_stage_timing: dict[str, float] = {}
        self._dev_plane_sh, self._pin_plane_sh = _plane_shardings(tiles)
        self._d = P("phi", "species") if tiles.layout is None else tiles.layout.distribution_spec
        self._f = P("phi") if tiles.layout is None else tiles.layout.field_spec
        self._use_pallas = bool(getattr(tiles, "use_kinetic_pallas", False))
        self._prep_fn: Any = None
        self._step_fns: dict[tuple[str, bool, bool, bool], Any] = {}
        self._flush_fn: Any = None
        self._cpu_stage_fns: dict[tuple[bool, bool], Any] = {}

    def _put_device(self, arr: jax.Array) -> jax.Array:
        if self._dev_plane_sh is None:
            return arr
        return jax.device_put(arr, self._dev_plane_sh)

    def _put_pinned(self, arr: jax.Array) -> jax.Array:
        if self._pin_plane_sh is None:
            return arr
        return jax.device_put(arr, self._pin_plane_sh)

    def _ensure_gpu_kernels(self, n_phi_loc: int) -> None:
        if self._prep_fn is not None:
            return
        tiles = self.tiles
        d, fs = self._d, self._f
        has_rz = getattr(tiles, "rz", None) is not None
        has_vp = tiles.block.vp_parts > 1
        d_halo = d
        # Output specs for _prep:
        # (f_lo, f_hi, vp_lo, vp_hi, g_all, g_lo, g_hi, packed_static, fields_packed, coll_params,
        #  species_params, vp_loc, mu_loc, ring_init)
        s_spec = P("rz") if has_rz else P()
        fp_spec = P("phi", None, "rz") if has_rz else fs
        vp_spec = P("vp") if has_vp else P()
        mu_spec = P("mu") if tiles.block.mu_parts > 1 else P()
        sp_spec = P("species") if tiles.block.species_parts > 1 else P()
        has_padded = (
            (not has_rz)
            and (not tiles._use_skew)
            and ("map_idx_0" in getattr(tiles, "_pallas_static", {}))
        )
        self._has_padded = has_padded

        def _prep(f, phi, apar, bpar, epar, collog, a, b, dt, host_mode):
            (
                fh,
                vh,
                f_ghosts,
                packed_static,
                fields_packed,
                coll_params,
                coeff,
                vp_loc,
                mu_loc,
            ) = tiles._pallas_prep(f, phi, apar, bpar, epar, collog)
            ring = jax.lax.empty((3, *f.shape[1:]), f.dtype)
            scalars = build_scalars(
                tiles.static["static_psolvers"], a=a, b=b, dt=dt, host_mode=host_mode
            )
            if vh is None:
                vh_out = (jnp.zeros((1,), dtype=f.dtype), jnp.zeros((1,), dtype=f.dtype))
            else:
                vh_out = vh
            if f_ghosts is None:
                gh_out = (
                    jnp.zeros((1,), dtype=f.dtype),
                    jnp.zeros((1,), dtype=f.dtype),
                    jnp.zeros((1,), dtype=f.dtype),
                )
            else:
                gh_out = f_ghosts
            if has_padded:
                map_items = tuple(packed_static[f"map_idx_{d}"] for d in range(4)) + tuple(
                    packed_static[f"map_w_{d}"] for d in range(4)
                )
            else:
                map_items = (
                    packed_static["csr_indptr"],
                    packed_static["csr_indices"],
                    packed_static["csr_data"],
                )
            return (
                fh[0],
                fh[1],
                vh_out[0],
                vh_out[1],
                gh_out[0],
                gh_out[1],
                gh_out[2],
                packed_static["neighbors"],
                packed_static["geom"],
                fields_packed,
                coll_params,
                coeff[1],
                scalars,
                vp_loc,
                mu_loc,
                *map_items,
                ring,
            )

        vh_s = d if has_vp else P()
        gh_s = d if has_rz else P()
        map_specs = (s_spec,) * (8 if has_padded else 3)
        prep_out_specs = (
            d_halo,
            d_halo,
            vh_s,
            vh_s,
            gh_s,
            gh_s,
            gh_s,
            s_spec,
            s_spec,
            fp_spec,
            P("phi", "species", "rz") if has_rz else P("phi", "species"),
            sp_spec,
            P(),
            vp_spec,
            mu_spec,
            *map_specs,
            d,
        )
        self._prep_fn = tiles._lift(
            _prep, (d, fs, fs, fs, fs, fs, P(), P(), P(), P()), prep_out_specs
        )
        self._prep_specs = prep_out_specs

        # Pre-stage device-resident plane index scalars (zero H2D syncs in the plane loop)
        rep_sh = NamedSharding(tiles.layout.mesh, P()) if tiles.layout is not None else None
        self._k_arrs = tuple(
            jax.device_put(jnp.asarray([k], dtype=jnp.int32), rep_sh)
            if rep_sh is not None
            else jnp.asarray([k], dtype=jnp.int32)
            for k in range(n_phi_loc)
        )

        # Final ring flush kernel (flushes last min(2, n_phi_loc) planes from ring into f)
        def _flush(f, ring):
            if n_phi_loc == 1:
                return jax.lax.dynamic_update_slice_in_dim(f, ring[0:1], 0, axis=0)
            k1 = n_phi_loc - 2
            k2 = n_phi_loc - 1
            f = jax.lax.dynamic_update_slice_in_dim(f, ring[k1 % 3 : k1 % 3 + 1], k1, axis=0)
            f = jax.lax.dynamic_update_slice_in_dim(f, ring[k2 % 3 : k2 % 3 + 1], k2, axis=0)
            return f

        self._flush_fn = tiles._lift(_flush, (d, d), d, donate=(0,))
        self._alloc_plane_fn: Any = None

    def _get_alloc_plane_fn(self, local_tail: tuple[int, ...], dtype: Any) -> Any:
        if self._alloc_plane_fn is None:
            self._alloc_plane_fn = self.tiles._lift(
                lambda: jax.lax.empty((1, *local_tail), dtype), (), self._d
            )
        return self._alloc_plane_fn

    def _get_gpu_plane_fn(self, kind: str, *, k_static: int | None, flush_prev: bool) -> Any:
        key = (kind, flush_prev)
        fn = self._step_fns.get(key)
        if fn is not None:
            return fn
        tiles = self.tiles
        d = self._d
        has_rz = getattr(tiles, "rz", None) is not None
        has_vp = tiles.block.vp_parts > 1
        ps = self._prep_specs[:-1]  # all except ring

        def _plane_step(
            f,
            ring,
            r_plane,
            k_dyn,
            f_lo,
            f_hi,
            vp_lo,
            vp_hi,
            g0,
            g_lo,
            g_hi,
            neighbors,
            geom,
            fields_packed,
            coll_params,
            sp_params,
            scalars,
            vp_loc,
            mu_loc,
            *map_items,
        ):
            packed_static = {
                "neighbors": neighbors,
                "geom": geom,
            }
            if self._has_padded:
                for d_idx in range(4):
                    packed_static[f"map_idx_{d_idx}"] = map_items[d_idx]
                    packed_static[f"map_w_{d_idx}"] = map_items[4 + d_idx]
            else:
                packed_static["csr_indptr"] = map_items[0]
                packed_static["csr_indices"] = map_items[1]
                packed_static["csr_data"] = map_items[2]
            ring_out, r_out = call_host_plane_pallas(
                k_static=k_static,
                k_dyn=None if k_static is not None else k_dyn,
                f=f,
                f_halos=(f_lo, f_hi),
                vp_halos=(vp_lo, vp_hi) if has_vp else None,
                f_ghosts=(g0, g_lo, g_hi) if has_rz else None,
                ring=ring,
                r_plane=r_plane,
                packed_static=packed_static,
                fields_packed=fields_packed,
                coll_params=coll_params,
                species_params=sp_params,
                vp=vp_loc,
                mu=mu_loc,
                scalars=scalars,
                flags=tiles._pallas_flags,
                is_first=False,
                is_last=False,
                use_skew=tiles._use_skew,
            )
            if flush_prev:
                if k_static is not None:
                    fk = k_static - 2
                    slot = fk % 3
                    plane_done = ring_out[slot : slot + 1]
                    f = jax.lax.dynamic_update_slice_in_dim(f, plane_done, fk, axis=0)
                else:
                    fk = k_dyn[0] - 2
                    slot = fk % 3
                    plane_done = jax.lax.dynamic_slice_in_dim(ring_out, slot, 1, axis=0)
                    f = jax.lax.dynamic_update_slice_in_dim(f, plane_done, fk, axis=0)
            return f, ring_out, r_out

        in_specs = (d, d, d, P(), *ps)
        fn = tiles._lift(_plane_step, in_specs, (d, d, d), donate=(0, 1, 2))
        self._step_fns[key] = fn
        return fn

    def _get_cpu_stage_fn(self, *, is_first: bool, is_last: bool) -> Any:
        key = (is_first, is_last)
        fn = self._cpu_stage_fns.get(key)
        if fn is not None:
            return fn
        tiles = self.tiles
        d, fs = self._d, self._f

        def _cpu_run(f, r_in, phi, apar, bpar, epar, collog, a, b, dt):
            field, fh, eh, coeff = tiles._setup(f, phi, apar, bpar, collog)
            n_phi_loc = f.shape[0]
            ring = jnp.zeros((3, *f.shape[1:]), dtype=f.dtype)

            def _body(k, carry):
                f_cur, ring_cur, r_cur = carry
                rhs = tiles._derivative(f_cur, field, fh, eh, k, coeff, collog, epar)
                r_old = r_cur[k]
                r_new = dt * rhs if is_first else (a * r_old + dt * rhs)
                if not is_last:
                    r_cur = jax.lax.dynamic_update_index_in_dim(r_cur, r_new, k, axis=0)
                f_new = f_cur[k] + b * r_new
                ring_cur = jax.lax.dynamic_update_index_in_dim(ring_cur, f_new, k % 3, axis=0)
                f_cur = jax.lax.cond(
                    k >= 2,
                    lambda fc: jax.lax.dynamic_update_index_in_dim(
                        fc, ring_cur[(k - 2) % 3], k - 2, axis=0
                    ),
                    lambda fc: fc,
                    f_cur,
                )
                return f_cur, ring_cur, r_cur

            f, ring, r_out = jax.lax.fori_loop(0, n_phi_loc, _body, (f, ring, r_in))
            if n_phi_loc == 1:
                f = jax.lax.dynamic_update_index_in_dim(f, ring[0], 0, axis=0)
            else:
                k1, k2 = n_phi_loc - 2, n_phi_loc - 1
                f = jax.lax.dynamic_update_index_in_dim(f, ring[k1 % 3], k1, axis=0)
                f = jax.lax.dynamic_update_index_in_dim(f, ring[k2 % 3], k2, axis=0)
            return f, r_out

        fn = tiles._lift(
            _cpu_run, (d, d, fs, fs, fs, fs, fs, P(), P(), P()), (d, d), donate=(0, 1)
        )
        self._cpu_stage_fns[key] = fn
        return fn

    def stage(
        self,
        current: jax.Array,
        residual: Any,
        phi: jax.Array,
        apar: jax.Array,
        bpar: jax.Array,
        epar: jax.Array,
        log: jax.Array,
        a: float,
        b: float,
        dt: float,
        final: bool = False,
    ) -> tuple[jax.Array, Any]:
        """Advance one 2N LSRK stage, donating ``current`` and streaming ``residual`` via host RAM."""
        if final and residual is None:
            raise ValueError("final fused stage requires the previous residual")
        is_first = residual is None
        t0 = time.perf_counter()

        if not self._use_pallas:
            r_in = jnp.zeros_like(current) if is_first else residual
            fn = self._get_cpu_stage_fn(is_first=is_first, is_last=final)
            f_next, r_next = fn(current, r_in, phi, apar, bpar, epar, log, a, b, dt)
            self.last_stage_timing = {"total_s": time.perf_counter() - t0}
            return f_next, None if final else r_next

        n_phi_loc = int(current.shape[0]) // self.tiles.block.phi_parts
        self._ensure_gpu_kernels(n_phi_loc)

        t_prep0 = time.perf_counter()
        host_mode = 1.0 if is_first else (2.0 if final else 0.0)
        a_eff = 0.0 if is_first else a
        prep_out = self._prep_fn(current, phi, apar, bpar, epar, log, a_eff, b, dt, host_mode)
        prep_static = prep_out[:-1]
        ring = prep_out[-1]
        t_prep = time.perf_counter() - t_prep0

        local_tail = (
            int(current.shape[1]) // self.tiles.block.species_parts,
            int(current.shape[2]) // (self.tiles.rz.distribution.parts if getattr(self.tiles, "rz", None) is not None else 1),
            int(current.shape[3]) // self.tiles.block.vp_parts,
            int(current.shape[4]) // self.tiles.block.mu_parts,
        )
        alloc_plane = self._get_alloc_plane_fn(local_tail, current.dtype)
        host_out: list[jax.Array] = []

        if is_first:
            r_cur = alloc_plane()
        else:
            r_cur = self._put_device(residual[0])

        f_cur = current
        t_loop0 = time.perf_counter()
        for k in range(n_phi_loc):
            # Issue async H2D prefetch for plane k+1 BEFORE running plane k on GPU
            if k + 1 < n_phi_loc:
                if is_first:
                    r_next = alloc_plane()
                else:
                    r_next = self._put_device(residual[k + 1])
            else:
                r_next = None

            use_static = n_phi_loc < 5 or k < 2 or k >= n_phi_loc - 2
            kind = f"s{k}" if use_static else "int"
            step_fn = self._get_gpu_plane_fn(
                kind,
                k_static=k if use_static else None,
                flush_prev=(k >= 2),
            )
            f_cur, ring, r_done = step_fn(f_cur, ring, r_cur, self._k_arrs[k], *prep_static)

            # Issue async D2H writeback for plane k (overlaps with plane k+1 compute).
            # Bound in-flight D2H depth to 2 planes so Stage 0 cannot pile up device buffers.
            if not final:
                host_out.append(self._put_pinned(r_done))
                if len(host_out) >= 2:
                    host_out[-2].block_until_ready()
            del r_done
            r_cur = r_next

        f_cur = self._flush_fn(f_cur, ring)
        # Drop prep buffers explicitly so GPU HBM is released immediately
        del prep_static, prep_out
        t_loop = time.perf_counter() - t_loop0
        self.last_stage_timing = {
            "prep_s": t_prep,
            "stage_s": t_loop,
            "total_s": time.perf_counter() - t0,
        }
        return f_cur, None if final else tuple(host_out)

    def close(self) -> None:
        self._prep_fn = None
        self._step_fns.clear()
        self._flush_fn = None
        self._cpu_stage_fns.clear()
