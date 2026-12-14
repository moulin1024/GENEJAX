"""Single-FFI-call host-offloaded 2N LSRK residual stage (GPU pinned 3-way + CPU)."""

from __future__ import annotations

import weakref
from typing import Any

import jax
from jax.sharding import PartitionSpec as P

from genejax.backend.jax.kinetic_ffi.calls import (
    MODE_LSRK_HOST_STAGE,
    call_kinetic_stage_ffi,
)
from genejax.backend.jax.kinetic_ffi.loader import (
    allocate_host_residual_handle,
    free_host_residual_handle,
)
from genejax.backend.jax.kinetic_ffi.packing import build_scalars


class FfiHostResidualStage:
    """Single-FFI-call host residual stage (3-way async H2D/compute/D2H on GPU, RAM on CPU)."""

    def __init__(self, tiles: Any) -> None:
        self.tiles = tiles
        self.handle_id = allocate_host_residual_handle()
        self._finalizer = weakref.finalize(self, free_host_residual_handle, self.handle_id)
        self.last_stage_timing: dict[str, float] = {}
        d = P("phi", "species") if tiles.layout is None else tiles.layout.distribution_spec
        f = P("phi") if tiles.layout is None else tiles.layout.field_spec
        self._stage_first = tiles._lift(
            lambda cur, phi, apar, bpar, epar, log, a, b, dt: self._run(
                cur, phi, apar, bpar, epar, log, a, b, dt, is_first=True, is_last=False
            ),
            (d, f, f, f, f, f, P(), P(), P()),
            d,
            donate=(0,),
        )
        self._stage_mid = tiles._lift(
            lambda cur, phi, apar, bpar, epar, log, a, b, dt: self._run(
                cur, phi, apar, bpar, epar, log, a, b, dt, is_first=False, is_last=False
            ),
            (d, f, f, f, f, f, P(), P(), P()),
            d,
            donate=(0,),
        )
        self._stage_last = tiles._lift(
            lambda cur, phi, apar, bpar, epar, log, a, b, dt: self._run(
                cur, phi, apar, bpar, epar, log, a, b, dt, is_first=False, is_last=True
            ),
            (d, f, f, f, f, f, P(), P(), P()),
            d,
            donate=(0,),
        )

    def _run(self, cur, phi, apar, bpar, epar, log, a, b, dt, *, is_first: bool, is_last: bool):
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
        ) = self.tiles._ffi_prep(cur, phi, apar, bpar, epar, log)
        scalars = build_scalars(self.tiles.static["static_psolvers"], a=a, b=b, dt=dt)
        f_t = jax.ShapeDtypeStruct(cur.shape, cur.dtype)
        scratch_t = jax.ShapeDtypeStruct((6, *cur.shape[1:]), cur.dtype)
        f_out, _ = call_kinetic_stage_ffi(
            mode=MODE_LSRK_HOST_STAGE,
            f=cur,
            f_halos=fh,
            vp_halos=vh,
            f_ghosts=f_ghosts,
            packed_static=packed_static,
            fields_packed=fields_packed,
            coll_params=coll_params,
            species_params=coeff[1],
            vp=vp_loc,
            mu=mu_loc,
            scalars=scalars,
            flags=self.tiles._ffi_flags,
            result_types=(f_t, scratch_t),
            input_output_aliases={0: 0},
            has_side_effect=True,
            host_handle=self.handle_id,
            is_first=is_first,
            is_last=is_last,
            include_induction=True,
            use_skew=self.tiles._use_skew,
        )
        return f_out

    def stage(self, current, residual, phi, apar, bpar, epar, log, a, b, dt, final: bool = False):
        if final and residual is None:
            raise ValueError("final fused stage requires the previous residual")
        is_first = residual is None
        fn = self._stage_first if is_first else (self._stage_last if final else self._stage_mid)
        nxt = fn(current, phi, apar, bpar, epar, log, a, b, dt)
        return nxt, None if final else self.handle_id

    def close(self) -> None:
        if self._finalizer.alive:
            self._finalizer()
        self.handle_id = 0
