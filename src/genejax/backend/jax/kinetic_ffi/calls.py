"""Typed JAX ``ffi_call`` wrappers dispatching transparently to CUDA or CPU kinetic FFI."""

from __future__ import annotations

from typing import Any

import jax
import jax.ffi
import jax.numpy as jnp
import numpy as np

from genejax.backend.jax._cuda_build import c_layout

MODE_RHS = 0
MODE_OHM = 1
MODE_OHM_CACHED = 2
MODE_FERK4_FIRST = 3
MODE_FERK4_ADVANCE = 4
MODE_FERK4_FINAL = 5
MODE_LSRK_FIRST = 6
MODE_LSRK_RESIDUAL = 7
MODE_LSRK_FIRST_FUSED = 8
MODE_LSRK_STAGE_FUSED = 9
MODE_LSRK_HOST_STAGE = 10

# Positional index where per-mode extra_args begin in ``genejax_kinetic_stage``.
EXTRA_ARG_OFFSET = 19


def call_kinetic_stage_ffi(
    *,
    mode: int,
    f: jax.Array,
    f_halos: tuple[jax.Array, jax.Array],
    vp_halos: tuple[jax.Array, jax.Array] | None,
    packed_static: dict[str, jax.Array],
    fields_packed: jax.Array,
    coll_params: jax.Array,
    species_params: jax.Array,
    vp: jax.Array,
    mu: jax.Array,
    scalars: jax.Array,
    flags: dict[str, bool],
    f_ghosts: tuple[jax.Array, jax.Array, jax.Array] | None = None,
    extra_args: tuple[jax.Array, ...] = (),
    result_types: Any,
    input_output_aliases: dict[int, int] | None = None,
    has_side_effect: bool = False,
    host_handle: int = 0,
    is_first: bool = False,
    is_last: bool = False,
    include_induction: bool = True,
    use_skew: bool = False,
):
    """Invoke the compiled ``genejax_kinetic_stage`` XLA FFI kernel (CUDA or CPU)."""
    dummy = jnp.zeros((1,), dtype=jnp.float64)
    vp_lo, vp_hi = (dummy, dummy) if vp_halos is None else vp_halos
    f_ghost, f_ghost_lo, f_ghost_hi = (dummy, dummy, dummy) if f_ghosts is None else f_ghosts
    all_args = (
        f,
        f_halos[0],
        f_halos[1],
        vp_lo,
        vp_hi,
        packed_static["csr_indptr"],
        packed_static["csr_indices"],
        packed_static["csr_data"],
        packed_static["neighbors"],
        packed_static["geom"],
        fields_packed,
        coll_params,
        species_params,
        vp,
        mu,
        scalars,
        f_ghost,
        f_ghost_lo,
        f_ghost_hi,
        *extra_args,
    )
    in_layouts = tuple(c_layout(a.ndim) for a in all_args)
    if isinstance(result_types, tuple):
        out_layouts = tuple(c_layout(len(r.shape)) for r in result_types)
    else:
        out_layouts = c_layout(len(result_types.shape))

    call = jax.ffi.ffi_call(
        "genejax_kinetic_stage",
        result_types,
        has_side_effect=has_side_effect,
        input_layouts=in_layouts,
        output_layouts=out_layouts,
        input_output_aliases=input_output_aliases,
    )
    return call(
        *all_args,
        mode=np.int64(mode),
        with_bpar=np.int64(int(flags["with_bpar"])),
        with_em_flutter=np.int64(int(flags["with_em_flutter"])),
        with_hyp_y=np.int64(int(flags["with_hyp_y"])),
        with_hyp_xz=np.int64(int(flags["with_hyp_xz"])),
        with_hyp_vp=np.int64(int(flags["with_hyp_vp"])),
        with_buffer_diffusion=np.int64(int(flags["with_buffer_diffusion"])),
        has_vp_halos=np.int64(int(vp_halos is not None)),
        has_ghost=np.int64(int(f_ghosts is not None)),
        include_induction=np.int64(int(include_induction)),
        is_first=np.int64(int(is_first)),
        is_last=np.int64(int(is_last)),
        use_skew=np.int64(int(use_skew)),
        host_handle=np.int64(int(host_handle)),
    )


def call_velocity_moments_ffi(f: jax.Array, weights: jax.Array) -> jax.Array:
    """Compute K velocity moments of ``f`` in a single pass (CUDA or CPU)."""
    k_moments = int(weights.shape[0])
    out_type = jax.ShapeDtypeStruct((f.shape[0], f.shape[1], f.shape[2], k_moments), f.dtype)
    call = jax.ffi.ffi_call(
        "genejax_velocity_moments",
        out_type,
        input_layouts=(c_layout(f.ndim), c_layout(weights.ndim)),
        output_layouts=c_layout(4),
    )
    return call(f, weights)


def call_finish_rhs_ffi(
    pre_rhs: jax.Array,
    f: jax.Array,
    epar: jax.Array,
    vp_halos: tuple[jax.Array, jax.Array] | None,
    is_compute: jax.Array,
    species_params: jax.Array,
    inv_dv: float,
) -> jax.Array:
    """In-place dynamic induction accumulation on retained pre-dynamic RHS (CUDA or CPU)."""
    dummy = jnp.zeros((1,), dtype=jnp.float64)
    vp_lo, vp_hi = (dummy, dummy) if vp_halos is None else vp_halos
    all_args = (pre_rhs, f, epar, vp_lo, vp_hi, is_compute, species_params)
    in_layouts = tuple(c_layout(a.ndim) for a in all_args)
    out_type = jax.ShapeDtypeStruct(pre_rhs.shape, pre_rhs.dtype)
    call = jax.ffi.ffi_call(
        "genejax_finish_rhs",
        out_type,
        input_layouts=in_layouts,
        output_layouts=c_layout(pre_rhs.ndim),
        input_output_aliases={0: 0},
    )
    return call(
        *all_args,
        has_vp_halos=np.int64(int(vp_halos is not None)),
        inv_dv=np.float64(float(inv_dv)),
    )
