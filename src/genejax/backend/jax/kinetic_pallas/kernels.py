"""Native JAX Pallas-Triton fused kinetic, Ohm, and dynamic-induction GPU kernels.

100% Python/JAX (zero C++, zero CUDA, zero FFI). Supports:
- Native (4 forward CSR maps) and skew-symmetric (4 forward + 4 transpose CSR maps) stencils.
- All parallelism axes: phi, species, vp (with vp halos), mu, and rz (with 1-ring ghost rows).
- All 11 stage modes: rhs, ohm, ohm_cached, ferk4 (first/advance/final), lsrk (first/residual/
  first_fused/stage_fused/host_plane), plus in-place finish_rhs and Pallas 2D field packing.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

try:
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as pltriton

    _HAS_PALLAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only or legacy jax installs
    pl = None  # type: ignore[assignment]
    pltriton = None  # type: ignore[assignment]
    _HAS_PALLAS_TRITON = False

# Stage mode identifiers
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
MODE_LSRK_HOST_PLANE = 10


def pallas_kinetic_available() -> bool:
    """Return True when JAX Pallas-Triton is available on an active GPU backend."""
    if not _HAS_PALLAS_TRITON:
        return False
    try:
        devices = jax.local_devices()
    except Exception:
        return False
    return bool(devices) and devices[0].platform == "gpu"


def _choose_tile_config(v_size: int) -> tuple[int, int]:
    """Select power-of-2 velocity tile ``(block_v, num_warps)`` for optimal vector loads."""
    if v_size <= 16:
        return 16, 1
    if v_size <= 32:
        return 32, 2
    if v_size <= 64:
        return 64, 2
    if v_size <= 128:
        return 128, 2
    if v_size <= 256:
        return 256, 4
    return 512, 4


def _padded_velocity_tables(
    vp: jax.Array, mu: jax.Array, block_v: int, n_v_tiles: int
) -> tuple[jax.Array, jax.Array]:
    """Build flat ``(n_v_tiles * block_v,)`` velocity coordinate tables for coalesced loads."""
    n_vp = int(vp.shape[0])
    n_mu = int(mu.shape[0])
    v_size = n_vp * n_mu
    pad_v = n_v_tiles * block_v
    vp_flat = jnp.repeat(vp, n_mu)
    mu_flat = jnp.tile(mu, n_vp)
    if pad_v > v_size:
        pad = pad_v - v_size
        vp_flat = jnp.pad(vp_flat, (0, pad))
        mu_flat = jnp.pad(mu_flat, (0, pad))
    return vp_flat, mu_flat


def prepare_fields_packed_pallas(
    field: jax.Array,
    field_halos: tuple[jax.Array, jax.Array],
    epar: jax.Array | None,
    packed_static: dict[str, jax.Array],
    psolvers: dict[str, Any],
    *,
    with_bpar: bool,
    with_nlin_polarization: bool,
    use_skew: bool = False,
) -> jax.Array:
    """Fused Pallas-Triton 2D field packer producing ``(n_phi, 17, n_mesh)``."""
    lower, upper = field_halos
    field_all = jnp.concatenate((lower, field, upper), axis=0)  # (n_phi+4, n_mesh, 3)
    n_phi = int(field.shape[0])
    n_all = n_phi + 4
    n_mesh = int(field.shape[1])
    geom = packed_static["geom"]
    neighbors = packed_static["neighbors"]
    use_padded = (not use_skew) and ("map_idx_0" in packed_static)
    if use_padded:
        mi0, mi1, mi2, mi3 = (packed_static[f"map_idx_{d}"] for d in range(4))
        mw0, mw1, mw2, mw3 = (packed_static[f"map_w_{d}"] for d in range(4))
        max_nnz = int(mi0.shape[1])
    else:
        csr_indptr = packed_static["csr_indptr"]
        csr_indices = packed_static["csr_indices"]
        csr_data = packed_static["csr_data"]
        max_nnz = 0

    prefac_cd_xz = float(psolvers["prefac_cd_xz"])
    prefac_h2 = float(psolvers.get("prefac_h2", 0.0))
    bm = 128
    n_m_blocks = (n_mesh + bm - 1) // bm
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    cparams = pltriton.CompilerParams(num_warps=4, num_stages=2)

    phi_all = field_all[..., 0]
    apar_all = field_all[..., 1]
    bpar_all = field_all[..., 2] if with_bpar else jnp.zeros_like(phi_all)
    epar_c = jnp.zeros((n_phi, n_mesh), dtype=field.dtype) if epar is None else epar

    if with_nlin_polarization:
        def _h2_kernel(phi_ref, nb_ref, geom_ref, h2_ref):
            mb = pl.program_id(0)
            k = pl.program_id(1)
            i = mb * bm + jnp.arange(bm, dtype=jnp.int32)
            mask = i < n_mesh
            im = jnp.where(mask, i, 0)
            p_xm1 = pltriton.load(phi_ref.at[k, pltriton.load(nb_ref.at[im, 1], mask=mask, other=0)], mask=mask, other=0.0)
            p_xp1 = pltriton.load(phi_ref.at[k, pltriton.load(nb_ref.at[im, 2], mask=mask, other=0)], mask=mask, other=0.0)
            p_zm1 = pltriton.load(phi_ref.at[k, pltriton.load(nb_ref.at[im, 5], mask=mask, other=0)], mask=mask, other=0.0)
            p_zp1 = pltriton.load(phi_ref.at[k, pltriton.load(nb_ref.at[im, 6], mask=mask, other=0)], mask=mask, other=0.0)
            dx = prefac_cd_xz * 0.5 * (p_xp1 - p_xm1)
            dz = prefac_cd_xz * 0.5 * (p_zp1 - p_zm1)
            abs_b = pltriton.load(geom_ref.at[im, 1], mask=mask, other=1.0)
            h2 = -prefac_h2 * (dx * dx + dz * dz) / (2.0 * abs_b * abs_b)
            pltriton.store(h2_ref.at[k, pl.ds(mb * bm, bm)], h2, mask=mask)

        h2_all = pl.pallas_call(
            _h2_kernel,
            grid=(n_m_blocks, n_all),
            in_specs=[any_spec] * 3,
            out_specs=any_spec,
            out_shape=jax.ShapeDtypeStruct((n_all, n_mesh), jnp.float64),
            compiler_params=cparams,
        )(phi_all, neighbors, geom)
    else:
        h2_all = jnp.zeros_like(phi_all)

    f4_all = jnp.stack((phi_all, apar_all, bpar_all, h2_all), axis=0)  # (4, n_all, n_mesh)

    # One block per (mesh_row_group, k): scalar CSR loops over 1-element rows when skew or small,
    # vectorized BM=128 over mesh rows using per-row CSR lengths.
    # For arbitrary per-row CSR lengths across BM rows, run 1 thread block per mesh row (or BM=1
    # over 16 channels)? Better: use max_len across the 128-row tile via while_loop, OR pad per-row.
    # Cleanest & fastest: 1D CSR per-row loop on BM=64 rows where each lane tracks its own q < en!
    def _pack17_kernel(f4_ref, epar_ref, geom_ref, nb_ref, *map_and_out):
        if use_padded:
            mi0_r, mi1_r, mi2_r, mi3_r, mw0_r, mw1_r, mw2_r, mw3_r, out_ref = map_and_out
            mi_refs = (mi0_r, mi1_r, mi2_r, mi3_r)
            mw_refs = (mw0_r, mw1_r, mw2_r, mw3_r)
        else:
            indptr_ref, idx_ref, dat_ref, out_ref = map_and_out
        mb = pl.program_id(0)
        k = pl.program_id(1)
        ka = k + 2
        i = mb * bm + jnp.arange(bm, dtype=jnp.int32)
        mask = i < n_mesh
        im = jnp.where(mask, i, 0)

        nb_xm2 = pltriton.load(nb_ref.at[im, 0], mask=mask, other=0)
        nb_xm1 = pltriton.load(nb_ref.at[im, 1], mask=mask, other=0)
        nb_xp1 = pltriton.load(nb_ref.at[im, 2], mask=mask, other=0)
        nb_xp2 = pltriton.load(nb_ref.at[im, 3], mask=mask, other=0)
        nb_zm2 = pltriton.load(nb_ref.at[im, 4], mask=mask, other=0)
        nb_zm1 = pltriton.load(nb_ref.at[im, 5], mask=mask, other=0)
        nb_zp1 = pltriton.load(nb_ref.at[im, 6], mask=mask, other=0)
        nb_zp2 = pltriton.load(nb_ref.at[im, 7], mask=mask, other=0)

        cd_mm = pltriton.load(geom_ref.at[im, 13], mask=mask, other=0.0)
        cd_m = pltriton.load(geom_ref.at[im, 14], mask=mask, other=0.0)
        cd_o = pltriton.load(geom_ref.at[im, 15], mask=mask, other=0.0)
        cd_p = pltriton.load(geom_ref.at[im, 16], mask=mask, other=0.0)
        cd_pp = pltriton.load(geom_ref.at[im, 17], mask=mask, other=0.0)
        skw_post = pltriton.load(geom_ref.at[im, 23], mask=mask, other=0.0) if use_skew else 0.0

        def _csr_map_y(ch, k_src, d_id):
            if use_padded:
                mi_r = mi_refs[d_id]
                mw_r = mw_refs[d_id]

                def _q_pad(q, acc):
                    col = pltriton.load(mi_r.at[im, q], mask=mask, other=0)
                    w = pltriton.load(mw_r.at[im, q], mask=mask, other=0.0)
                    val = pltriton.load(f4_ref.at[ch, k_src, col], mask=mask, other=0.0)
                    return acc + w * val

                return jax.lax.fori_loop(0, max_nnz, _q_pad, jnp.zeros((bm,), dtype=jnp.float64))

            st = pltriton.load(indptr_ref.at[d_id, im], mask=mask, other=0)
            en = pltriton.load(indptr_ref.at[d_id, im + 1], mask=mask, other=0)
            max_len = jnp.max(jnp.where(mask, en - st, 0))

            def _body(off, acc):
                q = st + off
                active = mask & (q < en)
                qs = jnp.where(active, q, 0)
                col = pltriton.load(idx_ref.at[qs], mask=active, other=0)
                w = pltriton.load(dat_ref.at[qs], mask=active, other=0.0)
                val = pltriton.load(f4_ref.at[ch, k_src, col], mask=active, other=0.0)
                return acc + w * val

            return jax.lax.fori_loop(0, max_len, _body, jnp.zeros((bm,), dtype=jnp.float64))

        def _xz_and_y(ch):
            fc = pltriton.load(f4_ref.at[ch, ka, pl.ds(mb * bm, bm)], mask=mask, other=0.0)
            xm2 = pltriton.load(f4_ref.at[ch, ka, nb_xm2], mask=mask, other=0.0)
            xm1 = pltriton.load(f4_ref.at[ch, ka, nb_xm1], mask=mask, other=0.0)
            xp1 = pltriton.load(f4_ref.at[ch, ka, nb_xp1], mask=mask, other=0.0)
            xp2 = pltriton.load(f4_ref.at[ch, ka, nb_xp2], mask=mask, other=0.0)
            zm2 = pltriton.load(f4_ref.at[ch, ka, nb_zm2], mask=mask, other=0.0)
            zm1 = pltriton.load(f4_ref.at[ch, ka, nb_zm1], mask=mask, other=0.0)
            zp1 = pltriton.load(f4_ref.at[ch, ka, nb_zp1], mask=mask, other=0.0)
            zp2 = pltriton.load(f4_ref.at[ch, ka, nb_zp2], mask=mask, other=0.0)
            dx = prefac_cd_xz * (-xp2 / 12.0 + 2.0 * xp1 / 3.0 - 2.0 * xm1 / 3.0 + xm2 / 12.0)
            dz = prefac_cd_xz * (-zp2 / 12.0 + 2.0 * zp1 / 3.0 - 2.0 * zm1 / 3.0 + zm2 / 12.0)
            dy = (
                cd_o * fc
                + cd_mm * _csr_map_y(ch, ka - 2, 0)
                + cd_m * _csr_map_y(ch, ka - 1, 1)
                + cd_p * _csr_map_y(ch, ka + 1, 2)
                + cd_pp * _csr_map_y(ch, ka + 2, 3)
            )
            if use_skew:
                tr = (
                    _csr_map_y(ch, ka + 2, 4)
                    + _csr_map_y(ch, ka + 1, 5)
                    + _csr_map_y(ch, ka - 1, 6)
                    + _csr_map_y(ch, ka - 2, 7)
                )
                dy = 0.5 * (dy - cd_o * fc - skw_post * tr)
            return fc, dx, dy, dz

        phi_c, dphidx, dphidy, dphidz = _xz_and_y(0)
        apar_c, dadx, dady, dadz = _xz_and_y(1)
        epar_v = pltriton.load(epar_ref.at[k, pl.ds(mb * bm, bm)], mask=mask, other=0.0)
        pltriton.store(out_ref.at[k, 0, pl.ds(mb * bm, bm)], phi_c, mask=mask)
        pltriton.store(out_ref.at[k, 1, pl.ds(mb * bm, bm)], apar_c, mask=mask)
        pltriton.store(out_ref.at[k, 4, pl.ds(mb * bm, bm)], epar_v, mask=mask)
        pltriton.store(out_ref.at[k, 5, pl.ds(mb * bm, bm)], dphidx, mask=mask)
        pltriton.store(out_ref.at[k, 6, pl.ds(mb * bm, bm)], dphidy, mask=mask)
        pltriton.store(out_ref.at[k, 7, pl.ds(mb * bm, bm)], dphidz, mask=mask)
        pltriton.store(out_ref.at[k, 8, pl.ds(mb * bm, bm)], dadx, mask=mask)
        pltriton.store(out_ref.at[k, 9, pl.ds(mb * bm, bm)], dady, mask=mask)
        pltriton.store(out_ref.at[k, 10, pl.ds(mb * bm, bm)], dadz, mask=mask)

        z = jnp.zeros((bm,), dtype=jnp.float64)
        if with_bpar:
            bpar_c, dbpdx, dbpdy, dbpdz = _xz_and_y(2)
            pltriton.store(out_ref.at[k, 2, pl.ds(mb * bm, bm)], bpar_c, mask=mask)
            pltriton.store(out_ref.at[k, 11, pl.ds(mb * bm, bm)], dbpdx, mask=mask)
            pltriton.store(out_ref.at[k, 12, pl.ds(mb * bm, bm)], dbpdy, mask=mask)
            pltriton.store(out_ref.at[k, 13, pl.ds(mb * bm, bm)], dbpdz, mask=mask)
        else:
            pltriton.store(out_ref.at[k, 2, pl.ds(mb * bm, bm)], z, mask=mask)
            pltriton.store(out_ref.at[k, 11, pl.ds(mb * bm, bm)], z, mask=mask)
            pltriton.store(out_ref.at[k, 12, pl.ds(mb * bm, bm)], z, mask=mask)
            pltriton.store(out_ref.at[k, 13, pl.ds(mb * bm, bm)], z, mask=mask)

        if with_nlin_polarization:
            h2_c, dh2dx, dh2dy, dh2dz = _xz_and_y(3)
            pltriton.store(out_ref.at[k, 3, pl.ds(mb * bm, bm)], h2_c, mask=mask)
            pltriton.store(out_ref.at[k, 14, pl.ds(mb * bm, bm)], dh2dx, mask=mask)
            pltriton.store(out_ref.at[k, 15, pl.ds(mb * bm, bm)], dh2dy, mask=mask)
            pltriton.store(out_ref.at[k, 16, pl.ds(mb * bm, bm)], dh2dz, mask=mask)
        else:
            pltriton.store(out_ref.at[k, 3, pl.ds(mb * bm, bm)], z, mask=mask)
            pltriton.store(out_ref.at[k, 14, pl.ds(mb * bm, bm)], z, mask=mask)
            pltriton.store(out_ref.at[k, 15, pl.ds(mb * bm, bm)], z, mask=mask)
            pltriton.store(out_ref.at[k, 16, pl.ds(mb * bm, bm)], z, mask=mask)

    map_args = (mi0, mi1, mi2, mi3, mw0, mw1, mw2, mw3) if use_padded else (csr_indptr, csr_indices, csr_data)
    return pl.pallas_call(
        _pack17_kernel,
        grid=(n_m_blocks, n_phi),
        in_specs=[any_spec] * (4 + len(map_args)),
        out_specs=any_spec,
        out_shape=jax.ShapeDtypeStruct((n_phi, 17, n_mesh), jnp.float64),
        compiler_params=cparams,
    )(f4_all, epar_c, geom, neighbors, *map_args)


def call_finish_rhs_pallas(
    pre_rhs: jax.Array,
    f: jax.Array,
    epar: jax.Array,
    vp_halos: tuple[jax.Array, jax.Array] | None,
    is_compute: jax.Array,
    species_params: jax.Array,
    inv_dv: float,
) -> jax.Array:
    """In-place Pallas-Triton dynamic induction update (donates ``pre_rhs``)."""
    n_phi, n_sp, n_mesh, n_vp, n_mu = (int(x) for x in f.shape)
    v_size = n_vp * n_mu
    block_v, num_warps = _choose_tile_config(v_size)
    n_v_tiles = (v_size + block_v - 1) // block_v
    has_vp_halos = vp_halos is not None

    pre_flat = pre_rhs.reshape((n_phi, n_sp, n_mesh, v_size))
    f_flat = f.reshape((n_phi, n_sp, n_mesh, v_size))
    if has_vp_halos:
        vp_lo = vp_halos[0].reshape((n_phi, n_sp, n_mesh, 2 * n_mu))
        vp_hi = vp_halos[1].reshape((n_phi, n_sp, n_mesh, 2 * n_mu))
    else:
        vp_lo = jnp.zeros((1, 1, 1, 1), dtype=f.dtype)
        vp_hi = jnp.zeros((1, 1, 1, 1), dtype=f.dtype)

    def _finish_kernel(
        pre_ref, f_ref, epar_ref, vp_lo_ref, vp_hi_ref, is_comp_ref, sp_ref, out_ref
    ):
        i = pl.program_id(0)
        vt = pl.program_id(1)
        ksp = pl.program_id(2)
        k = ksp // n_sp
        sp = ksp - k * n_sp
        v_base = vt * block_v
        v = v_base + jnp.arange(block_v, dtype=jnp.int32)
        mask = v < v_size

        is_comp = is_comp_ref[i]

        def _noop():
            return None

        def _update():
            v_m2 = v - 2 * n_mu
            v_m1 = v - n_mu
            v_p1 = v + n_mu
            v_p2 = v + 2 * n_mu
            fm2 = pltriton.load(f_ref.at[k, sp, i, v_m2], mask=(v_m2 >= 0) & mask, other=0.0)
            fm1 = pltriton.load(f_ref.at[k, sp, i, v_m1], mask=(v_m1 >= 0) & mask, other=0.0)
            fp1 = pltriton.load(f_ref.at[k, sp, i, v_p1], mask=(v_p1 < v_size), other=0.0)
            fp2 = pltriton.load(f_ref.at[k, sp, i, v_p2], mask=(v_p2 < v_size), other=0.0)
            if has_vp_halos:
                h_m2 = pltriton.load(
                    vp_lo_ref.at[k, sp, i, jnp.clip(v, 0, 2 * n_mu - 1)],
                    mask=(v < 2 * n_mu) & mask,
                    other=0.0,
                )
                h_m1 = pltriton.load(
                    vp_lo_ref.at[k, sp, i, jnp.clip(v + n_mu, 0, 2 * n_mu - 1)],
                    mask=(v < n_mu) & mask,
                    other=0.0,
                )
                h_p1 = pltriton.load(
                    vp_hi_ref.at[k, sp, i, jnp.clip(v - (v_size - n_mu), 0, 2 * n_mu - 1)],
                    mask=(v >= v_size - n_mu) & mask,
                    other=0.0,
                )
                h_p2 = pltriton.load(
                    vp_hi_ref.at[k, sp, i, jnp.clip(v - (v_size - 2 * n_mu), 0, 2 * n_mu - 1)],
                    mask=(v >= v_size - 2 * n_mu) & mask,
                    other=0.0,
                )
                fm2 = jnp.where(v >= 2 * n_mu, fm2, h_m2)
                fm1 = jnp.where(v >= n_mu, fm1, h_m1)
                fp1 = jnp.where(v < v_size - n_mu, fp1, h_p1)
                fp2 = jnp.where(v < v_size - 2 * n_mu, fp2, h_p2)

            dfdvp = inv_dv * (
                -fp2 * (1.0 / 12.0) + fp1 * (2.0 / 3.0) - fm1 * (2.0 / 3.0) + fm2 * (1.0 / 12.0)
            )
            mass = sp_ref[sp, 0]
            charge = sp_ref[sp, 1]
            temp_scaling = sp_ref[sp, 2]
            pf = (charge / jnp.sqrt(2.0 * mass * temp_scaling)) * epar_ref[k, i] * is_comp
            cur = pltriton.load(pre_ref.at[k, sp, i, pl.ds(v_base, block_v)], mask=mask, other=0.0)
            pltriton.store(
                out_ref.at[k, sp, i, pl.ds(v_base, block_v)],
                cur + pf * dfdvp,
                mask=mask,
                eviction_policy="evict_first",
            )

        jax.lax.cond(is_comp == 0.0, _noop, _update)

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    out = pl.pallas_call(
        _finish_kernel,
        grid=(n_mesh, n_v_tiles, n_phi * n_sp),
        in_specs=[any_spec] * 7,
        out_specs=any_spec,
        out_shape=jax.ShapeDtypeStruct(pre_flat.shape, pre_flat.dtype),
        input_output_aliases={0: 0},
        compiler_params=pltriton.CompilerParams(num_warps=num_warps, num_stages=2),
    )(pre_flat, f_flat, epar, vp_lo, vp_hi, is_compute, species_params)
    return out.reshape(pre_rhs.shape)


def _emit_row_stage(
    *,
    mode: int,
    n_mesh: int,
    n_vp: int,
    n_mu: int,
    block_v: int,
    global_n_sp: int,
    flags: dict[str, bool],
    use_skew: bool,
    has_vp_halos: bool,
    has_ghosts: bool,
    include_induction: bool,
    is_first: bool,
    is_last: bool,
    f_mm_ref,
    f_m_ref,
    f_c_ref,
    f_p_ref,
    f_pp_ref,
    g_mm_ref,
    g_m_ref,
    g_c_ref,
    g_p_ref,
    g_pp_ref,
    k_mm,
    k_m,
    k_c,
    k_p,
    k_pp,
    k_fld,
    k_out,
    k_aux_out,
    sp,
    i,
    vt,
    geom_ref,
    nb_ref,
    fld_ref,
    coll_ref,
    sp_ref,
    sc_ref,
    csr_indptr_ref,
    csr_indices_ref,
    csr_data_ref,
    padded_refs=None,
    max_nnz: int = 0,
    vp_ref,
    mu_ref,
    vp_lo_ref,
    vp_hi_ref,
    out0_ref,
    out1_ref,
    orig_ref,
    ohm_vw_ref,
    ohm_sp_ref,
    ohm_lam_ref,
    ohm_b_ref,
) -> None:
    """Register-diet Pallas-Triton body evaluating one ``(k, sp, i, vt)`` velocity tile."""
    v_size = n_vp * n_mu
    v_base = vt * block_v
    v = v_base + jnp.arange(block_v, dtype=jnp.int32)
    mask = v < v_size
    is_comp = geom_ref[i, 0]

    with_hyp_xz = bool(flags["with_hyp_xz"])
    with_hyp_vp = bool(flags["with_hyp_vp"])
    with_hyp_y = bool(flags["with_hyp_y"])
    with_buffer = bool(flags["with_buffer_diffusion"])
    with_bpar = bool(flags["with_bpar"])
    with_em_flutter = bool(flags["with_em_flutter"])

    def _load_f(f_own, f_gh, k_idx, col):
        if has_ghosts:
            is_gh = col >= n_mesh
            c_own = jnp.where(is_gh, 0, col)
            c_gh = jnp.where(is_gh, col - n_mesh, 0)
            v_own = pltriton.load(
                f_own.at[k_idx, sp, c_own, pl.ds(v_base, block_v)],
                mask=(~is_gh) & mask,
                other=0.0,
            )
            v_gh = pltriton.load(
                f_gh.at[k_idx, sp, c_gh, pl.ds(v_base, block_v)],
                mask=is_gh & mask,
                other=0.0,
            )
            return jnp.where(is_gh, v_gh, v_own)
        return pltriton.load(
            f_own.at[k_idx, sp, col, pl.ds(v_base, block_v)], mask=mask, other=0.0
        )

    def _zero_row():
        z = jnp.zeros((block_v,), dtype=jnp.float64)
        if mode == MODE_RHS or mode == MODE_LSRK_FIRST:
            pltriton.store(
                out0_ref.at[k_out, sp, i, pl.ds(v_base, block_v)],
                z,
                mask=mask,
                eviction_policy="evict_first",
            )
        elif mode == MODE_OHM:
            ohm_lam_ref[k_fld, sp, i, vt] = 0.0
            ohm_b_ref[k_fld, sp, i, vt] = 0.0
        elif mode == MODE_OHM_CACHED:
            pltriton.store(
                out0_ref.at[k_out, sp, i, pl.ds(v_base, block_v)],
                z,
                mask=mask,
                eviction_policy="evict_first",
            )
            ohm_lam_ref[k_fld, sp, i, vt] = 0.0
            ohm_b_ref[k_fld, sp, i, vt] = 0.0
        elif mode == MODE_FERK4_FIRST:
            f0 = pltriton.load(f_c_ref.at[k_c, sp, i, pl.ds(v_base, block_v)], mask=mask, other=0.0)
            pltriton.store(out0_ref.at[k_out, sp, i, pl.ds(v_base, block_v)], f0, mask=mask, eviction_policy="evict_first")
            pltriton.store(out1_ref.at[k_aux_out, sp, i, pl.ds(v_base, block_v)], f0, mask=mask, eviction_policy="evict_first")
        elif mode == MODE_FERK4_ADVANCE:
            orig_v = pltriton.load(orig_ref.at[k_fld, sp, i, pl.ds(v_base, block_v)], mask=mask, other=0.0)
            pltriton.store(out1_ref.at[k_aux_out, sp, i, pl.ds(v_base, block_v)], orig_v, mask=mask, eviction_policy="evict_first")
        elif mode == MODE_FERK4_FINAL:
            pass
        elif mode == MODE_LSRK_RESIDUAL:
            a_sc = sc_ref[6]
            r_old = pltriton.load(out0_ref.at[k_out, sp, i, pl.ds(v_base, block_v)], mask=mask, other=0.0)
            pltriton.store(out0_ref.at[k_out, sp, i, pl.ds(v_base, block_v)], a_sc * r_old, mask=mask, eviction_policy="evict_first")
        elif mode == MODE_LSRK_FIRST_FUSED:
            f0 = pltriton.load(f_c_ref.at[k_c, sp, i, pl.ds(v_base, block_v)], mask=mask, other=0.0)
            pltriton.store(out0_ref.at[k_out, sp, i, pl.ds(v_base, block_v)], f0, mask=mask, eviction_policy="evict_first")
            pltriton.store(out1_ref.at[k_aux_out, sp, i, pl.ds(v_base, block_v)], z, mask=mask, eviction_policy="evict_first")
        elif mode == MODE_LSRK_STAGE_FUSED:
            a_sc = sc_ref[6]
            b_sc = sc_ref[7]
            f0 = pltriton.load(f_c_ref.at[k_c, sp, i, pl.ds(v_base, block_v)], mask=mask, other=0.0)
            r_old = pltriton.load(out1_ref.at[k_aux_out, sp, i, pl.ds(v_base, block_v)], mask=mask, other=0.0)
            r_new = a_sc * r_old
            if not is_last:
                pltriton.store(out1_ref.at[k_aux_out, sp, i, pl.ds(v_base, block_v)], r_new, mask=mask, eviction_policy="evict_first")
            pltriton.store(out0_ref.at[k_out, sp, i, pl.ds(v_base, block_v)], f0 + b_sc * r_new, mask=mask, eviction_policy="evict_first")
        elif mode == MODE_LSRK_HOST_PLANE:
            a_sc = sc_ref[6]
            b_sc = sc_ref[7]
            h_mode = sc_ref[9]
            f0 = pltriton.load(f_c_ref.at[k_c, sp, i, pl.ds(v_base, block_v)], mask=mask, other=0.0)
            if is_first:
                r_new = z
            else:
                r_new = jax.lax.cond(
                    h_mode == 1.0,
                    lambda: z,
                    lambda: a_sc
                    * pltriton.load(
                        out1_ref.at[0, sp, i, pl.ds(v_base, block_v)], mask=mask, other=0.0
                    ),
                )
            if not is_last:
                jax.lax.cond(
                    h_mode == 2.0,
                    lambda: None,
                    lambda: pltriton.store(
                        out1_ref.at[0, sp, i, pl.ds(v_base, block_v)],
                        r_new,
                        mask=mask,
                        eviction_policy="evict_first",
                    ),
                )
            pltriton.store(
                out0_ref.at[k_out, sp, i, pl.ds(v_base, block_v)],
                f0 + b_sc * r_new,
                mask=mask,
                eviction_policy="evict_first",
            )

    def _active_row():
        f0 = pltriton.load(f_c_ref.at[k_c, sp, i, pl.ds(v_base, block_v)], mask=mask, other=0.0)

        # ------------------------------------------------------------------
        # 1. Parallel CSR maps -> dfdy, rhs_acc (= hyp_y)
        # ------------------------------------------------------------------
        dfdy = geom_ref[i, 15] * f0
        rhs_acc = geom_ref[i, 20] * f0 if with_hyp_y else jnp.zeros((block_v,), dtype=jnp.float64)

        def _accum_csr(f_own, f_gh, k_idx, d_id):
            if padded_refs is not None and d_id < 4:
                mi_r = padded_refs[d_id]
                mw_r = padded_refs[4 + d_id]

                def _q_pad(q, acc):
                    col = mi_r[i, q]
                    w = mw_r[i, q]
                    return acc + w * _load_f(f_own, f_gh, k_idx, col)

                return jax.lax.fori_loop(
                    0, max_nnz, _q_pad, jnp.zeros((block_v,), dtype=jnp.float64)
                )

            st = csr_indptr_ref[d_id, i]
            en = csr_indptr_ref[d_id, i + 1]

            def _q_body(q, acc):
                col = csr_indices_ref[q]
                w = csr_data_ref[q]
                return acc + w * _load_f(f_own, f_gh, k_idx, col)

            return jax.lax.fori_loop(st, en, _q_body, jnp.zeros((block_v,), dtype=jnp.float64))

        m_tmp = _accum_csr(f_mm_ref, g_mm_ref, k_mm, 0)
        dfdy = dfdy + geom_ref[i, 13] * m_tmp
        if with_hyp_y:
            rhs_acc = rhs_acc + geom_ref[i, 18] * m_tmp

        m_tmp = _accum_csr(f_m_ref, g_m_ref, k_m, 1)
        dfdy = dfdy + geom_ref[i, 14] * m_tmp
        if with_hyp_y:
            rhs_acc = rhs_acc + geom_ref[i, 19] * m_tmp

        m_tmp = _accum_csr(f_p_ref, g_p_ref, k_p, 2)
        dfdy = dfdy + geom_ref[i, 16] * m_tmp
        if with_hyp_y:
            rhs_acc = rhs_acc + geom_ref[i, 21] * m_tmp

        m_tmp = _accum_csr(f_pp_ref, g_pp_ref, k_pp, 3)
        dfdy = dfdy + geom_ref[i, 17] * m_tmp
        if with_hyp_y:
            rhs_acc = -(rhs_acc + geom_ref[i, 22] * m_tmp)

        if use_skew:
            tr = (
                _accum_csr(f_pp_ref, g_pp_ref, k_pp, 4)
                + _accum_csr(f_p_ref, g_p_ref, k_p, 5)
                + _accum_csr(f_m_ref, g_m_ref, k_m, 6)
                + _accum_csr(f_mm_ref, g_mm_ref, k_mm, 7)
            )
            dfdy = 0.5 * (dfdy - geom_ref[i, 15] * f0 - geom_ref[i, 23] * tr)

        # ------------------------------------------------------------------
        # 2. RZ outer (+/-2) stencil
        # ------------------------------------------------------------------
        f_t1 = _load_f(f_c_ref, g_c_ref, k_c, nb_ref[i, 0])
        f_t2 = _load_f(f_c_ref, g_c_ref, k_c, nb_ref[i, 3])
        dfdx = (f_t1 - f_t2) * (1.0 / 12.0)
        hyp_xz = (f_t1 + f_t2 + 20.0 * f0) if with_hyp_xz else jnp.zeros((block_v,), dtype=jnp.float64)

        f_t1 = _load_f(f_c_ref, g_c_ref, k_c, nb_ref[i, 4])
        f_t2 = _load_f(f_c_ref, g_c_ref, k_c, nb_ref[i, 7])
        dfdz = (f_t1 - f_t2) * (1.0 / 12.0)
        if with_hyp_xz:
            hyp_xz = hyp_xz + f_t1 + f_t2

        # ------------------------------------------------------------------
        # 3. RZ inner (+/-1) + 1-diagonal-at-a-time Arakawa
        # ------------------------------------------------------------------
        nb1 = nb_ref[i, 1]
        nb2 = nb_ref[i, 2]
        nb5 = nb_ref[i, 5]
        nb6 = nb_ref[i, 6]

        f_xm1 = _load_f(f_c_ref, g_c_ref, k_c, nb1)
        f_xp1 = _load_f(f_c_ref, g_c_ref, k_c, nb2)
        f_zm1 = _load_f(f_c_ref, g_c_ref, k_c, nb5)
        f_zp1 = _load_f(f_c_ref, g_c_ref, k_c, nb6)

        dfdx = sc_ref[1] * (dfdx + (f_xp1 - f_xm1) * (2.0 / 3.0))
        dfdz = sc_ref[1] * (dfdz + (f_zp1 - f_zm1) * (2.0 / 3.0))
        if with_hyp_xz:
            hyp_xz = hyp_xz - 8.0 * (f_xm1 + f_xp1 + f_zm1 + f_zp1)
        if with_buffer:
            rhs_acc = rhs_acc + geom_ref[i, 12] * (f_xm1 + f_xp1 + f_zm1 + f_zp1 - 4.0 * f0)

        mass = sp_ref[sp, 0]
        charge = sp_ref[sp, 1]
        temp_scaling = sp_ref[sp, 2]
        prefac_bpar = sp_ref[sp, 3]
        em_flutter = sp_ref[sp, 4]
        rho_over_l = sc_ref[5]
        sqrt_2mt = jnp.sqrt(2.0 * mass * temp_scaling)
        pf_fl_xyz = em_flutter * jnp.sqrt(2.0 * temp_scaling / mass) * charge if with_em_flutter else 0.0
        pf_fl_vp = em_flutter * rho_over_l / sqrt_2mt if with_em_flutter else 0.0
        prefac_bps = sqrt_2mt * rho_over_l / charge
        prefac_orth = rho_over_l / charge
        prefac_par = 1.0 / sqrt_2mt

        def _z_scalars(nb_row):
            z0 = charge * fld_ref[k_fld, 0, nb_row] + mass * fld_ref[k_fld, 3, nb_row]
            zmu = (prefac_bpar * fld_ref[k_fld, 2, nb_row]) if with_bpar else 0.0
            zvp = -pf_fl_xyz * fld_ref[k_fld, 1, nb_row]
            return z0, zmu, zvp

        zx0_m, zxm_m, zxv_m = _z_scalars(nb1)
        zx0_p, zxm_p, zxv_p = _z_scalars(nb2)
        zz0_m, zzm_m, zzv_m = _z_scalars(nb5)
        zz0_p, zzm_p, zzv_p = _z_scalars(nb6)

        vp_val = pltriton.load(vp_ref.at[pl.ds(v_base, block_v)], mask=mask, other=0.0)
        mu_val = pltriton.load(mu_ref.at[pl.ds(v_base, block_v)], mask=mask, other=0.0)

        def _eval_z(a0, amu, avp):
            z = a0 + avp * vp_val
            if with_bpar:
                z = z + amu * mu_val
            return z

        arak = (
            _eval_z(zx0_p - zx0_m, zxm_p - zxm_m, zxv_p - zxv_m) * (f_zp1 - f_zm1)
            - _eval_z(zz0_p - zz0_m, zzm_p - zzm_m, zzv_p - zzv_m) * (f_xp1 - f_xm1)
        )

        nb8 = nb_ref[i, 8]
        f_d = _load_f(f_c_ref, g_c_ref, k_c, nb8)
        if with_hyp_xz:
            hyp_xz = hyp_xz + 2.0 * f_d
        zd0, zdm, zdv = _z_scalars(nb8)
        arak = arak + _eval_z(zx0_m - zz0_m, zxm_m - zzm_m, zxv_m - zzv_m) * f_d - _eval_z(zd0, zdm, zdv) * (f_xm1 - f_zm1)

        nb9 = nb_ref[i, 9]
        f_d = _load_f(f_c_ref, g_c_ref, k_c, nb9)
        if with_hyp_xz:
            hyp_xz = hyp_xz + 2.0 * f_d
        zd0, zdm, zdv = _z_scalars(nb9)
        arak = arak + _eval_z(zz0_p - zx0_m, zzm_p - zxm_m, zzv_p - zxv_m) * f_d - _eval_z(zd0, zdm, zdv) * (f_zp1 - f_xm1)

        nb10 = nb_ref[i, 10]
        f_d = _load_f(f_c_ref, g_c_ref, k_c, nb10)
        if with_hyp_xz:
            hyp_xz = hyp_xz + 2.0 * f_d
        zd0, zdm, zdv = _z_scalars(nb10)
        arak = arak + _eval_z(zz0_m - zx0_p, zzm_m - zxm_p, zzv_m - zxv_p) * f_d + _eval_z(zd0, zdm, zdv) * (f_xp1 - f_zm1)

        nb11 = nb_ref[i, 11]
        f_d = _load_f(f_c_ref, g_c_ref, k_c, nb11)
        if with_hyp_xz:
            hyp_xz = hyp_xz + 2.0 * f_d
            rhs_acc = rhs_acc - sc_ref[3] * hyp_xz
        zd0, zdm, zdv = _z_scalars(nb11)
        arak = arak + _eval_z(zx0_p - zz0_p, zxm_p - zzm_p, zxv_p - zzv_p) * f_d + _eval_z(zd0, zdm, zdv) * (f_zp1 - f_xp1)

        # ------------------------------------------------------------------
        # 4. Drifts (bx_adv + bs_adv)
        # ------------------------------------------------------------------
        abs_b = geom_ref[i, 1]
        curl_y = geom_ref[i, 2]
        inv_g = geom_ref[i, 3]
        gyx = geom_ref[i, 4]
        gyz = geom_ref[i, 5]
        dabs_dx = geom_ref[i, 6]
        dabs_dy = geom_ref[i, 7]
        dabs_dz = geom_ref[i, 8]
        dgyxdy = geom_ref[i, 9]
        dgyzdy = geom_ref[i, 10]
        dgyz_diff = geom_ref[i, 11]

        epar_v = fld_ref[k_fld, 4, i]
        dadx = fld_ref[k_fld, 8, i]
        dady = fld_ref[k_fld, 9, i]
        dadz = fld_ref[k_fld, 10, i]

        ghx0 = charge * fld_ref[k_fld, 5, i] + mass * fld_ref[k_fld, 14, i]
        ghy0 = charge * fld_ref[k_fld, 6, i] + mass * fld_ref[k_fld, 15, i]
        ghz0 = charge * fld_ref[k_fld, 7, i] + mass * fld_ref[k_fld, 16, i]
        ghx_mu = temp_scaling * dabs_dx + (prefac_bpar * fld_ref[k_fld, 11, i] if with_bpar else 0.0)
        ghy_mu = temp_scaling * dabs_dy + (prefac_bpar * fld_ref[k_fld, 12, i] if with_bpar else 0.0)
        ghz_mu = temp_scaling * dabs_dz + (prefac_bpar * fld_ref[k_fld, 13, i] if with_bpar else 0.0)

        grad_h_y_fl = (ghy0 + mu_val * ghy_mu) - (pf_fl_xyz * dady) * vp_val
        pb = sc_ref[0] * arak
        pb = pb - dfdz * (-mu_val * (temp_scaling * dabs_dx) + gyx * grad_h_y_fl)
        pb = pb - dfdx * (mu_val * (temp_scaling * dabs_dz) - gyz * grad_h_y_fl)
        pb = pb - dfdy * (
            -gyx * ((ghz0 + mu_val * ghz_mu) - (pf_fl_xyz * dadz) * vp_val)
            + gyz * ((ghx0 + mu_val * ghx_mu) - (pf_fl_xyz * dadx) * vp_val)
        )
        adv = pb * (inv_g * prefac_orth) + (
            (-2.0 * prefac_par * abs_b) * dfdy * vp_val
            + (2.0 * prefac_orth) * (vp_val * vp_val) * (
                -dgyzdy * dfdx + dgyz_diff * dfdy + dgyxdy * dfdz
            )
        ) * temp_scaling

        # ------------------------------------------------------------------
        # 5. 4th-order vp stencil (unit-stride + optional vp halos)
        # ------------------------------------------------------------------
        v_m2 = v - 2 * n_mu
        v_m1 = v - n_mu
        v_p1 = v + n_mu
        v_p2 = v + 2 * n_mu
        fm2 = pltriton.load(f_c_ref.at[k_c, sp, i, v_m2], mask=(v_m2 >= 0) & mask, other=0.0)
        fm1 = pltriton.load(f_c_ref.at[k_c, sp, i, v_m1], mask=(v_m1 >= 0) & mask, other=0.0)
        fp1 = pltriton.load(f_c_ref.at[k_c, sp, i, v_p1], mask=(v_p1 < v_size), other=0.0)
        fp2 = pltriton.load(f_c_ref.at[k_c, sp, i, v_p2], mask=(v_p2 < v_size), other=0.0)
        if has_vp_halos:
            h_m2 = pltriton.load(
                vp_lo_ref.at[k_fld, sp, i, jnp.clip(v, 0, 2 * n_mu - 1)],
                mask=(v < 2 * n_mu) & mask,
                other=0.0,
            )
            h_m1 = pltriton.load(
                vp_lo_ref.at[k_fld, sp, i, jnp.clip(v + n_mu, 0, 2 * n_mu - 1)],
                mask=(v < n_mu) & mask,
                other=0.0,
            )
            h_p1 = pltriton.load(
                vp_hi_ref.at[k_fld, sp, i, jnp.clip(v - (v_size - n_mu), 0, 2 * n_mu - 1)],
                mask=(v >= v_size - n_mu) & mask,
                other=0.0,
            )
            h_p2 = pltriton.load(
                vp_hi_ref.at[k_fld, sp, i, jnp.clip(v - (v_size - 2 * n_mu), 0, 2 * n_mu - 1)],
                mask=(v >= v_size - 2 * n_mu) & mask,
                other=0.0,
            )
            fm2 = jnp.where(v >= 2 * n_mu, fm2, h_m2)
            fm1 = jnp.where(v >= n_mu, fm1, h_m1)
            fp1 = jnp.where(v < v_size - n_mu, fp1, h_p1)
            fp2 = jnp.where(v < v_size - 2 * n_mu, fp2, h_p2)

        dfdvp = sc_ref[2] * (-fp2 * (1.0 / 12.0) + fp1 * (2.0 / 3.0) - fm1 * (2.0 / 3.0) + fm2 * (1.0 / 12.0))
        if with_hyp_vp:
            rhs_acc = rhs_acc - sc_ref[4] * (fm2 - 4.0 * fm1 + 6.0 * f0 - 4.0 * fp1 + fp2)

        curv0 = -dgyzdy * ghx0 + dgyz_diff * ghy0 + dgyxdy * ghz0
        curv_mu = -dgyzdy * ghx_mu + dgyz_diff * ghy_mu + dgyxdy * ghz_mu
        fl_c_x = dadz - gyz * dady
        fl_c_z = gyx * dady - dadx
        fl_c_y = gyz * dadx - gyx * dadz
        fl0 = ghx0 * fl_c_x + ghz0 * fl_c_z + ghy0 * fl_c_y
        fl_mu = ghx_mu * fl_c_x + ghz_mu * fl_c_z + ghy_mu * fl_c_y

        vp_adv = (
            (prefac_par * abs_b) * (ghy0 + mu_val * ghy_mu)
            - prefac_orth * (curv0 + mu_val * curv_mu) * vp_val
            - (pf_fl_vp * inv_g) * (fl0 + mu_val * fl_mu)
        ) * dfdvp

        bps = abs_b + (prefac_bps * curl_y) * vp_val
        pre_rhs = ((adv + vp_adv) / bps + rhs_acc) * is_comp

        # ------------------------------------------------------------------
        # 6. BGK collisions + optional dynamic induction
        # ------------------------------------------------------------------
        absb_over_bps = abs_b / bps
        for beta in range(global_n_sp):
            nu = coll_ref[k_fld, sp, i, beta, 0]
            u_ab = coll_ref[k_fld, sp, i, beta, 1]
            inv_t = coll_ref[k_fld, sp, i, beta, 2]
            mfac = coll_ref[k_fld, sp, i, beta, 3]
            dv = vp_val - u_ab
            maxw = mfac * absb_over_bps * jnp.exp(-(dv * dv + abs_b * mu_val) * inv_t)
            pre_rhs = pre_rhs + (nu * is_comp) * (maxw - f0)

        rhs = pre_rhs + ((charge / sqrt_2mt) * epar_v * is_comp) * dfdvp if include_induction else pre_rhs

        # ------------------------------------------------------------------
        # 7. Mode-specialized output / Ohm reduction
        # ------------------------------------------------------------------
        if mode == MODE_RHS:
            pltriton.store(out0_ref.at[k_out, sp, i, pl.ds(v_base, block_v)], rhs, mask=mask, eviction_policy="evict_first")
        elif mode == MODE_OHM or mode == MODE_OHM_CACHED:
            if mode == MODE_OHM_CACHED:
                pltriton.store(out0_ref.at[k_out, sp, i, pl.ds(v_base, block_v)], pre_rhs, mask=mask, eviction_policy="evict_first")
            vw = pltriton.load(ohm_vw_ref.at[pl.ds(v_base, block_v)], mask=mask, other=0.0)
            ohm_lam_ps = ohm_sp_ref[sp, 0]
            ohm_b_ps = ohm_sp_ref[sp, 1]
            ohm_bps = ohm_sp_ref[sp, 2]
            vw2 = vw * vp_val
            sb = jnp.sum(jnp.where(mask, (ohm_b_ps * vw) * pre_rhs, 0.0))
            sbc = jnp.sum(jnp.where(mask, (ohm_b_ps * ohm_bps * vw2) * pre_rhs, 0.0))
            sl = jnp.sum(jnp.where(mask, (ohm_lam_ps * vw) * dfdvp, 0.0))
            slc = jnp.sum(jnp.where(mask, (ohm_lam_ps * ohm_bps * vw2) * dfdvp, 0.0))
            is_one = is_comp == 1.0
            ohm_lam_ref[k_fld, sp, i, vt] = jnp.where(is_one, abs_b * sl + curl_y * slc, 0.0)
            ohm_b_ref[k_fld, sp, i, vt] = jnp.where(is_one, abs_b * sb + curl_y * sbc, 0.0)
        elif mode == MODE_FERK4_FIRST:
            pltriton.store(out0_ref.at[k_out, sp, i, pl.ds(v_base, block_v)], f0 + sc_ref[6] * rhs, mask=mask, eviction_policy="evict_first")
            pltriton.store(out1_ref.at[k_aux_out, sp, i, pl.ds(v_base, block_v)], f0 + sc_ref[7] * rhs, mask=mask, eviction_policy="evict_first")
        elif mode == MODE_FERK4_ADVANCE:
            acc_v = pltriton.load(out0_ref.at[k_out, sp, i, pl.ds(v_base, block_v)], mask=mask, other=0.0)
            orig_v = pltriton.load(orig_ref.at[k_fld, sp, i, pl.ds(v_base, block_v)], mask=mask, other=0.0)
            pltriton.store(out0_ref.at[k_out, sp, i, pl.ds(v_base, block_v)], acc_v + sc_ref[6] * rhs, mask=mask, eviction_policy="evict_first")
            pltriton.store(out1_ref.at[k_aux_out, sp, i, pl.ds(v_base, block_v)], orig_v + sc_ref[7] * rhs, mask=mask, eviction_policy="evict_first")
        elif mode == MODE_FERK4_FINAL:
            acc_v = pltriton.load(out0_ref.at[k_out, sp, i, pl.ds(v_base, block_v)], mask=mask, other=0.0)
            pltriton.store(out0_ref.at[k_out, sp, i, pl.ds(v_base, block_v)], acc_v + sc_ref[6] * rhs, mask=mask, eviction_policy="evict_first")
        elif mode == MODE_LSRK_FIRST:
            pltriton.store(out0_ref.at[k_out, sp, i, pl.ds(v_base, block_v)], sc_ref[8] * rhs, mask=mask, eviction_policy="evict_first")
        elif mode == MODE_LSRK_RESIDUAL:
            r_old = pltriton.load(out0_ref.at[k_out, sp, i, pl.ds(v_base, block_v)], mask=mask, other=0.0)
            pltriton.store(out0_ref.at[k_out, sp, i, pl.ds(v_base, block_v)], sc_ref[6] * r_old + sc_ref[8] * rhs, mask=mask, eviction_policy="evict_first")
        elif mode == MODE_LSRK_FIRST_FUSED:
            r_new = sc_ref[8] * rhs
            pltriton.store(out1_ref.at[k_aux_out, sp, i, pl.ds(v_base, block_v)], r_new, mask=mask, eviction_policy="evict_first")
            pltriton.store(out0_ref.at[k_out, sp, i, pl.ds(v_base, block_v)], f0 + sc_ref[7] * r_new, mask=mask, eviction_policy="evict_first")
        elif mode == MODE_LSRK_STAGE_FUSED:
            r_old = pltriton.load(out1_ref.at[k_aux_out, sp, i, pl.ds(v_base, block_v)], mask=mask, other=0.0)
            r_new = sc_ref[6] * r_old + sc_ref[8] * rhs
            if not is_last:
                pltriton.store(out1_ref.at[k_aux_out, sp, i, pl.ds(v_base, block_v)], r_new, mask=mask, eviction_policy="evict_first")
            pltriton.store(out0_ref.at[k_out, sp, i, pl.ds(v_base, block_v)], f0 + sc_ref[7] * r_new, mask=mask, eviction_policy="evict_first")
        elif mode == MODE_LSRK_HOST_PLANE:
            h_mode = sc_ref[9]
            if is_first:
                r_new = sc_ref[8] * rhs
            else:
                r_new = jax.lax.cond(
                    h_mode == 1.0,
                    lambda: sc_ref[8] * rhs,
                    lambda: sc_ref[6]
                    * pltriton.load(
                        out1_ref.at[0, sp, i, pl.ds(v_base, block_v)], mask=mask, other=0.0
                    )
                    + sc_ref[8] * rhs,
                )
            if not is_last:
                jax.lax.cond(
                    h_mode == 2.0,
                    lambda: None,
                    lambda: pltriton.store(
                        out1_ref.at[0, sp, i, pl.ds(v_base, block_v)],
                        r_new,
                        mask=mask,
                        eviction_policy="evict_first",
                    ),
                )
            pltriton.store(
                out0_ref.at[k_out, sp, i, pl.ds(v_base, block_v)],
                f0 + sc_ref[7] * r_new,
                mask=mask,
                eviction_policy="evict_first",
            )

    jax.lax.cond(is_comp == 0.0, _zero_row, _active_row)


def _dummy_array(dtype=jnp.float64) -> jax.Array:
    return jnp.zeros((1, 1, 1, 1), dtype=dtype)


def call_kinetic_stage_pallas(
    *,
    mode: int,
    f: jax.Array,
    f_halos: tuple[jax.Array, jax.Array],
    vp_halos: tuple[jax.Array, jax.Array] | None,
    f_ghosts: tuple[jax.Array, jax.Array, jax.Array] | None,
    packed_static: dict[str, jax.Array],
    fields_packed: jax.Array,
    coll_params: jax.Array,
    species_params: jax.Array,
    vp: jax.Array,
    mu: jax.Array,
    scalars: jax.Array,
    flags: dict[str, bool],
    extra_args: tuple[jax.Array, ...] = (),
    is_last: bool = False,
    include_induction: bool = True,
    use_skew: bool = False,
) -> Any:
    """Execute a fused kinetic stage in native JAX Pallas-Triton."""
    n_phi, n_sp, n_mesh, n_vp, n_mu = (int(x) for x in f.shape)
    v_size = n_vp * n_mu
    global_n_sp = int(coll_params.shape[3])
    block_v, num_warps = _choose_tile_config(v_size)
    n_v_tiles = (v_size + block_v - 1) // block_v
    has_vp_halos = vp_halos is not None
    has_ghosts = f_ghosts is not None

    vp_flat, mu_flat = _padded_velocity_tables(vp, mu, block_v, n_v_tiles)
    f_flat = f.reshape((n_phi, n_sp, n_mesh, v_size))
    f_lo = f_halos[0].reshape((2, n_sp, n_mesh, v_size))
    f_hi = f_halos[1].reshape((2, n_sp, n_mesh, v_size))

    if has_vp_halos:
        vp_lo = vp_halos[0].reshape((n_phi, n_sp, n_mesh, 2 * n_mu))
        vp_hi = vp_halos[1].reshape((n_phi, n_sp, n_mesh, 2 * n_mu))
    else:
        vp_lo = _dummy_array(f.dtype)
        vp_hi = _dummy_array(f.dtype)

    if has_ghosts:
        n_ghost = int(f_ghosts[0].shape[2])
        g_flat = f_ghosts[0].reshape((n_phi, n_sp, n_ghost, v_size))
        g_lo = f_ghosts[1].reshape((2, n_sp, n_ghost, v_size))
        g_hi = f_ghosts[2].reshape((2, n_sp, n_ghost, v_size))
    else:
        g_flat = _dummy_array(f.dtype)
        g_lo = _dummy_array(f.dtype)
        g_hi = _dummy_array(f.dtype)

    # Unpack mode-specific extra arguments
    orig_flat = _dummy_array(f.dtype)
    ohm_vw_flat = jnp.zeros((n_v_tiles * block_v,), dtype=f.dtype)
    ohm_sp = jnp.zeros((n_sp, 3), dtype=f.dtype)
    if mode in (MODE_OHM, MODE_OHM_CACHED):
        ohm_vw_raw = extra_args[0].reshape((v_size,))
        pad_v = n_v_tiles * block_v
        ohm_vw_flat = jnp.pad(ohm_vw_raw, (0, pad_v - v_size)) if pad_v > v_size else ohm_vw_raw
        ohm_sp = extra_args[1]
    elif mode == MODE_FERK4_ADVANCE:
        orig_flat = extra_args[0].reshape((n_phi, n_sp, n_mesh, v_size))

    geom = packed_static["geom"]
    neighbors = packed_static["neighbors"]
    use_padded = (not use_skew) and (not has_ghosts) and ("map_idx_0" in packed_static)
    if use_padded:
        map_static = tuple(packed_static[f"map_idx_{d}"] for d in range(4)) + tuple(
            packed_static[f"map_w_{d}"] for d in range(4)
        )
        max_nnz = int(map_static[0].shape[1])
    else:
        map_static = (
            packed_static["csr_indptr"],
            packed_static["csr_indices"],
            packed_static["csr_data"],
        )
        max_nnz = 0

    common_static = (
        geom,
        neighbors,
        fields_packed,
        coll_params,
        species_params,
        scalars,
        vp_flat,
        mu_flat,
        vp_lo,
        vp_hi,
        orig_flat,
        ohm_vw_flat,
        ohm_sp,
        *map_static,
    )
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    cparams = pltriton.CompilerParams(num_warps=num_warps, num_stages=2)
    f_shape_flat = (n_phi, n_sp, n_mesh, v_size)
    mom_shape = (n_phi, n_sp, n_mesh, n_v_tiles)

    def _emit_common(
        f_mm_r, f_m_r, f_c_r, f_p_r, f_pp_r,
        g_mm_r, g_m_r, g_c_r, g_p_r, g_pp_r,
        k_mm, k_m, k_c, k_p, k_pp, k_fld, k_out, k_aux_out, sp, i, vt,
        s_refs, out0_r, out1_r, lam_r, b_r,
    ):
        (
            geom_r, nb_r, fld_r, coll_r, sp_r, sc_r,
            vp_r, mu_r, vplo_r, vphi_r,
            orig_r, ovw_r, osp_r,
        ) = s_refs[:13]
        map_refs = s_refs[13:]
        if use_padded:
            indptr_r = idx_r = dat_r = None
            padded_refs = map_refs
        else:
            indptr_r, idx_r, dat_r = map_refs
            padded_refs = None
        _emit_row_stage(
            mode=mode,
            n_mesh=n_mesh,
            n_vp=n_vp,
            n_mu=n_mu,
            block_v=block_v,
            global_n_sp=global_n_sp,
            flags=flags,
            use_skew=use_skew,
            has_vp_halos=has_vp_halos,
            has_ghosts=has_ghosts,
            include_induction=include_induction,
            is_first=False,
            is_last=is_last,
            f_mm_ref=f_mm_r, f_m_ref=f_m_r, f_c_ref=f_c_r, f_p_ref=f_p_r, f_pp_ref=f_pp_r,
            g_mm_ref=g_mm_r, g_m_ref=g_m_r, g_c_ref=g_c_r, g_p_ref=g_p_r, g_pp_ref=g_pp_r,
            k_mm=k_mm, k_m=k_m, k_c=k_c, k_p=k_p, k_pp=k_pp,
            k_fld=k_fld, k_out=k_out, k_aux_out=k_aux_out, sp=sp, i=i, vt=vt,
            geom_ref=geom_r, nb_ref=nb_r, fld_ref=fld_r, coll_ref=coll_r,
            sp_ref=sp_r, sc_ref=sc_r,
            csr_indptr_ref=indptr_r, csr_indices_ref=idx_r, csr_data_ref=dat_r,
            padded_refs=padded_refs, max_nnz=max_nnz,
            vp_ref=vp_r, mu_ref=mu_r, vp_lo_ref=vplo_r, vp_hi_ref=vphi_r,
            out0_ref=out0_r, out1_ref=out1_r, orig_ref=orig_r,
            ohm_vw_ref=ovw_r, ohm_sp_ref=osp_r, ohm_lam_ref=lam_r, ohm_b_ref=b_r,
        )

    # ----------------------------------------------------------------------
    # Case A: Donated-f in-place rolling modes (FERK4_ADVANCE, LSRK_*_FUSED)
    # ----------------------------------------------------------------------
    if mode in (MODE_FERK4_ADVANCE, MODE_LSRK_FIRST_FUSED, MODE_LSRK_STAGE_FUSED):
        if mode == MODE_FERK4_ADVANCE:
            # extra_args = (original, accumulated); out0 = acc (aliased), out1 = f_next (ring -> f)
            aux_buf = extra_args[1].reshape(f_shape_flat)
        elif mode == MODE_LSRK_FIRST_FUSED:
            # out0 = f_next (ring -> f), out1 = res (fresh)
            aux_buf = jax.lax.empty(f_shape_flat, f.dtype)
        else:
            # MODE_LSRK_STAGE_FUSED: extra_args = (residual,); out0 = f_next (ring -> f), out1 = res (aliased)
            aux_buf = extra_args[0].reshape(f_shape_flat)

        # Small n_phi (< 5): single launch reading f_all (no ring buffer needed!)
        if n_phi < 5:
            f_all = jnp.concatenate((f_lo, f_flat, f_hi), axis=0)
            g_all = jnp.concatenate((g_lo, g_flat, g_hi), axis=0) if has_ghosts else g_flat

            def _fused_small_kernel(f_dst_r, aux_r, f_all_r, g_all_r, *refs):
                s_refs = refs[: len(common_static)]
                out_f_r, out_aux_r = refs[len(common_static) :]
                i = pl.program_id(0)
                vt = pl.program_id(1)
                if n_sp == 1:
                    k = pl.program_id(2)
                    sp = 0
                else:
                    ksp = pl.program_id(2)
                    k = ksp // n_sp
                    sp = ksp - k * n_sp
                ka = k + 2
                if mode == MODE_FERK4_ADVANCE:
                    o0_r, o1_r = out_aux_r, out_f_r
                else:
                    o0_r, o1_r = out_f_r, out_aux_r
                _emit_common(
                    f_all_r, f_all_r, f_all_r, f_all_r, f_all_r,
                    g_all_r, g_all_r, g_all_r, g_all_r, g_all_r,
                    ka - 2, ka - 1, ka, ka + 1, ka + 2, k, k, k, sp, i, vt,
                    s_refs, o0_r, o1_r, None, None,
                )

            f_out, aux_out = pl.pallas_call(
                _fused_small_kernel,
                grid=(n_mesh, n_v_tiles, n_phi * n_sp),
                in_specs=[any_spec] * (4 + len(common_static)),
                out_specs=[any_spec, any_spec],
                out_shape=[
                    jax.ShapeDtypeStruct(f_shape_flat, f.dtype),
                    jax.ShapeDtypeStruct(f_shape_flat, f.dtype),
                ],
                input_output_aliases={0: 0, 1: 1},
                compiler_params=cparams,
            )(f_flat, aux_buf, f_all, g_all, *common_static)
            if mode == MODE_FERK4_ADVANCE:
                return aux_out.reshape(f.shape), f_out.reshape(f.shape)
            return f_out.reshape(f.shape), aux_out.reshape(f.shape)

        # Large n_phi (>= 5): exact 3-plane rolling ring buffer (only 3 planes scratch HBM!)
        ring = jax.lax.empty((3, n_sp, n_mesh, v_size), f.dtype)
        ring_struct = jax.ShapeDtypeStruct(ring.shape, f.dtype)
        aux_struct = jax.ShapeDtypeStruct(f_shape_flat, f.dtype)

        def _make_ring_step_kernel(static_k_indices: tuple[int, int, int, int, int, int, int] | None):
            def _ring_kernel(
                ring_r, aux_r,
                f0_r, f1_r, f2_r, f3_r, f4_r,
                g0_r, g1_r, g2_r, g3_r, g4_r,
                k_dyn_r,
                *refs,
            ):
                s_refs = refs[: len(common_static)]
                out_ring_r, out_aux_r = refs[len(common_static) :]
                i = pl.program_id(0)
                vt = pl.program_id(1)
                sp = 0 if n_sp == 1 else pl.program_id(2)
                if static_k_indices is not None:
                    k_mm, k_m, k_c, k_p, k_pp, k_fld, slot = static_k_indices
                else:
                    k_fld = k_dyn_r[0]
                    k_mm, k_m, k_c, k_p, k_pp = k_fld - 2, k_fld - 1, k_fld, k_fld + 1, k_fld + 2
                    slot = k_fld % 3
                if mode == MODE_FERK4_ADVANCE:
                    o0_r, o1_r = out_aux_r, out_ring_r
                    k_o0, k_o1 = k_fld, slot
                else:
                    o0_r, o1_r = out_ring_r, out_aux_r
                    k_o0, k_o1 = slot, k_fld
                _emit_common(
                    f0_r, f1_r, f2_r, f3_r, f4_r,
                    g0_r, g1_r, g2_r, g3_r, g4_r,
                    k_mm, k_m, k_c, k_p, k_pp, k_fld, k_o0, k_o1, sp, i, vt,
                    s_refs, o0_r, o1_r, None, None,
                )

            return _ring_kernel

        def _run_plane_static(ring_cur, aux_cur, f_refs5, g_refs5, k_tuple):
            k_dummy = jnp.zeros((1,), dtype=jnp.int32)
            return pl.pallas_call(
                _make_ring_step_kernel(k_tuple),
                grid=(n_mesh, n_v_tiles, n_sp),
                in_specs=[any_spec] * (13 + len(common_static)),
                out_specs=[any_spec, any_spec],
                out_shape=[ring_struct, aux_struct],
                input_output_aliases={0: 0, 1: 1},
                compiler_params=cparams,
            )(ring_cur, aux_cur, *f_refs5, *g_refs5, k_dummy, *common_static)

        # k = 0 -> ring[0]
        ring, aux_buf = _run_plane_static(
            ring, aux_buf,
            (f_lo, f_lo, f_flat, f_flat, f_flat),
            (g_lo, g_lo, g_flat, g_flat, g_flat),
            (0, 1, 0, 1, 2, 0, 0),
        )
        # k = 1 -> ring[1]
        ring, aux_buf = _run_plane_static(
            ring, aux_buf,
            (f_lo, f_flat, f_flat, f_flat, f_flat),
            (g_lo, g_flat, g_flat, g_flat, g_flat),
            (1, 0, 1, 2, 3, 1, 1),
        )

        # k = 2 .. n_phi - 3: rolling in-place flush of k-2 after computing k into ring[k % 3]
        int_kernel = _make_ring_step_kernel(None)

        def _rolling_body(idx, carry):
            f_cur, ring_cur, aux_cur = carry
            k = idx + 2
            k_arr = jnp.asarray([k], dtype=jnp.int32)
            ring_cur, aux_cur = pl.pallas_call(
                int_kernel,
                grid=(n_mesh, n_v_tiles, n_sp),
                in_specs=[any_spec] * (13 + len(common_static)),
                out_specs=[any_spec, any_spec],
                out_shape=[ring_struct, aux_struct],
                input_output_aliases={0: 0, 1: 1},
                compiler_params=cparams,
            )(
                ring_cur, aux_cur,
                f_cur, f_cur, f_cur, f_cur, f_cur,
                g_flat, g_flat, g_flat, g_flat, g_flat,
                k_arr, *common_static,
            )
            flush_slot = (k - 2) % 3
            plane_done = jax.lax.dynamic_slice_in_dim(ring_cur, flush_slot, 1, axis=0)
            f_cur = jax.lax.dynamic_update_slice_in_dim(f_cur, plane_done, k - 2, axis=0)
            return f_cur, ring_cur, aux_cur

        f_flat, ring, aux_buf = jax.lax.fori_loop(
            0, n_phi - 4, _rolling_body, (f_flat, ring, aux_buf)
        )

        # k = n_phi - 2 -> ring[(n_phi - 2) % 3], flush n_phi - 4
        k_nm2 = n_phi - 2
        ring, aux_buf = _run_plane_static(
            ring, aux_buf,
            (f_flat, f_flat, f_flat, f_flat, f_hi),
            (g_flat, g_flat, g_flat, g_flat, g_hi),
            (n_phi - 4, n_phi - 3, n_phi - 2, n_phi - 1, 0, k_nm2, k_nm2 % 3),
        )
        f_flat = jax.lax.dynamic_update_slice_in_dim(
            f_flat, ring[(n_phi - 4) % 3 : (n_phi - 4) % 3 + 1], n_phi - 4, axis=0
        )

        # k = n_phi - 1 -> ring[(n_phi - 1) % 3], flush n_phi - 3, n_phi - 2, n_phi - 1
        k_nm1 = n_phi - 1
        ring, aux_buf = _run_plane_static(
            ring, aux_buf,
            (f_flat, f_flat, f_flat, f_hi, f_hi),
            (g_flat, g_flat, g_flat, g_hi, g_hi),
            (n_phi - 3, n_phi - 2, n_phi - 1, 0, 1, k_nm1, k_nm1 % 3),
        )
        f_flat = jax.lax.dynamic_update_slice_in_dim(
            f_flat, ring[(n_phi - 3) % 3 : (n_phi - 3) % 3 + 1], n_phi - 3, axis=0
        )
        f_flat = jax.lax.dynamic_update_slice_in_dim(
            f_flat, ring[k_nm2 % 3 : k_nm2 % 3 + 1], k_nm2, axis=0
        )
        f_flat = jax.lax.dynamic_update_slice_in_dim(
            f_flat, ring[k_nm1 % 3 : k_nm1 % 3 + 1], k_nm1, axis=0
        )
        if mode == MODE_FERK4_ADVANCE:
            return aux_buf.reshape(f.shape), f_flat.reshape(f.shape)
        return f_flat.reshape(f.shape), aux_buf.reshape(f.shape)

    # ----------------------------------------------------------------------
    # Case B: Non-donated-f modes (RHS, OHM, OHM_CACHED, FERK4_FIRST/FINAL, LSRK_FIRST/RESIDUAL)
    # ----------------------------------------------------------------------
    # Allocate or alias output buffers once
    if mode in (MODE_RHS, MODE_LSRK_FIRST):
        out_init = (jax.lax.empty(f_shape_flat, f.dtype),)
        out_structs = (jax.ShapeDtypeStruct(f_shape_flat, f.dtype),)
    elif mode == MODE_LSRK_RESIDUAL or mode == MODE_FERK4_FINAL:
        out_init = (extra_args[0].reshape(f_shape_flat),)
        out_structs = (jax.ShapeDtypeStruct(f_shape_flat, f.dtype),)
    elif mode == MODE_FERK4_FIRST:
        out_init = (jax.lax.empty(f_shape_flat, f.dtype), jax.lax.empty(f_shape_flat, f.dtype))
        out_structs = (jax.ShapeDtypeStruct(f_shape_flat, f.dtype),) * 2
    elif mode == MODE_OHM:
        out_init = (jax.lax.empty(mom_shape, f.dtype), jax.lax.empty(mom_shape, f.dtype))
        out_structs = (jax.ShapeDtypeStruct(mom_shape, f.dtype),) * 2
    elif mode == MODE_OHM_CACHED:
        out_init = (
            jax.lax.empty(mom_shape, f.dtype),
            jax.lax.empty(mom_shape, f.dtype),
            jax.lax.empty(f_shape_flat, f.dtype),
        )
        out_structs = (
            jax.ShapeDtypeStruct(mom_shape, f.dtype),
            jax.ShapeDtypeStruct(mom_shape, f.dtype),
            jax.ShapeDtypeStruct(f_shape_flat, f.dtype),
        )
    else:
        raise ValueError(f"unsupported Pallas kinetic stage mode: {mode}")

    n_out = len(out_init)
    aliases = {idx: idx for idx in range(n_out)}

    def _unpack_out_refs(out_refs):
        if mode in (MODE_RHS, MODE_LSRK_FIRST, MODE_LSRK_RESIDUAL, MODE_FERK4_FINAL):
            return out_refs[0], None, None, None
        if mode == MODE_FERK4_FIRST:
            return out_refs[0], out_refs[1], None, None
        if mode == MODE_OHM:
            return None, None, out_refs[0], out_refs[1]
        if mode == MODE_OHM_CACHED:
            return out_refs[2], None, out_refs[0], out_refs[1]
        raise AssertionError

    if n_phi >= 5 and not has_ghosts:
        # Interior/boundary split: 12+ interior planes run with ZERO halo dependency
        # (enables full async NVLink P2P halo overlap and eliminates f_all concat copy!).
        def _interior_kernel(*args):
            f_r = args[n_out]
            s_refs = args[n_out + 1 : n_out + 1 + len(common_static)]
            out_refs = args[n_out + 1 + len(common_static) :]
            o0_r, o1_r, lam_r, b_r = _unpack_out_refs(out_refs)
            i = pl.program_id(0)
            vt = pl.program_id(1)
            if n_sp == 1:
                k = pl.program_id(2) + 2
                sp = 0
            else:
                ksp = pl.program_id(2)
                k = (ksp // n_sp) + 2
                sp = ksp - (ksp // n_sp) * n_sp
            _emit_common(
                f_r, f_r, f_r, f_r, f_r,
                None, None, None, None, None,
                k - 2, k - 1, k, k + 1, k + 2, k, k, k, sp, i, vt,
                s_refs, o0_r, o1_r, lam_r, b_r,
            )

        out_cur = pl.pallas_call(
            _interior_kernel,
            grid=(n_mesh, n_v_tiles, (n_phi - 4) * n_sp),
            in_specs=[any_spec] * (n_out + 1 + len(common_static)),
            out_specs=[any_spec] * n_out,
            out_shape=tuple(out_structs),
            input_output_aliases=aliases,
            compiler_params=cparams,
        )(*out_init, f_flat, *common_static)

        def _make_bnd_kernel(k0, k1, k2, k3, k4, kout):
            def _bnd_kernel(*args):
                f0_r, f1_r, f2_r, f3_r, f4_r = args[n_out : n_out + 5]
                s_refs = args[n_out + 5 : n_out + 5 + len(common_static)]
                out_refs = args[n_out + 5 + len(common_static) :]
                o0_r, o1_r, lam_r, b_r = _unpack_out_refs(out_refs)
                i = pl.program_id(0)
                vt = pl.program_id(1)
                sp = 0 if n_sp == 1 else pl.program_id(2)
                _emit_common(
                    f0_r, f1_r, f2_r, f3_r, f4_r,
                    None, None, None, None, None,
                    k0, k1, k2, k3, k4, kout, kout, kout, sp, i, vt,
                    s_refs, o0_r, o1_r, lam_r, b_r,
                )

            return _bnd_kernel

        bnd_specs = (
            (f_lo, f_lo, f_flat, f_flat, f_flat, 0, 1, 0, 1, 2, 0),
            (f_lo, f_flat, f_flat, f_flat, f_flat, 1, 0, 1, 2, 3, 1),
            (f_flat, f_flat, f_flat, f_flat, f_hi, n_phi - 4, n_phi - 3, n_phi - 2, n_phi - 1, 0, n_phi - 2),
            (f_flat, f_flat, f_flat, f_hi, f_hi, n_phi - 3, n_phi - 2, n_phi - 1, 0, 1, n_phi - 1),
        )
        for r0, r1, r2, r3, r4, k0, k1, k2, k3, k4, kout in bnd_specs:
            out_cur = pl.pallas_call(
                _make_bnd_kernel(k0, k1, k2, k3, k4, kout),
                grid=(n_mesh, n_v_tiles, n_sp),
                in_specs=[any_spec] * (n_out + 5 + len(common_static)),
                out_specs=[any_spec] * n_out,
                out_shape=tuple(out_structs),
                input_output_aliases=aliases,
                compiler_params=cparams,
            )(*out_cur, r0, r1, r2, r3, r4, *common_static)
    else:
        # Small n_phi (< 5) or RZ ghost path: unified single-launch kernel
        f_all = jnp.concatenate((f_lo, f_flat, f_hi), axis=0)
        g_all = jnp.concatenate((g_lo, g_flat, g_hi), axis=0) if has_ghosts else g_flat

        def _unified_kernel(*args):
            f_all_r = args[n_out]
            g_all_r = args[n_out + 1]
            s_refs = args[n_out + 2 : n_out + 2 + len(common_static)]
            out_refs = args[n_out + 2 + len(common_static) :]
            o0_r, o1_r, lam_r, b_r = _unpack_out_refs(out_refs)
            i = pl.program_id(0)
            vt = pl.program_id(1)
            if n_sp == 1:
                k = pl.program_id(2)
                sp = 0
            else:
                ksp = pl.program_id(2)
                k = ksp // n_sp
                sp = ksp - k * n_sp
            ka = k + 2
            _emit_common(
                f_all_r, f_all_r, f_all_r, f_all_r, f_all_r,
                g_all_r, g_all_r, g_all_r, g_all_r, g_all_r,
                ka - 2, ka - 1, ka, ka + 1, ka + 2, k, k, k, sp, i, vt,
                s_refs, o0_r, o1_r, lam_r, b_r,
            )

        out_cur = pl.pallas_call(
            _unified_kernel,
            grid=(n_mesh, n_v_tiles, n_phi * n_sp),
            in_specs=[any_spec] * (n_out + 2 + len(common_static)),
            out_specs=[any_spec] * n_out,
            out_shape=tuple(out_structs),
            input_output_aliases=aliases,
            compiler_params=cparams,
        )(*out_init, f_all, g_all, *common_static)

    if mode in (MODE_RHS, MODE_LSRK_FIRST, MODE_LSRK_RESIDUAL, MODE_FERK4_FINAL):
        return out_cur[0].reshape(f.shape)
    if mode == MODE_FERK4_FIRST:
        return out_cur[0].reshape(f.shape), out_cur[1].reshape(f.shape)
    if mode == MODE_OHM:
        lam = out_cur[0][..., 0] if n_v_tiles == 1 else jnp.sum(out_cur[0], axis=-1)
        b_out = out_cur[1][..., 0] if n_v_tiles == 1 else jnp.sum(out_cur[1], axis=-1)
        return lam, b_out
    if mode == MODE_OHM_CACHED:
        lam = out_cur[0][..., 0] if n_v_tiles == 1 else jnp.sum(out_cur[0], axis=-1)
        b_out = out_cur[1][..., 0] if n_v_tiles == 1 else jnp.sum(out_cur[1], axis=-1)
        return lam, b_out, out_cur[2].reshape(f.shape)
    raise AssertionError


def call_host_plane_pallas(
    *,
    k_static: int | None,
    k_dyn: jax.Array | None,
    f: jax.Array,
    f_halos: tuple[jax.Array, jax.Array],
    vp_halos: tuple[jax.Array, jax.Array] | None,
    f_ghosts: tuple[jax.Array, jax.Array, jax.Array] | None,
    ring: jax.Array,
    r_plane: jax.Array,
    packed_static: dict[str, jax.Array],
    fields_packed: jax.Array,
    coll_params: jax.Array,
    species_params: jax.Array,
    vp: jax.Array,
    mu: jax.Array,
    scalars: jax.Array,
    flags: dict[str, bool],
    is_first: bool,
    is_last: bool,
    use_skew: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Single-plane Pallas-Triton LSRK host-offloaded update (donates ``ring`` and ``r_plane``).

    Pass ``k_static`` for boundary planes (resolving ``f_lo``/``f``/``f_hi`` statically) or
    ``k_static=None`` with a 1-element int32 ``k_dyn`` for interior planes ``2 <= k <= n_phi - 3``.
    """
    n_phi, n_sp, n_mesh, n_vp, n_mu = (int(x) for x in f.shape)
    v_size = n_vp * n_mu
    global_n_sp = int(coll_params.shape[3])
    block_v, num_warps = _choose_tile_config(v_size)
    n_v_tiles = (v_size + block_v - 1) // block_v
    has_vp_halos = vp_halos is not None
    has_ghosts = f_ghosts is not None

    vp_flat, mu_flat = _padded_velocity_tables(vp, mu, block_v, n_v_tiles)
    f_flat = f.reshape((n_phi, n_sp, n_mesh, v_size))
    f_lo = f_halos[0].reshape((2, n_sp, n_mesh, v_size))
    f_hi = f_halos[1].reshape((2, n_sp, n_mesh, v_size))
    ring_flat = ring.reshape((3, n_sp, n_mesh, v_size))
    r_flat = r_plane.reshape((1, n_sp, n_mesh, v_size))

    if has_vp_halos:
        vp_lo = vp_halos[0].reshape((n_phi, n_sp, n_mesh, 2 * n_mu))
        vp_hi = vp_halos[1].reshape((n_phi, n_sp, n_mesh, 2 * n_mu))
    else:
        vp_lo = _dummy_array(f.dtype)
        vp_hi = _dummy_array(f.dtype)

    if has_ghosts:
        n_ghost = int(f_ghosts[0].shape[2])
        g_flat = f_ghosts[0].reshape((n_phi, n_sp, n_ghost, v_size))
        g_lo = f_ghosts[1].reshape((2, n_sp, n_ghost, v_size))
        g_hi = f_ghosts[2].reshape((2, n_sp, n_ghost, v_size))
    else:
        g_flat = _dummy_array(f.dtype)
        g_lo = _dummy_array(f.dtype)
        g_hi = _dummy_array(f.dtype)

    if k_static is not None:
        k_int = int(k_static)

        def _resolve(tk, base_arr, lo_arr, hi_arr):
            if tk < 0:
                return lo_arr, tk + 2
            if tk >= n_phi:
                return hi_arr, tk - n_phi
            return base_arr, tk

        f0, k0 = _resolve(k_int - 2, f_flat, f_lo, f_hi)
        f1, k1 = _resolve(k_int - 1, f_flat, f_lo, f_hi)
        f2, k2 = f_flat, k_int
        f3, k3 = _resolve(k_int + 1, f_flat, f_lo, f_hi)
        f4, k4 = _resolve(k_int + 2, f_flat, f_lo, f_hi)

        g0, _ = _resolve(k_int - 2, g_flat, g_lo, g_hi)
        g1, _ = _resolve(k_int - 1, g_flat, g_lo, g_hi)
        g2 = g_flat
        g3, _ = _resolve(k_int + 1, g_flat, g_lo, g_hi)
        g4, _ = _resolve(k_int + 2, g_flat, g_lo, g_hi)
        k_arr = jnp.zeros((1,), dtype=jnp.int32)
    else:
        f0 = f1 = f2 = f3 = f4 = f_flat
        g0 = g1 = g2 = g3 = g4 = g_flat
        k0 = k1 = k2 = k3 = k4 = 0
        k_arr = jnp.reshape(jnp.asarray(k_dyn, dtype=jnp.int32), (1,))

    geom = packed_static["geom"]
    neighbors = packed_static["neighbors"]
    use_padded = (not use_skew) and (not has_ghosts) and ("map_idx_0" in packed_static)
    if use_padded:
        map_static = tuple(packed_static[f"map_idx_{d}"] for d in range(4)) + tuple(
            packed_static[f"map_w_{d}"] for d in range(4)
        )
        max_nnz = int(map_static[0].shape[1])
    else:
        map_static = (
            packed_static["csr_indptr"],
            packed_static["csr_indices"],
            packed_static["csr_data"],
        )
        max_nnz = 0
    orig_flat = _dummy_array(f.dtype)
    ohm_vw_flat = jnp.zeros((1,), dtype=f.dtype)
    ohm_sp = jnp.zeros((1, 3), dtype=f.dtype)
    n_map = len(map_static)

    def _plane_kernel(
        ring_r, r_r,
        f0_r, f1_r, f2_r, f3_r, f4_r,
        g0_r, g1_r, g2_r, g3_r, g4_r,
        k_dyn_r,
        geom_r, nb_r, fld_r, coll_r, sp_r, sc_r,
        vp_r, mu_r, vplo_r, vphi_r,
        orig_r, ovw_r, osp_r,
        *tail_refs,
    ):
        map_refs = tail_refs[:n_map]
        out_ring_r, out_r_r = tail_refs[n_map:]
        if use_padded:
            indptr_r = idx_r = dat_r = None
            padded_refs = map_refs
        else:
            indptr_r, idx_r, dat_r = map_refs
            padded_refs = None
        i = pl.program_id(0)
        vt = pl.program_id(1)
        sp = 0 if n_sp == 1 else pl.program_id(2)
        if k_static is not None:
            k_mm, k_m, k_c, k_p, k_pp = k0, k1, k2, k3, k4
            k_fld = k_int
            slot = k_int % 3
        else:
            k_fld = k_dyn_r[0]
            k_mm, k_m, k_c, k_p, k_pp = k_fld - 2, k_fld - 1, k_fld, k_fld + 1, k_fld + 2
            slot = k_fld % 3
        _emit_row_stage(
            mode=MODE_LSRK_HOST_PLANE,
            n_mesh=n_mesh,
            n_vp=n_vp,
            n_mu=n_mu,
            block_v=block_v,
            global_n_sp=global_n_sp,
            flags=flags,
            use_skew=use_skew,
            has_vp_halos=has_vp_halos,
            has_ghosts=has_ghosts,
            include_induction=True,
            is_first=is_first,
            is_last=is_last,
            f_mm_ref=f0_r, f_m_ref=f1_r, f_c_ref=f2_r, f_p_ref=f3_r, f_pp_ref=f4_r,
            g_mm_ref=g0_r, g_m_ref=g1_r, g_c_ref=g2_r, g_p_ref=g3_r, g_pp_ref=g4_r,
            k_mm=k_mm, k_m=k_m, k_c=k_c, k_p=k_p, k_pp=k_pp,
            k_fld=k_fld, k_out=slot, k_aux_out=0, sp=sp, i=i, vt=vt,
            geom_ref=geom_r, nb_ref=nb_r, fld_ref=fld_r, coll_ref=coll_r,
            sp_ref=sp_r, sc_ref=sc_r,
            csr_indptr_ref=indptr_r, csr_indices_ref=idx_r, csr_data_ref=dat_r,
            padded_refs=padded_refs, max_nnz=max_nnz,
            vp_ref=vp_r, mu_ref=mu_r, vp_lo_ref=vplo_r, vp_hi_ref=vphi_r,
            out0_ref=out_ring_r, out1_ref=out_r_r, orig_ref=orig_r,
            ohm_vw_ref=ovw_r, ohm_sp_ref=osp_r, ohm_lam_ref=None, ohm_b_ref=None,
        )

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    ring_out, r_out = pl.pallas_call(
        _plane_kernel,
        grid=(n_mesh, n_v_tiles, n_sp),
        in_specs=[any_spec] * (26 + n_map),
        out_specs=[any_spec, any_spec],
        out_shape=[
            jax.ShapeDtypeStruct(ring_flat.shape, f.dtype),
            jax.ShapeDtypeStruct(r_flat.shape, f.dtype),
        ],
        input_output_aliases={0: 0, 1: 1},
        compiler_params=pltriton.CompilerParams(num_warps=num_warps, num_stages=2),
    )(
        ring_flat, r_flat,
        f0, f1, f2, f3, f4,
        g0, g1, g2, g3, g4,
        k_arr,
        geom, neighbors, fields_packed, coll_params, species_params, scalars,
        vp_flat, mu_flat, vp_lo, vp_hi,
        orig_flat, ohm_vw_flat, ohm_sp,
        *map_static,
    )
    return ring_out.reshape(ring.shape), r_out.reshape(r_plane.shape)
