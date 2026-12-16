"""Static array packing, cuBLAS velocity moments, and 2D field/collision prep for Pallas kinetic kernels."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from genejax.kinetic._stencils import (
    skew_parallel_derivative,
    xz_first_derivatives,
    xz_second_order_derivatives,
    y_first,
    y_stencils_toroidal,
)
from genejax.kinetic.collision_operator import (
    _bgk_pair_psolvers,
    _jax_coulomb_logarithm,
)

_NEIGHBOR_ORDER = (
    (-2, 0),
    (-1, 0),
    (1, 0),
    (2, 0),
    (0, -2),
    (0, -1),
    (0, 1),
    (0, 2),
    (-1, -1),
    (-1, 1),
    (1, -1),
    (1, 1),
)
_FORWARD_MAPS = ("mm", "m", "p", "pp")


def _extract_csr(mapping: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(indptr, indices, data)`` numpy arrays from CSR or padded map storage."""
    if "csr_indptr" in mapping and "csr_indices" in mapping and "csr_data" in mapping:
        return (
            np.asarray(mapping["csr_indptr"], dtype=np.int32),
            np.asarray(mapping["csr_indices"], dtype=np.int32),
            np.asarray(mapping["csr_data"], dtype=np.float64),
        )
    raw_idx = np.asarray(mapping["indices"], dtype=np.int32)
    raw_data = np.asarray(mapping["data"], dtype=np.float64)
    mask = raw_data != 0.0
    counts = mask.sum(axis=1, dtype=np.int32)
    indptr = np.empty(raw_idx.shape[0] + 1, dtype=np.int32)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    indices = raw_idx[mask].astype(np.int32, copy=False)
    data = raw_data[mask].astype(np.float64, copy=False)
    return indptr, indices, data


def _build_geom_matrix(static_arrays: dict[str, Any], *, use_skew: bool) -> np.ndarray:
    """Pack 24 per-row geometry/prefactor scalars (column 23 holds ``skw_post``)."""
    yp = static_arrays["y_prefac"]
    is_compute = np.asarray(static_arrays["is_compute"], dtype=np.float64)
    skw_post = (
        np.asarray(yp["skw_post"], dtype=np.float64)
        if use_skew
        else np.zeros(is_compute.shape[0], dtype=np.float64)
    )
    return np.stack(
        [
            is_compute,
            np.asarray(static_arrays["abs_b"], dtype=np.float64),
            np.asarray(static_arrays["curl_normb_y"], dtype=np.float64),
            np.asarray(static_arrays["inv_g"], dtype=np.float64),
            np.asarray(static_arrays["gyx"], dtype=np.float64),
            np.asarray(static_arrays["gyz"], dtype=np.float64),
            np.asarray(static_arrays["dabs_bdx"], dtype=np.float64),
            np.asarray(static_arrays["dabs_bdy"], dtype=np.float64),
            np.asarray(static_arrays["dabs_bdz"], dtype=np.float64),
            np.asarray(static_arrays["dgyxdy_over_g"], dtype=np.float64),
            np.asarray(static_arrays["dgyzdy_over_g"], dtype=np.float64),
            np.asarray(static_arrays["dgyzdx_over_g"], dtype=np.float64)
            - np.asarray(static_arrays["dgyxdz_over_g"], dtype=np.float64),
            np.asarray(static_arrays["prefac_buffer"], dtype=np.float64),
            np.asarray(yp["cd_mm"], dtype=np.float64),
            np.asarray(yp["cd_m"], dtype=np.float64),
            np.asarray(yp["cd_o"], dtype=np.float64),
            np.asarray(yp["cd_p"], dtype=np.float64),
            np.asarray(yp["cd_pp"], dtype=np.float64),
            np.asarray(yp["hyp_mm"], dtype=np.float64),
            np.asarray(yp["hyp_m"], dtype=np.float64),
            np.asarray(yp["hyp_o"], dtype=np.float64),
            np.asarray(yp["hyp_p"], dtype=np.float64),
            np.asarray(yp["hyp_pp"], dtype=np.float64),
            skw_post,
        ],
        axis=1,
    )


def pack_static_kinetic_arrays(
    static_arrays: dict[str, Any],
    *,
    parallel_stencil: str = "native",
) -> dict[str, jax.Array]:
    """Pack CSR maps (4 native or 8 with skew), 12 RZ neighbors, and 24 geometry scalars."""
    use_skew = parallel_stencil == "skew"
    maps = static_arrays["maps"]
    yp = static_arrays["y_prefac"]

    indptr_rows = []
    indices_parts = []
    data_parts = []
    offset = 0
    for name in _FORWARD_MAPS:
        indptr, indices, data = _extract_csr(maps[name])
        indptr_rows.append(indptr + offset)
        indices_parts.append(indices)
        data_parts.append(data)
        offset += int(data.size)

    if use_skew:
        for name in _FORWARD_MAPS:
            indptr, indices, data = _extract_csr(maps[name + "T"])
            skw_pre = np.asarray(yp["skw_pre_" + name], dtype=np.float64)
            scaled_data = data * skw_pre[indices] if data.size > 0 else data
            indptr_rows.append(indptr + offset)
            indices_parts.append(indices)
            data_parts.append(scaled_data)
            offset += int(data.size)

    csr_indptr = np.stack(indptr_rows, axis=0)
    csr_indices = (
        np.concatenate(indices_parts) if offset > 0 else np.zeros((1,), dtype=np.int32)
    )
    csr_data = (
        np.concatenate(data_parts) if offset > 0 else np.zeros((1,), dtype=np.float64)
    )

    nb = static_arrays["neighbor"]
    neighbors = np.stack(
        [np.asarray(nb[key], dtype=np.int32) for key in _NEIGHBOR_ORDER],
        axis=1,
    )
    geom = _build_geom_matrix(static_arrays, use_skew=use_skew)
    result: dict[str, jax.Array] = {
        "csr_indptr": jnp.asarray(csr_indptr, dtype=jnp.int32),
        "csr_indices": jnp.asarray(csr_indices, dtype=jnp.int32),
        "csr_data": jnp.asarray(csr_data, dtype=jnp.float64),
        "neighbors": jnp.asarray(neighbors, dtype=jnp.int32),
        "geom": jnp.asarray(geom, dtype=jnp.float64),
    }
    # Retain fixed-width 2D padded forward maps when uniform & compact (e.g. 16-pt bicubic)
    # so Triton can statically pipeline the map gather loop with compile-time bounds.
    if (
        not use_skew
        and all("indices" in maps[name] and "data" in maps[name] for name in _FORWARD_MAPS)
    ):
        widths = {int(np.asarray(maps[name]["indices"]).shape[1]) for name in _FORWARD_MAPS}
        if len(widths) == 1 and 0 < next(iter(widths)) <= 32:
            for d_idx, name in enumerate(_FORWARD_MAPS):
                result[f"map_idx_{d_idx}"] = jnp.asarray(maps[name]["indices"], dtype=jnp.int32)
                result[f"map_w_{d_idx}"] = jnp.asarray(maps[name]["data"], dtype=jnp.float64)
    return result


def pack_rz_static_kinetic_arrays(
    static_arrays: dict[str, Any],
    rz_plan: Any,
    *,
    parallel_stencil: str = "native",
) -> dict[str, jax.Array]:
    """Pack per-RZ-rank static CSR maps, neighbors, and geom indexed into distribution.extended."""
    use_skew = parallel_stencil == "skew"
    dist = rz_plan.distribution
    parts = dist.parts
    n_owned = dist.width
    n_global = rz_plan.n_global
    n_maps = 8 if use_skew else 4

    maps = static_arrays["maps"]
    yp = static_arrays["y_prefac"]
    global_geom = _build_geom_matrix(static_arrays, use_skew=use_skew)
    global_nb = {
        key: np.asarray(static_arrays["neighbor"][key], dtype=np.int32)
        for key in _NEIGHBOR_ORDER
    }

    map_specs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]] = []
    for name in _FORWARD_MAPS:
        map_specs.append((*_extract_csr(maps[name]), None))
    if use_skew:
        for name in _FORWARD_MAPS:
            skw_pre = np.asarray(yp["skw_pre_" + name], dtype=np.float64)
            map_specs.append((*_extract_csr(maps[name + "T"]), skw_pre))

    indptr_all = np.zeros((parts, n_maps, n_owned + 1), dtype=np.int32)
    neighbors_all = np.zeros((parts, n_owned, 12), dtype=np.int32)
    geom_all = np.zeros((parts, n_owned, 24), dtype=np.float64)
    rank_indices: list[np.ndarray] = []
    rank_data: list[np.ndarray] = []

    for rank in range(parts):
        dist_rev = np.full(n_global, -1, dtype=np.int32)
        ext_valid = dist.extended_valid[rank]
        dist_rev[dist.extended_ids[rank, ext_valid]] = np.flatnonzero(ext_valid)

        own_ids = dist.owned_ids[rank]
        own_valid = dist.owned_valid[rank]
        geom_all[rank] = global_geom[own_ids]
        geom_all[rank, ~own_valid, :] = 0.0

        identity = np.arange(n_owned, dtype=np.int32)
        for m_idx, key in enumerate(_NEIGHBOR_ORDER):
            local_nb = dist_rev[global_nb[key][own_ids]]
            neighbors_all[rank, :, m_idx] = np.where(
                own_valid & (local_nb >= 0), local_nb, identity
            )

        idx_parts = []
        dat_parts = []
        offset = 0
        for m_id, (g_indptr, g_indices, g_data, skw_pre) in enumerate(map_specs):
            indptr_all[rank, m_id, 0] = offset
            for local_row in range(n_owned):
                if own_valid[local_row]:
                    g = int(own_ids[local_row])
                    st, en = int(g_indptr[g]), int(g_indptr[g + 1])
                    if en > st:
                        cols_g = g_indices[st:en]
                        vals = g_data[st:en]
                        if skw_pre is not None:
                            vals = vals * skw_pre[cols_g]
                        local_cols = dist_rev[cols_g]
                        good = local_cols >= 0
                        lc = local_cols[good]
                        vv = vals[good]
                        idx_parts.append(lc.astype(np.int32, copy=False))
                        dat_parts.append(vv.astype(np.float64, copy=False))
                        offset += int(lc.size)
                indptr_all[rank, m_id, local_row + 1] = offset
        rank_indices.append(
            np.concatenate(idx_parts) if offset > 0 else np.zeros((0,), dtype=np.int32)
        )
        rank_data.append(
            np.concatenate(dat_parts) if offset > 0 else np.zeros((0,), dtype=np.float64)
        )

    max_nnz = max((arr.size for arr in rank_indices), default=0)
    cap = max(max_nnz, 1)
    csr_indices = np.zeros((parts, cap), dtype=np.int32)
    csr_data = np.zeros((parts, cap), dtype=np.float64)
    for rank in range(parts):
        n = rank_indices[rank].size
        if n > 0:
            csr_indices[rank, :n] = rank_indices[rank]
            csr_data[rank, :n] = rank_data[rank]

    return {
        "csr_indptr": jnp.asarray(indptr_all, dtype=jnp.int32),
        "csr_indices": jnp.asarray(csr_indices, dtype=jnp.int32),
        "csr_data": jnp.asarray(csr_data, dtype=jnp.float64),
        "neighbors": jnp.asarray(neighbors_all, dtype=jnp.int32),
        "geom": jnp.asarray(geom_all, dtype=jnp.float64),
    }


def velocity_moments_cublas(f: jax.Array, weights: jax.Array) -> jax.Array:
    """Compute velocity moments ``(n_phi, n_sp, n_mesh, K)`` via per-plane cuBLAS DGEMM.

    Iterates over the leading ``n_phi`` axis via ``lax.map`` so each GEMM operates on a single
    toroidal plane (keeping cuBLAS autotuner scratch 16x+ smaller on 40 GB GPUs while still
    saturating HBM bandwidth).
    ``weights`` has shape ``(K, n_vp, n_mu)``; ``f`` has shape ``(n_phi, n_sp, n_mesh, n_vp, n_mu)``.
    """
    n_k = int(weights.shape[0])
    v_size = int(weights.shape[1]) * int(weights.shape[2])
    w_t = jnp.swapaxes(weights.reshape((n_k, v_size)), 0, 1)  # (V, K)
    tail_shape = f.shape[1:-2] + (n_k,)

    def _plane_dot(f_plane: jax.Array) -> jax.Array:
        return jnp.dot(f_plane.reshape((-1, v_size)), w_t).reshape(tail_shape)

    if int(f.shape[0]) <= 1:
        return _plane_dot(f[0])[None]
    return jax.lax.map(_plane_dot, f)


def prepare_fields_packed_toroidal(
    field: jax.Array,
    field_halos: tuple[jax.Array, jax.Array],
    epar: jax.Array | None,
    static_arrays: dict[str, Any],
    psolvers: dict[str, Any],
    *,
    with_bpar: bool,
    with_nlin_polarization: bool,
    parallel_stencil: str = "native",
) -> jax.Array:
    """Compute all 17 2D field terms across all owned phi planes in one batch."""
    lower, upper = field_halos
    field_all = jnp.concatenate((lower, field, upper), axis=0)
    phi_all = field_all[..., 0]
    apar_all = field_all[..., 1]
    bpar_all = field_all[..., 2]
    n_phi = field.shape[0]
    phi_indices = jnp.arange(n_phi, dtype=jnp.int32) + 2

    neighbor = static_arrays["neighbor"]
    maps = static_arrays["maps"]
    y_prefac = static_arrays["y_prefac"]
    prefac_cd_xz = psolvers["prefac_cd_xz"]

    phi_c = field[..., 0]
    apar_c = field[..., 1]
    bpar_c = field[..., 2] if with_bpar else jnp.zeros_like(phi_c)
    epar_c = jnp.zeros_like(phi_c) if epar is None else epar

    dphidx, dphidz = jax.vmap(lambda x: xz_first_derivatives(x, neighbor, prefac_cd_xz))(phi_c)
    dadx, dadz = jax.vmap(lambda x: xz_first_derivatives(x, neighbor, prefac_cd_xz))(apar_c)
    if with_bpar:
        dbpdx, dbpdz = jax.vmap(lambda x: xz_first_derivatives(x, neighbor, prefac_cd_xz))(bpar_c)
    else:
        dbpdx = jnp.zeros_like(phi_c)
        dbpdz = jnp.zeros_like(phi_c)

    if with_nlin_polarization:
        abs_b = static_arrays["abs_b"]
        prefac_h2 = psolvers["prefac_h2"]

        def h2_plane(phi_plane):
            dx, dz = xz_second_order_derivatives(phi_plane, neighbor, prefac_cd_xz)
            return -prefac_h2 * (dx * dx + dz * dz) / (2.0 * abs_b * abs_b)

        h2_all = jax.vmap(h2_plane)(phi_all)
        h2_c = h2_all[2 : 2 + n_phi]
        dh2dx, dh2dz = jax.vmap(lambda x: xz_first_derivatives(x, neighbor, prefac_cd_xz))(h2_c)
    else:
        h2_all = jnp.zeros_like(phi_all)
        h2_c = jnp.zeros_like(phi_c)
        dh2dx = jnp.zeros_like(phi_c)
        dh2dz = jnp.zeros_like(phi_c)

    use_skew = parallel_stencil == "skew"

    def y_deriv_all(vals_all):
        def one(pidx):
            st = y_stencils_toroidal(vals_all, maps, pidx)
            native = y_first(vals_all[pidx], st, y_prefac)
            if not use_skew:
                return native
            return skew_parallel_derivative(
                vals_all[pidx], vals_all, maps, y_prefac, pidx, native
            )

        return jax.vmap(one)(phi_indices)

    dphidy = y_deriv_all(phi_all)
    dady = y_deriv_all(apar_all)
    dbpdy = y_deriv_all(bpar_all) if with_bpar else jnp.zeros_like(phi_c)
    dh2dy = y_deriv_all(h2_all) if with_nlin_polarization else jnp.zeros_like(phi_c)

    return jnp.stack(
        (
            phi_c,
            apar_c,
            bpar_c,
            h2_c,
            epar_c,
            dphidx,
            dphidy,
            dphidz,
            dadx,
            dady,
            dadz,
            dbpdx,
            dbpdy,
            dbpdz,
            dh2dx,
            dh2dy,
            dh2dz,
        ),
        axis=1,
    )


def prepare_coll_params_2d(
    moments: jax.Array,
    collog_values: jax.Array | None,
    collision_arrays: dict[str, Any],
    collision_params: dict[str, Any],
    *,
    species_offset: Any,
    n_sp_local: int,
) -> jax.Array:
    """Precompute 2D BGK pair parameters ``(nu, u_ab, 1/t_ab, mfac_ab)``."""
    collog = (
        jax.vmap(lambda m: _jax_coulomb_logarithm(m, collision_params))(moments)
        if collog_values is None
        else collog_values
    )
    mass = collision_arrays["mass"]
    temp_scaling = collision_arrays["temp_scaling"]
    pair = _bgk_pair_psolvers(collision_arrays, collision_params)
    global_n_sp = int(mass.shape[0])

    density_beta = moments[:, :, 0, :]
    flow_beta = moments[:, :, 1, :]
    temp_beta = moments[:, :, 2, :]
    mass_beta = mass[None, None, :]
    temp_scaling_beta = temp_scaling[None, None, :]
    vth_beta = jnp.sqrt(temp_scaling / mass)[None, None, :]
    collog_beta = collog[:, :, None]

    def one_species(alpha_global):
        m_a = mass[alpha_global]
        t_a_scale = temp_scaling[alpha_global]
        vth_a = jnp.sqrt(t_a_scale / m_a)
        pf_nu = pair["full_nu"][alpha_global][None, None, :]
        pf_vt = pair["velpart_t"][alpha_global][None, None, :]
        pf_ua = pair["relx_u_a"][alpha_global][None, None, :]
        pf_ub = pair["relx_u_b"][alpha_global][None, None, :]
        pf_ta = pair["relx_t_a"][alpha_global][None, None, :]
        pf_tb = pair["relx_t_b"][alpha_global][None, None, :]

        dens_a = moments[:, :, 0, alpha_global][:, :, None]
        flow_a = moments[:, :, 1, alpha_global][:, :, None]
        temp_a = moments[:, :, 2, alpha_global][:, :, None]

        nu = (
            pf_nu
            * collog_beta
            * density_beta
            * (m_a * temp_beta * temp_scaling_beta + mass_beta * temp_a * t_a_scale) ** (-1.5)
        )
        u_ab = pf_ua * flow_a + pf_ub * flow_beta
        t_ab = (
            pf_ta * temp_a
            + pf_tb * temp_beta
            + pf_vt * (flow_beta * vth_beta - flow_a * vth_a) ** 2
        )
        inv_t_ab = 1.0 / t_ab
        mfac_ab = dens_a * (jnp.pi * t_ab) ** (-1.5)
        return jnp.stack((nu, u_ab, inv_t_ab, mfac_ab), axis=-1)

    stacked = jax.vmap(one_species)(species_offset + jnp.arange(n_sp_local))
    return jnp.swapaxes(stacked, 0, 1).reshape(
        (moments.shape[0], n_sp_local, moments.shape[1], global_n_sp, 4)
    )


def build_scalars(
    psolvers: dict[str, Any],
    *,
    a: Any = 0.0,
    b: Any = 0.0,
    dt: Any = 0.0,
    host_mode: Any = 0.0,
) -> jax.Array:
    """Pack 10 stage scalar constants consumed by the fused Pallas kinetic kernel."""
    return jnp.asarray(
        [
            psolvers["prefac_arakawa"],
            psolvers["prefac_cd_xz"],
            psolvers["prefac_cd_vp"],
            psolvers["prefac_hyp_xz"],
            psolvers["prefac_hyp_vp"],
            psolvers["rho_over_l"],
            a,
            b,
            dt,
            host_mode,
        ],
        dtype=jnp.float64,
    )
