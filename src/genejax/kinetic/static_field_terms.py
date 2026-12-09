"""Electromagnetic field derivative preparation for static Vlasov kernels."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from genejax.kinetic._stencils import (
    skew_parallel_derivative,
    xz_first_derivatives,
    xz_second_order_derivatives,
    y_first,
    y_stencils,
    y_stencils_toroidal,
)
from genejax.kinetic.static_geometry import resolve_parallel_stencil


def prepare_field_terms(
    phi,
    apar,
    bpar,
    arrays,
    psolvers,
    *,
    with_bpar: bool,
    with_nlin_polarization: bool,
    parallel_stencil: str | None = None,
    map_backend: str | None = None,
    map_batch_rows: int | None = None,
):
    if resolve_parallel_stencil(parallel_stencil) == "skew":
        raise NotImplementedError("the skew parallel stencil needs the toroidal field-term path")

    dphidx, dphidz = xz_first_derivatives(phi, arrays["neighbor"], psolvers["prefac_cd_xz"])
    dadx, dadz = xz_first_derivatives(apar, arrays["neighbor"], psolvers["prefac_cd_xz"])
    if with_bpar:
        dbpdx, dbpdz = xz_first_derivatives(bpar, arrays["neighbor"], psolvers["prefac_cd_xz"])
    else:
        dbpdx = jnp.zeros_like(phi)
        dbpdz = jnp.zeros_like(phi)
    if with_nlin_polarization:
        dphidx_h2, dphidz_h2 = xz_second_order_derivatives(
            phi,
            arrays["neighbor"],
            psolvers["prefac_cd_xz"],
        )
        h2 = -psolvers["prefac_h2"] * (dphidx_h2 * dphidx_h2 + dphidz_h2 * dphidz_h2) / (
            2.0 * arrays["abs_b"] * arrays["abs_b"]
        )
        dh2dx, dh2dz = xz_first_derivatives(h2, arrays["neighbor"], psolvers["prefac_cd_xz"])
    else:
        h2 = jnp.zeros_like(phi)
        dh2dx = jnp.zeros_like(phi)
        dh2dz = jnp.zeros_like(phi)
    phi_y = y_stencils(phi, arrays["maps"], map_backend=map_backend, map_batch_rows=map_batch_rows)
    apar_y = y_stencils(apar, arrays["maps"], map_backend=map_backend, map_batch_rows=map_batch_rows)
    if with_bpar:
        bpar_y = y_stencils(bpar, arrays["maps"], map_backend=map_backend, map_batch_rows=map_batch_rows)
    if with_nlin_polarization:
        h2_y = y_stencils(h2, arrays["maps"], map_backend=map_backend, map_batch_rows=map_batch_rows)
    return {
        "dphidx": dphidx,
        "dphidz": dphidz,
        "dadx": dadx,
        "dadz": dadz,
        "dbpdx": dbpdx,
        "dbpdz": dbpdz,
        "h2": h2,
        "dh2dx": dh2dx,
        "dh2dz": dh2dz,
        "dphidy": y_first(phi, phi_y, arrays["y_prefac"]),
        "dady": y_first(apar, apar_y, arrays["y_prefac"]),
        "dbpdy": y_first(bpar, bpar_y, arrays["y_prefac"]) if with_bpar else jnp.zeros_like(phi),
        "dh2dy": y_first(h2, h2_y, arrays["y_prefac"]) if with_nlin_polarization else jnp.zeros_like(phi),
    }


def prepare_field_terms_toroidal(
    phi_all,
    apar_all,
    bpar_all,
    phi_index,
    arrays,
    psolvers,
    *,
    with_bpar: bool,
    with_nlin_polarization: bool,
    parallel_stencil: str | None = None,
    map_backend: str | None = None,
    map_batch_rows: int | None = None,
):
    stencil = resolve_parallel_stencil(parallel_stencil)
    phi = phi_all[phi_index]
    apar = apar_all[phi_index]
    bpar = bpar_all[phi_index]
    dphidx, dphidz = xz_first_derivatives(phi, arrays["neighbor"], psolvers["prefac_cd_xz"])
    dadx, dadz = xz_first_derivatives(apar, arrays["neighbor"], psolvers["prefac_cd_xz"])
    if with_bpar:
        dbpdx, dbpdz = xz_first_derivatives(bpar, arrays["neighbor"], psolvers["prefac_cd_xz"])
    else:
        dbpdx = jnp.zeros_like(phi)
        dbpdz = jnp.zeros_like(phi)
    if with_nlin_polarization:
        def h2_plane(phi_plane):
            dphidx_h2, dphidz_h2 = xz_second_order_derivatives(
                phi_plane,
                arrays["neighbor"],
                psolvers["prefac_cd_xz"],
            )
            return -psolvers["prefac_h2"] * (dphidx_h2 * dphidx_h2 + dphidz_h2 * dphidz_h2) / (
                2.0 * arrays["abs_b"] * arrays["abs_b"]
            )

        h2_all = jax.vmap(h2_plane)(phi_all)
        h2 = h2_all[phi_index]
        dh2dx, dh2dz = xz_first_derivatives(h2, arrays["neighbor"], psolvers["prefac_cd_xz"])
    else:
        h2_all = jnp.zeros_like(phi_all)
        h2 = jnp.zeros_like(phi)
        dh2dx = jnp.zeros_like(phi)
        dh2dz = jnp.zeros_like(phi)
    phi_y = y_stencils_toroidal(
        phi_all, arrays["maps"], phi_index, map_backend=map_backend, map_batch_rows=map_batch_rows
    )
    apar_y = y_stencils_toroidal(
        apar_all, arrays["maps"], phi_index, map_backend=map_backend, map_batch_rows=map_batch_rows
    )
    if with_bpar:
        bpar_y = y_stencils_toroidal(
            bpar_all, arrays["maps"], phi_index, map_backend=map_backend, map_batch_rows=map_batch_rows
        )
    if with_nlin_polarization:
        h2_y = y_stencils_toroidal(
            h2_all, arrays["maps"], phi_index, map_backend=map_backend, map_batch_rows=map_batch_rows
        )

    def parallel(center, center_all, mapped):
        native = y_first(center, mapped, arrays["y_prefac"])
        if stencil != "skew":
            return native
        return skew_parallel_derivative(
            center,
            center_all,
            arrays["maps"],
            arrays["y_prefac"],
            phi_index,
            native,
            map_backend=map_backend,
            map_batch_rows=map_batch_rows,
        )

    return {
        "dphidx": dphidx,
        "dphidz": dphidz,
        "dadx": dadx,
        "dadz": dadz,
        "dbpdx": dbpdx,
        "dbpdz": dbpdz,
        "h2": h2,
        "dh2dx": dh2dx,
        "dh2dz": dh2dz,
        "dphidy": parallel(phi, phi_all, phi_y),
        "dady": parallel(apar, apar_all, apar_y),
        "dbpdy": parallel(bpar, bpar_all, bpar_y) if with_bpar else jnp.zeros_like(phi),
        "dh2dy": parallel(h2, h2_all, h2_y) if with_nlin_polarization else jnp.zeros_like(phi),
    }
