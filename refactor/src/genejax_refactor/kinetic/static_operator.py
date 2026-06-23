"""JAX static Vlasov operator cache and kernels."""

from __future__ import annotations

import os
from functools import lru_cache
from math import factorial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse

from ._stencils import (
    vp_terms_all,
    xz_distribution_stencils_and_arakawa,
    xz_first_derivatives,
    xz_second_order_derivatives,
    y_first,
    y_first_hyper,
    y_first_hyper_toroidal,
    y_stencils,
    y_stencils_toroidal,
)

_PACKED_STATIC_ARRAY_KEYS = (
    "neighbor",
    "maps",
    "y_prefac",
    "is_compute",
    "abs_b",
    "curl_normb_y",
    "inv_g",
    "gyx",
    "gyz",
    "dabs_bdx",
    "dabs_bdy",
    "dabs_bdz",
    "dgyxdy_over_g",
    "dgyzdy_over_g",
    "dgyxdz_over_g",
    "dgyzdx_over_g",
    "vp",
    "mu",
    "prefac_buffer",
)


def structured_packed_static_arrays(arrays):
    """Return the active-row packed static-kernel view of structured metadata.

    This is the structured compute layout intended for kinetic hot paths:
    values remain packed by active mesh row, while ``arrays`` still carries the
    Cartesian row metadata needed for future RZ block ownership and halo plans.
    Dense tile sidecars are intentionally omitted from the kernel arguments.
    """

    if "structured_packed" not in arrays:
        raise ValueError("structured packed static RHS requires structured_packed metadata")
    missing = [name for name in _PACKED_STATIC_ARRAY_KEYS if name not in arrays]
    if missing:
        raise ValueError(f"structured packed static RHS is missing static arrays: {missing!r}")
    return {name: arrays[name] for name in _PACKED_STATIC_ARRAY_KEYS}


def _neighbor_accessor(context: Any) -> dict[tuple[int, int], np.ndarray]:
    raw = np.asarray(
        context.metadata["field_mesh"]["index_neighbor"],
        dtype=np.int64,
    )
    n_mesh = raw.shape[0]
    identity = np.arange(n_mesh, dtype=np.int64)
    out: dict[tuple[int, int], np.ndarray] = {}
    for oz in range(-2, 3):
        for ox in range(-2, 3):
            values = raw[:, oz + 2, ox + 2]
            out[(ox, oz)] = np.where(values > 0, values - 1, identity)
    return out


def _static_operator_cache(context: Any, n_mesh: int) -> dict[str, object]:
    cache = context.metadata.setdefault("_vlasov_static_operator_cache", {})
    if not cache:
        cache.update(
            {
                "maps": _map_operators(context, n_mesh),
                "y_prefac": _parallel_prefactors(context),
                "neighbor": _neighbor_accessor(context),
            }
        )
    return cache


def static_operator_cache(
    context: Any,
    n_mesh: int,
    jnp: Any,
    jsparse: Any,
) -> dict[str, object]:

    cache = context.metadata.setdefault("_vlasov_static_operator_jax_cache", {})
    if cache:
        return cache

    numpy_cache = _static_operator_cache(context, n_mesh)
    neighbor_np = numpy_cache["neighbor"]
    y_prefac_np = numpy_cache["y_prefac"]
    maps_np = numpy_cache["maps"]
    masks = context.metadata.get("mesh_masks", {})
    is_compute_np = np.asarray(masks.get("is_compute", np.ones(n_mesh)), dtype=np.float64)
    buf_zone = np.asarray(masks.get("buf_zone", np.zeros(n_mesh)), dtype=np.int32)
    scheme = context.run.numerical_scheme
    prefac_buffer = np.zeros(n_mesh, dtype=np.float64)
    prefac_buffer[np.isin(buf_zone, [1, 2, 4])] = float(scheme.buf_zone_strength)
    prefac_buffer[buf_zone == 3] = float(scheme.buf_zone_strength_axis)

    fields = context.equilibrium.fields
    geom = context.equilibrium.derived_geometry
    arrays = {
        "neighbor": {key: jnp.asarray(value, dtype=jnp.int32) for key, value in neighbor_np.items()},
        "maps": _jax_padded_maps(maps_np, n_mesh, jnp),
        "y_prefac": {key: jnp.asarray(value, dtype=jnp.float64) for key, value in y_prefac_np.items()},
        "is_compute": jnp.asarray(is_compute_np, dtype=jnp.float64),
        "abs_b": jnp.asarray(fields["absB"], dtype=jnp.float64),
        "curl_normb_y": jnp.asarray(geom["curl_normb_y"], dtype=jnp.float64),
        "inv_g": jnp.asarray(geom["inv_g"], dtype=jnp.float64),
        "gyx": jnp.asarray(fields["normb_R"], dtype=jnp.float64),
        "gyz": jnp.asarray(fields["normb_Z"], dtype=jnp.float64),
        "dabs_bdx": jnp.asarray(geom["dabsBdx"], dtype=jnp.float64),
        "dabs_bdy": jnp.asarray(geom["dabsBdy"], dtype=jnp.float64),
        "dabs_bdz": jnp.asarray(geom["dabsBdz"], dtype=jnp.float64),
        "dgyxdy_over_g": jnp.asarray(geom["dgyxdy_over_g"], dtype=jnp.float64),
        "dgyzdy_over_g": jnp.asarray(geom["dgyzdy_over_g"], dtype=jnp.float64),
        "dgyxdz_over_g": jnp.asarray(geom["dgyxdz_over_g"], dtype=jnp.float64),
        "dgyzdx_over_g": jnp.asarray(geom["dgyzdx_over_g"], dtype=jnp.float64),
        "vp": jnp.asarray(context.velocity.vp, dtype=jnp.float64),
        "mu": jnp.asarray(context.velocity.mu, dtype=jnp.float64),
        "prefac_buffer": jnp.asarray(prefac_buffer, dtype=jnp.float64),
    }
    prefactors = {
        "prefac_arakawa": jnp.asarray(
            1.0 / (12.0 * float(context.run.mesh.spacing_rz) * float(context.run.mesh.spacing_rz)),
            dtype=jnp.float64,
        ),
        "prefac_cd_xz": jnp.asarray(1.0 / float(context.run.mesh.spacing_rz), dtype=jnp.float64),
        "prefac_cd_vp": jnp.asarray(
            1.0 / float(context.velocity.vp[1] - context.velocity.vp[0]),
            dtype=jnp.float64,
        ),
        "prefac_h2": jnp.asarray(
            (float(context.run.normalization.rho_ref) / float(context.run.normalization.l_ref)) ** 2.0
            if context.run.gyrokinetic_system.with_nlin_polarization
            else 0.0,
            dtype=jnp.float64,
        ),
        "prefac_hyp_xz": jnp.asarray(float(scheme.hyp_xz), dtype=jnp.float64),
        "prefac_hyp_vp": jnp.asarray(float(scheme.hyp_vp), dtype=jnp.float64),
        "rho_over_l": jnp.asarray(
            float(context.run.normalization.rho_ref) / float(context.run.normalization.l_ref),
            dtype=jnp.float64,
        ),
    }
    species_params_by_name = {
        species.name: jnp.asarray(
            [
                float(species.mass),
                float(species.charge),
                float(species.temp_scaling),
                float(
                    species.temp_scaling
                    if context.run.gyrokinetic_system.with_bpar
                    else 0.0
                ),
                float(context.run.gyrokinetic_system.with_em_flutter),
            ],
            dtype=jnp.float64,
        )
        for species in context.run.species
    }
    with_bpar = bool(context.run.gyrokinetic_system.with_bpar)
    with_em_flutter = bool(context.run.gyrokinetic_system.with_em_flutter)
    with_nlin_polarization = bool(context.run.gyrokinetic_system.with_nlin_polarization)
    with_hyp_y = float(scheme.hyp_y) != 0.0
    with_hyp_xz = float(scheme.hyp_xz) != 0.0
    with_hyp_vp = float(scheme.hyp_vp) != 0.0
    with_buffer_diffusion = bool(np.any(prefac_buffer != 0.0))
    lax_map_axes = _static_lax_map_axes()
    use_lax_phi_map = "phi" in lax_map_axes
    use_lax_species_map = "species" in lax_map_axes
    use_lax_mu_map = "mu" in lax_map_axes

    def stack_kernel(f_stack, phi, apar, bpar, species_params_stack, arrays, prefactors):
        return static_stack_kernel(
            f_stack,
            phi,
            apar,
            bpar,
            species_params_stack,
            arrays,
            prefactors,
            with_bpar=with_bpar,
            with_em_flutter=with_em_flutter,
            with_nlin_polarization=with_nlin_polarization,
            with_hyp_y=with_hyp_y,
            with_hyp_xz=with_hyp_xz,
            with_hyp_vp=with_hyp_vp,
            with_buffer_diffusion=with_buffer_diffusion,
            use_lax_species_map=use_lax_species_map,
            use_lax_mu_map=use_lax_mu_map,
        )

    def stack_kernel_with_vp_terms(
        f_stack,
        phi,
        apar,
        bpar,
        dfdvp_stack,
        hyp_vp_stack,
        species_params_stack,
        arrays,
        prefactors,
    ):
        return static_stack_kernel(
            f_stack,
            phi,
            apar,
            bpar,
            species_params_stack,
            arrays,
            prefactors,
            dfdvp_stack=dfdvp_stack,
            hyp_vp_stack=hyp_vp_stack,
            with_bpar=with_bpar,
            with_em_flutter=with_em_flutter,
            with_nlin_polarization=with_nlin_polarization,
            with_hyp_y=with_hyp_y,
            with_hyp_xz=with_hyp_xz,
            with_hyp_vp=with_hyp_vp,
            with_buffer_diffusion=with_buffer_diffusion,
            use_lax_species_map=use_lax_species_map,
            use_lax_mu_map=use_lax_mu_map,
        )

    def toroidal_kernel(f, phi, apar, bpar, species_params_stack, arrays, prefactors):
        return static_toroidal_kernel(
            f,
            phi,
            apar,
            bpar,
            species_params_stack,
            arrays,
            prefactors,
            with_bpar=with_bpar,
            with_em_flutter=with_em_flutter,
            with_nlin_polarization=with_nlin_polarization,
            with_hyp_y=with_hyp_y,
            with_hyp_xz=with_hyp_xz,
            with_hyp_vp=with_hyp_vp,
            with_buffer_diffusion=with_buffer_diffusion,
            use_lax_phi_map=use_lax_phi_map,
            use_lax_species_map=use_lax_species_map,
            use_lax_mu_map=use_lax_mu_map,
        )

    def toroidal_kernel_with_vp_terms(
        f,
        phi,
        apar,
        bpar,
        dfdvp,
        hyp_vp,
        species_params_stack,
        arrays,
        prefactors,
    ):
        return static_toroidal_kernel(
            f,
            phi,
            apar,
            bpar,
            species_params_stack,
            arrays,
            prefactors,
            dfdvp_stack=dfdvp,
            hyp_vp_stack=hyp_vp,
            with_bpar=with_bpar,
            with_em_flutter=with_em_flutter,
            with_nlin_polarization=with_nlin_polarization,
            with_hyp_y=with_hyp_y,
            with_hyp_xz=with_hyp_xz,
            with_hyp_vp=with_hyp_vp,
            with_buffer_diffusion=with_buffer_diffusion,
            use_lax_phi_map=use_lax_phi_map,
            use_lax_species_map=use_lax_species_map,
            use_lax_mu_map=use_lax_mu_map,
        )

    def toroidal_kernel_with_vp_halo(
        f,
        phi,
        apar,
        bpar,
        vp_halo,
        species_params_stack,
        arrays,
        prefactors,
    ):
        return static_toroidal_kernel(
            f,
            phi,
            apar,
            bpar,
            species_params_stack,
            arrays,
            prefactors,
            vp_halo_stack=vp_halo,
            with_bpar=with_bpar,
            with_em_flutter=with_em_flutter,
            with_nlin_polarization=with_nlin_polarization,
            with_hyp_y=with_hyp_y,
            with_hyp_xz=with_hyp_xz,
            with_hyp_vp=with_hyp_vp,
            with_buffer_diffusion=with_buffer_diffusion,
            use_lax_phi_map=use_lax_phi_map,
            use_lax_species_map=use_lax_species_map,
            use_lax_mu_map=use_lax_mu_map,
        )

    def toroidal_center_kernel(
        f,
        phi,
        apar,
        bpar,
        species_params_stack,
        arrays,
        prefactors,
        *,
        local_start,
        local_size,
    ):
        return static_toroidal_center_kernel(
            f,
            phi,
            apar,
            bpar,
            species_params_stack,
            arrays,
            prefactors,
            local_start=local_start,
            local_size=local_size,
            with_bpar=with_bpar,
            with_em_flutter=with_em_flutter,
            with_nlin_polarization=with_nlin_polarization,
            with_hyp_y=with_hyp_y,
            with_hyp_xz=with_hyp_xz,
            with_hyp_vp=with_hyp_vp,
            with_buffer_diffusion=with_buffer_diffusion,
            use_lax_phi_map=use_lax_phi_map,
            use_lax_species_map=use_lax_species_map,
            use_lax_mu_map=use_lax_mu_map,
        )

    def toroidal_center_kernel_with_vp_terms(
        f,
        phi,
        apar,
        bpar,
        dfdvp,
        hyp_vp,
        species_params_stack,
        arrays,
        prefactors,
        *,
        local_start,
        local_size,
    ):
        return static_toroidal_center_kernel(
            f,
            phi,
            apar,
            bpar,
            species_params_stack,
            arrays,
            prefactors,
            local_start=local_start,
            local_size=local_size,
            dfdvp_stack=dfdvp,
            hyp_vp_stack=hyp_vp,
            with_bpar=with_bpar,
            with_em_flutter=with_em_flutter,
            with_nlin_polarization=with_nlin_polarization,
            with_hyp_y=with_hyp_y,
            with_hyp_xz=with_hyp_xz,
            with_hyp_vp=with_hyp_vp,
            with_buffer_diffusion=with_buffer_diffusion,
            use_lax_phi_map=use_lax_phi_map,
            use_lax_species_map=use_lax_species_map,
            use_lax_mu_map=use_lax_mu_map,
        )

    cache.update(
        {
            "arrays": arrays,
            "prefactors": prefactors,
            "species_params_by_name": species_params_by_name,
            "stack_kernel": jax.jit(stack_kernel),
            "stack_kernel_with_vp_terms": jax.jit(stack_kernel_with_vp_terms),
            "toroidal_kernel": jax.jit(toroidal_kernel),
            "toroidal_kernel_with_vp_terms": jax.jit(toroidal_kernel_with_vp_terms),
            "toroidal_kernel_with_vp_halo": jax.jit(toroidal_kernel_with_vp_halo),
            "toroidal_center_kernel": jax.jit(
                toroidal_center_kernel,
                static_argnames=("local_start", "local_size"),
            ),
            "toroidal_center_kernel_with_vp_terms": jax.jit(
                toroidal_center_kernel_with_vp_terms,
                static_argnames=("local_start", "local_size"),
            ),
        }
    )
    return cache




def _map_operators(context: Any, n_mesh: int) -> dict[str, sparse.csr_matrix]:
    return {
        "mm": _csr_matrix(context.equilibrium.map_matrices["map_negative2_plane001"], n_mesh),
        "m": _csr_matrix(context.equilibrium.map_matrices["map_negative1_plane001"], n_mesh),
        "p": _csr_matrix(context.equilibrium.map_matrices["map_positive1_plane001"], n_mesh),
        "pp": _csr_matrix(context.equilibrium.map_matrices["map_positive2_plane001"], n_mesh),
    }


def _csr_matrix(csr: dict[str, np.ndarray], n_mesh: int) -> sparse.csr_matrix:
    indptr = np.asarray(csr["i"], dtype=np.int64) - 1
    indices = np.asarray(csr["j"], dtype=np.int64) - 1
    data = np.asarray(csr["val"], dtype=np.float64)
    return sparse.csr_matrix((data, indices, indptr), shape=(n_mesh, n_mesh))


def _jax_padded_maps(maps: dict[str, sparse.csr_matrix], n_mesh: int, jnp: Any) -> dict[str, dict[str, Any]]:
    """Convert fixed PARALLAX map matrices to padded row gathers for JAX."""

    max_nnz = max(int(np.diff(matrix.indptr).max(initial=0)) for matrix in maps.values())
    result = {}
    for name, matrix in maps.items():
        csr = matrix.tocsr()
        indices = np.zeros((n_mesh, max_nnz), dtype=np.int32)
        data = np.zeros((n_mesh, max_nnz), dtype=np.float64)
        for row in range(n_mesh):
            start = int(csr.indptr[row])
            end = int(csr.indptr[row + 1])
            width = end - start
            if width == 0:
                continue
            indices[row, :width] = csr.indices[start:end]
            data[row, :width] = csr.data[start:end]
        result[name] = {
            "indices": jnp.asarray(indices, dtype=jnp.int32),
            "data": jnp.asarray(data, dtype=jnp.float64),
        }
    return result


def prepare_field_terms(
    phi,
    apar,
    bpar,
    arrays,
    prefactors,
    *,
    with_bpar: bool,
    with_nlin_polarization: bool,
):

    dphidx, dphidz = xz_first_derivatives(phi, arrays["neighbor"], prefactors["prefac_cd_xz"])
    dadx, dadz = xz_first_derivatives(apar, arrays["neighbor"], prefactors["prefac_cd_xz"])
    if with_bpar:
        dbpdx, dbpdz = xz_first_derivatives(bpar, arrays["neighbor"], prefactors["prefac_cd_xz"])
    else:
        dbpdx = jnp.zeros_like(phi)
        dbpdz = jnp.zeros_like(phi)
    if with_nlin_polarization:
        dphidx_h2, dphidz_h2 = xz_second_order_derivatives(
            phi,
            arrays["neighbor"],
            prefactors["prefac_cd_xz"],
        )
        h2 = -prefactors["prefac_h2"] * (dphidx_h2 * dphidx_h2 + dphidz_h2 * dphidz_h2) / (
            2.0 * arrays["abs_b"] * arrays["abs_b"]
        )
        dh2dx, dh2dz = xz_first_derivatives(h2, arrays["neighbor"], prefactors["prefac_cd_xz"])
    else:
        h2 = jnp.zeros_like(phi)
        dh2dx = jnp.zeros_like(phi)
        dh2dz = jnp.zeros_like(phi)
    phi_y = y_stencils(phi, arrays["maps"])
    apar_y = y_stencils(apar, arrays["maps"])
    if with_bpar:
        bpar_y = y_stencils(bpar, arrays["maps"])
    if with_nlin_polarization:
        h2_y = y_stencils(h2, arrays["maps"])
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
    prefactors,
    *,
    with_bpar: bool,
    with_nlin_polarization: bool,
):

    phi = phi_all[phi_index]
    apar = apar_all[phi_index]
    bpar = bpar_all[phi_index]
    dphidx, dphidz = xz_first_derivatives(phi, arrays["neighbor"], prefactors["prefac_cd_xz"])
    dadx, dadz = xz_first_derivatives(apar, arrays["neighbor"], prefactors["prefac_cd_xz"])
    if with_bpar:
        dbpdx, dbpdz = xz_first_derivatives(bpar, arrays["neighbor"], prefactors["prefac_cd_xz"])
    else:
        dbpdx = jnp.zeros_like(phi)
        dbpdz = jnp.zeros_like(phi)
    if with_nlin_polarization:
        def h2_plane(phi_plane):
            dphidx_h2, dphidz_h2 = xz_second_order_derivatives(
                phi_plane,
                arrays["neighbor"],
                prefactors["prefac_cd_xz"],
            )
            return -prefactors["prefac_h2"] * (dphidx_h2 * dphidx_h2 + dphidz_h2 * dphidz_h2) / (
                2.0 * arrays["abs_b"] * arrays["abs_b"]
            )

        h2_all = jax.vmap(h2_plane)(phi_all)
        h2 = h2_all[phi_index]
        dh2dx, dh2dz = xz_first_derivatives(h2, arrays["neighbor"], prefactors["prefac_cd_xz"])
    else:
        h2_all = jnp.zeros_like(phi_all)
        h2 = jnp.zeros_like(phi)
        dh2dx = jnp.zeros_like(phi)
        dh2dz = jnp.zeros_like(phi)
    phi_y = y_stencils_toroidal(phi_all, arrays["maps"], phi_index)
    apar_y = y_stencils_toroidal(apar_all, arrays["maps"], phi_index)
    if with_bpar:
        bpar_y = y_stencils_toroidal(bpar_all, arrays["maps"], phi_index)
    if with_nlin_polarization:
        h2_y = y_stencils_toroidal(h2_all, arrays["maps"], phi_index)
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


def static_stack_kernel(
    f_stack,
    phi,
    apar,
    bpar,
    species_params_stack,
    arrays,
    prefactors,
    *,
    dfdvp_stack=None,
    hyp_vp_stack=None,
    vp_halo_stack=None,
    with_bpar: bool,
    with_em_flutter: bool,
    with_nlin_polarization: bool,
    with_hyp_y: bool,
    with_hyp_xz: bool,
    with_hyp_vp: bool,
    with_buffer_diffusion: bool,
    use_lax_species_map: bool = False,
    use_lax_mu_map: bool = False,
):

    field_terms = prepare_field_terms(
        phi,
        apar,
        bpar,
        arrays,
        prefactors,
        with_bpar=with_bpar,
        with_nlin_polarization=with_nlin_polarization,
    )

    use_external_vp_terms = dfdvp_stack is not None and hyp_vp_stack is not None

    def species_body(f, species_params, dfdvp, hyp_vp):
        return static_species_kernel(
            f,
            phi,
            apar,
            bpar,
            field_terms,
            species_params,
            arrays,
            prefactors,
            dfdvp_all=dfdvp,
            hyp_vp_all=hyp_vp,
            use_external_vp_terms=use_external_vp_terms,
            with_bpar=with_bpar,
            with_em_flutter=with_em_flutter,
            with_hyp_y=with_hyp_y,
            with_hyp_xz=with_hyp_xz,
            with_hyp_vp=with_hyp_vp,
            with_buffer_diffusion=with_buffer_diffusion,
            use_lax_mu_map=use_lax_mu_map,
        )

    if not use_external_vp_terms:
        dfdvp_stack = f_stack
        hyp_vp_stack = f_stack
    if use_lax_species_map:
        species_items = (f_stack, species_params_stack, dfdvp_stack, hyp_vp_stack)
        return jax.lax.map(lambda item: species_body(*item), species_items)
    return jax.vmap(species_body, in_axes=(0, 0, 0, 0))(
        f_stack,
        species_params_stack,
        dfdvp_stack,
        hyp_vp_stack,
    )


def static_toroidal_kernel(
    f,
    phi,
    apar,
    bpar,
    species_params_stack,
    arrays,
    prefactors,
    *,
    dfdvp_stack=None,
    hyp_vp_stack=None,
    vp_halo_stack=None,
    with_bpar: bool,
    with_em_flutter: bool,
    with_nlin_polarization: bool,
    with_hyp_y: bool,
    with_hyp_xz: bool,
    with_hyp_vp: bool,
    with_buffer_diffusion: bool,
    use_lax_phi_map: bool = False,
    use_lax_species_map: bool = False,
    use_lax_mu_map: bool = False,
):

    use_external_vp_terms = dfdvp_stack is not None and hyp_vp_stack is not None
    use_vp_halo_terms = vp_halo_stack is not None
    if not use_external_vp_terms:
        dfdvp_stack = f
        hyp_vp_stack = f

    def plane_body(phi_index):
        field_terms = prepare_field_terms_toroidal(
            phi,
            apar,
            bpar,
            phi_index,
            arrays,
            prefactors,
            with_bpar=with_bpar,
            with_nlin_polarization=with_nlin_polarization,
        )

        def species_body(species_index, species_params):
            return static_species_kernel(
                f[phi_index, species_index],
                phi[phi_index],
                apar[phi_index],
                bpar[phi_index],
                field_terms,
                species_params,
                arrays,
                prefactors,
                dfdvp_all=dfdvp_stack[phi_index, species_index],
                hyp_vp_all=hyp_vp_stack[phi_index, species_index],
                vp_halo_all=vp_halo_stack[phi_index, species_index] if use_vp_halo_terms else None,
                use_external_vp_terms=use_external_vp_terms,
                use_vp_halo_terms=use_vp_halo_terms,
                with_bpar=with_bpar,
                with_em_flutter=with_em_flutter,
                with_hyp_y=with_hyp_y,
                with_hyp_xz=with_hyp_xz,
                with_hyp_vp=with_hyp_vp,
                with_buffer_diffusion=with_buffer_diffusion,
                f_toroidal=f[:, species_index],
                phi_index=phi_index,
                use_lax_mu_map=use_lax_mu_map,
            )

        if use_lax_species_map:
            species_indices = jnp.arange(f.shape[1])
            return jax.lax.map(lambda item: species_body(*item), (species_indices, species_params_stack))
        return jax.vmap(species_body)(jnp.arange(f.shape[1]), species_params_stack)

    if use_lax_phi_map:
        return jax.lax.map(plane_body, jnp.arange(f.shape[0]))
    return jax.vmap(plane_body)(jnp.arange(f.shape[0]))


def static_toroidal_center_kernel(
    f,
    phi,
    apar,
    bpar,
    species_params_stack,
    arrays,
    prefactors,
    *,
    local_start: int,
    local_size: int,
    dfdvp_stack=None,
    hyp_vp_stack=None,
    vp_halo_stack=None,
    with_bpar: bool,
    with_em_flutter: bool,
    with_nlin_polarization: bool,
    with_hyp_y: bool,
    with_hyp_xz: bool,
    with_hyp_vp: bool,
    with_buffer_diffusion: bool,
    use_lax_phi_map: bool = False,
    use_lax_species_map: bool = False,
    use_lax_mu_map: bool = False,
):

    start = int(local_start)
    size = int(local_size)
    use_external_vp_terms = dfdvp_stack is not None and hyp_vp_stack is not None
    use_vp_halo_terms = vp_halo_stack is not None
    if not use_external_vp_terms:
        dfdvp_stack = f
        hyp_vp_stack = f

    def plane_body(phi_index):
        field_terms = prepare_field_terms_toroidal(
            phi,
            apar,
            bpar,
            phi_index,
            arrays,
            prefactors,
            with_bpar=with_bpar,
            with_nlin_polarization=with_nlin_polarization,
        )

        def species_body(species_index, species_params):
            return static_species_kernel(
                f[phi_index, species_index],
                phi[phi_index],
                apar[phi_index],
                bpar[phi_index],
                field_terms,
                species_params,
                arrays,
                prefactors,
                dfdvp_all=dfdvp_stack[phi_index, species_index],
                hyp_vp_all=hyp_vp_stack[phi_index, species_index],
                vp_halo_all=vp_halo_stack[phi_index, species_index] if use_vp_halo_terms else None,
                use_external_vp_terms=use_external_vp_terms,
                use_vp_halo_terms=use_vp_halo_terms,
                with_bpar=with_bpar,
                with_em_flutter=with_em_flutter,
                with_hyp_y=with_hyp_y,
                with_hyp_xz=with_hyp_xz,
                with_hyp_vp=with_hyp_vp,
                with_buffer_diffusion=with_buffer_diffusion,
                f_toroidal=f[:, species_index],
                phi_index=phi_index,
                use_lax_mu_map=use_lax_mu_map,
            )

        if use_lax_species_map:
            species_indices = jnp.arange(f.shape[1])
            return jax.lax.map(lambda item: species_body(*item), (species_indices, species_params_stack))
        return jax.vmap(species_body)(jnp.arange(f.shape[1]), species_params_stack)

    phi_indices = jnp.arange(start, start + size)
    if use_lax_phi_map:
        return jax.lax.map(plane_body, phi_indices)
    return jax.vmap(plane_body)(phi_indices)


def static_species_kernel(
    f,
    phi,
    apar,
    bpar,
    field_terms,
    species_params,
    arrays,
    prefactors,
    *,
    dfdvp_all,
    hyp_vp_all,
    vp_halo_all=None,
    use_external_vp_terms: bool,
    use_vp_halo_terms: bool = False,
    with_bpar: bool,
    with_em_flutter: bool,
    with_hyp_y: bool,
    with_hyp_xz: bool,
    with_hyp_vp: bool,
    with_buffer_diffusion: bool,
    f_toroidal=None,
    phi_index=None,
    use_lax_mu_map: bool = False,
):

    mass, charge, temp_scaling, prefac_bpar, with_em_flutter_param = species_params
    prefac_bps = jnp.sqrt(2.0 * mass * temp_scaling) * prefactors["rho_over_l"] / charge
    prefac_orth = prefactors["rho_over_l"] / charge
    prefac_par = 1.0 / jnp.sqrt(2.0 * mass * temp_scaling)
    if with_em_flutter:
        prefac_flutter_xyz = with_em_flutter_param * jnp.sqrt(2.0 * temp_scaling / mass) * charge
        prefac_flutter_vp = with_em_flutter_param * prefactors["rho_over_l"] / jnp.sqrt(
            2.0 * mass * temp_scaling
        )
    else:
        prefac_flutter_xyz = jnp.asarray(0.0, dtype=f.dtype)
        prefac_flutter_vp = jnp.asarray(0.0, dtype=f.dtype)

    n_mu = f.shape[2]
    vp_row = arrays["vp"][None, :]
    bps = arrays["abs_b"][:, None] + prefac_bps * arrays["curl_normb_y"][:, None] * vp_row
    grad_h_x_base = charge * field_terms["dphidx"] + mass * field_terms["dh2dx"]
    grad_h_y_base = charge * field_terms["dphidy"] + mass * field_terms["dh2dy"]
    grad_h_z_base = charge * field_terms["dphidz"] + mass * field_terms["dh2dz"]
    grad_h_x_mu = temp_scaling * arrays["dabs_bdx"]
    grad_h_y_mu = temp_scaling * arrays["dabs_bdy"]
    grad_h_z_mu = temp_scaling * arrays["dabs_bdz"]
    if with_bpar:
        grad_h_x_mu = grad_h_x_mu + prefac_bpar * field_terms["dbpdx"]
        grad_h_y_mu = grad_h_y_mu + prefac_bpar * field_terms["dbpdy"]
        grad_h_z_mu = grad_h_z_mu + prefac_bpar * field_terms["dbpdz"]
    zeta_base_no_mu = (
        charge * phi[..., None]
        - prefac_flutter_xyz * apar[..., None] * vp_row
        + mass * field_terms["h2"][..., None]
    )
    if f_toroidal is None:
        dfdy_all, hyp_y_all = y_first_hyper(
            f,
            arrays["maps"],
            arrays["y_prefac"],
            with_hyp_y=with_hyp_y,
        )
    else:
        dfdy_all, hyp_y_all = y_first_hyper_toroidal(
            f,
            f_toroidal,
            arrays["maps"],
            arrays["y_prefac"],
            phi_index,
            with_hyp_y=with_hyp_y,
        )
    if use_external_vp_terms:
        dfdvp_stage_all = dfdvp_all
        hyp_vp_stage_all = hyp_vp_all
    elif not use_vp_halo_terms:
        dfdvp_stage_all, hyp_vp_stage_all = vp_terms_all(
            f,
            prefactors["prefac_cd_vp"],
            prefactors["prefac_hyp_vp"],
            with_hyp_vp=with_hyp_vp,
        )

    def mu_body(m_index):
        mu_value = arrays["mu"][m_index]
        grad_h_x = grad_h_x_base + mu_value * grad_h_x_mu
        grad_h_y = grad_h_y_base + mu_value * grad_h_y_mu
        grad_h_z = grad_h_z_base + mu_value * grad_h_z_mu
        f_mu = f[:, :, m_index]
        dfdy = dfdy_all[:, :, m_index]
        hyp_y = hyp_y_all[:, :, m_index]
        zeta_base = zeta_base_no_mu
        if with_bpar:
            zeta_base = zeta_base + prefac_bpar * mu_value * bpar[..., None]
        arakawa_bracket, dfdx, dfdz, hyp_xz, dif_xz = xz_distribution_stencils_and_arakawa(
            zeta_base,
            f_mu,
            arrays["neighbor"],
            prefactors["prefac_cd_xz"],
            prefactors["prefac_hyp_xz"],
            arrays["prefac_buffer"][:, None],
            with_hyp_xz=with_hyp_xz,
            with_buffer_diffusion=with_buffer_diffusion,
        )
        if use_vp_halo_terms:
            dfdvp, hyp_vp = vp_terms_from_halo_mu(
                vp_halo_all[:, :, m_index],
                f_mu,
                prefactors["prefac_cd_vp"],
                prefactors["prefac_hyp_vp"],
                with_hyp_vp=with_hyp_vp,
            )
        else:
            dfdvp = dfdvp_stage_all[:, :, m_index]
            hyp_vp = hyp_vp_stage_all[:, :, m_index]

        grad_h_y_flutter = grad_h_y[..., None] - prefac_flutter_xyz * field_terms["dady"][..., None] * vp_row
        pb = prefactors["prefac_arakawa"] * arakawa_bracket
        pb = pb - dfdz * (
            -mu_value * temp_scaling * arrays["dabs_bdx"][:, None]
            + arrays["gyx"][:, None] * grad_h_y_flutter
        )
        pb = pb - dfdx * (
            mu_value * temp_scaling * arrays["dabs_bdz"][:, None]
            - arrays["gyz"][:, None] * grad_h_y_flutter
        )
        pb = pb - dfdy * (
            -arrays["gyx"][:, None]
            * (grad_h_z[..., None] - prefac_flutter_xyz * field_terms["dadz"][..., None] * vp_row)
            + arrays["gyz"][:, None]
            * (grad_h_x[..., None] - prefac_flutter_xyz * field_terms["dadx"][..., None] * vp_row)
        )
        bx_adv = pb * arrays["inv_g"][:, None] * prefac_orth

        bs_adv = -2.0 * prefac_par * arrays["abs_b"][:, None] * dfdy * vp_row
        bs_adv = bs_adv + 2.0 * prefac_orth * vp_row * vp_row * (
            -arrays["dgyzdy_over_g"][:, None] * dfdx
            + (arrays["dgyzdx_over_g"] - arrays["dgyxdz_over_g"])[:, None] * dfdy
            + arrays["dgyxdy_over_g"][:, None] * dfdz
        )
        bs_adv = bs_adv * temp_scaling

        curvature_grad = (
            -arrays["dgyzdy_over_g"] * grad_h_x
            + (arrays["dgyzdx_over_g"] - arrays["dgyxdz_over_g"]) * grad_h_y
            + arrays["dgyxdy_over_g"] * grad_h_z
        )
        flutter_grad = (
            grad_h_x * (field_terms["dadz"] - arrays["gyz"] * field_terms["dady"])
            + grad_h_z * (arrays["gyx"] * field_terms["dady"] - field_terms["dadx"])
            + grad_h_y * (arrays["gyz"] * field_terms["dadx"] - arrays["gyx"] * field_terms["dadz"])
        )
        vp_adv = prefac_par * arrays["abs_b"][:, None] * grad_h_y[..., None] * dfdvp
        vp_adv = vp_adv - prefac_orth * curvature_grad[..., None] * vp_row * dfdvp
        vp_adv = vp_adv - prefac_flutter_vp * arrays["inv_g"][:, None] * flutter_grad[..., None] * dfdvp

        return (
            (bs_adv + bx_adv + vp_adv) / bps
            + hyp_xz
            + hyp_vp
            + hyp_y
            + dif_xz
        ) * arrays["is_compute"][:, None]

    if use_lax_mu_map:
        mu_planes = jax.lax.map(mu_body, jnp.arange(n_mu))
    else:
        mu_planes = jax.vmap(mu_body)(jnp.arange(n_mu))
    return jnp.transpose(mu_planes, (1, 2, 0))


def vp_terms_from_halo_all(halo, distribution, prefac_cd_vp, prefac_hyp_vp, *, with_hyp_vp: bool):
    width = 2
    local_v = int(distribution.shape[1])
    center = halo[:, width : width + local_v, :]
    right1 = halo[:, width + 1 : width + 1 + local_v, :]
    right2 = halo[:, width + 2 : width + 2 + local_v, :]
    left1 = halo[:, width - 1 : width - 1 + local_v, :]
    left2 = halo[:, width - 2 : width - 2 + local_v, :]
    dfdvp = prefac_cd_vp * (-right2 / 12.0 + 2.0 * right1 / 3.0 - 2.0 * left1 / 3.0 + left2 / 12.0)
    if with_hyp_vp:
        hyp_vp = -prefac_hyp_vp * (left2 - 4.0 * left1 + 6.0 * center - 4.0 * right1 + right2)
    else:
        hyp_vp = jnp.zeros_like(distribution)
    return dfdvp, hyp_vp


def vp_terms_from_halo_mu(halo_mu, distribution_mu, prefac_cd_vp, prefac_hyp_vp, *, with_hyp_vp: bool):
    width = 2
    local_v = int(distribution_mu.shape[1])
    center = halo_mu[:, width : width + local_v]
    right1 = halo_mu[:, width + 1 : width + 1 + local_v]
    right2 = halo_mu[:, width + 2 : width + 2 + local_v]
    left1 = halo_mu[:, width - 1 : width - 1 + local_v]
    left2 = halo_mu[:, width - 2 : width - 2 + local_v]
    dfdvp = prefac_cd_vp * (-right2 / 12.0 + 2.0 * right1 / 3.0 - 2.0 * left1 / 3.0 + left2 / 12.0)
    if with_hyp_vp:
        hyp_vp = -prefac_hyp_vp * (left2 - 4.0 * left1 + 6.0 * center - 4.0 * right1 + right2)
    else:
        hyp_vp = jnp.zeros_like(distribution_mu)
    return dfdvp, hyp_vp


def _static_lax_map_axes() -> frozenset[str]:
    # Keep phi sequential by default to preserve the future phi-sharded execution
    # shape, but batch species and mu locally for GPU throughput.
    raw = os.environ.get("GENEJAX_STATIC_LAX_MAP_AXES", "")
    if not raw.strip():
        return frozenset({"phi"})
    values = {item.strip().lower() for item in raw.replace(";", ",").split(",") if item.strip()}
    if "all" in values:
        return frozenset({"phi", "species", "mu"})
    if "none" in values:
        return frozenset()
    allowed = {"phi", "species", "mu"}
    unknown = values - allowed
    if unknown:
        raise ValueError(
            "GENEJAX_STATIC_LAX_MAP_AXES contains unsupported axes "
            f"{sorted(unknown)!r}; supported axes are phi,species,mu,all,none."
        )
    return frozenset(values)


def _parallel_prefactors(context: Any) -> dict[str, np.ndarray]:
    fll = context.equilibrium.fieldline_lengths
    y_mm = np.asarray(fll["fll_negative2"], dtype=np.float64)
    y_m = np.asarray(fll["fll_negative1"], dtype=np.float64)
    y_p = np.asarray(fll["fll_positive1"], dtype=np.float64)
    y_pp = np.asarray(fll["fll_positive2"], dtype=np.float64)
    n_mesh = y_mm.size
    coeffs_first = np.zeros((n_mesh, 5), dtype=np.float64)
    coeffs_fourth = np.zeros((n_mesh, 5), dtype=np.float64)
    is_compute = np.asarray(
        context.metadata.get("mesh_masks", {}).get("is_compute", np.ones(n_mesh)),
        dtype=np.float64,
    )
    for i in range(n_mesh):
        if is_compute[i] != 1.0:
            continue
        nodes = (-y_mm[i], -y_m[i], 0.0, y_p[i], y_pp[i])
        coeffs_first[i] = _finite_difference_weights(nodes, 1)
        coeffs_fourth[i] = _finite_difference_weights(nodes, 4)
    hyp_y = float(context.run.numerical_scheme.hyp_y)
    return {
        "cd_mm": coeffs_first[:, 0],
        "cd_m": coeffs_first[:, 1],
        "cd_o": coeffs_first[:, 2],
        "cd_p": coeffs_first[:, 3],
        "cd_pp": coeffs_first[:, 4],
        "hyp_mm": hyp_y * coeffs_fourth[:, 0],
        "hyp_m": hyp_y * coeffs_fourth[:, 1],
        "hyp_o": hyp_y * coeffs_fourth[:, 2],
        "hyp_p": hyp_y * coeffs_fourth[:, 3],
        "hyp_pp": hyp_y * coeffs_fourth[:, 4],
    }


@lru_cache(maxsize=4096)
def _finite_difference_weights(nodes: tuple[float, ...], derivative_order: int) -> np.ndarray:
    x = np.asarray(nodes, dtype=np.float64)
    a = np.vstack([x**power for power in range(x.size)])
    b = np.zeros(x.size, dtype=np.float64)
    b[derivative_order] = float(factorial(derivative_order))
    return np.linalg.solve(a, b)
