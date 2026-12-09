"""JAX static Vlasov operator cache and kernels."""

from __future__ import annotations

from functools import lru_cache
from math import factorial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.custom_batching import custom_vmap
from scipy import sparse

from genejax.model.policies import KernelTuningPolicy, PhysicsPolicy

from ._stencils import (
    skew_parallel_derivative,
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


def _resolve_parallel_stencil(parallel_stencil: str | None = None) -> str:
    if parallel_stencil is not None:
        return PhysicsPolicy(parallel_stencil=parallel_stencil).parallel_stencil  # type: ignore[arg-type]
    return PhysicsPolicy.from_env().parallel_stencil


@custom_vmap
def _batchable_barrier(values):
    """Preserve the fusion boundary under species vmap on JAX 0.4.34."""
    return jax.lax.optimization_barrier(values)


@_batchable_barrier.def_vmap
def _batchable_barrier_rule(axis_size, in_batched, values):
    return jax.lax.optimization_barrier(values), in_batched[0]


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


def _static_operator_cache(
    context: Any,
    n_mesh: int,
    *,
    parallel_stencil: str | None = None,
) -> dict[str, object]:
    stencil = _resolve_parallel_stencil(parallel_stencil)
    by_stencil = context.metadata.setdefault("_vlasov_static_operator_cache", {})
    cache = by_stencil.get(stencil)
    if cache is None:
        cache = {
            "maps": _map_operators(context, n_mesh, parallel_stencil=stencil),
            "y_prefac": _parallel_psolvers(context, parallel_stencil=stencil),
            "neighbor": _neighbor_accessor(context),
        }
        by_stencil[stencil] = cache
    return cache


def static_operator_cache(
    context: Any,
    n_mesh: int,
    jnp: Any,
    jsparse: Any,
    *,
    physics_policy: PhysicsPolicy | None = None,
    kernel_policy: KernelTuningPolicy | None = None,
) -> dict[str, object]:
    physics = PhysicsPolicy.from_env() if physics_policy is None else physics_policy
    kernel = KernelTuningPolicy.from_env() if kernel_policy is None else kernel_policy
    parallel_stencil = physics.parallel_stencil
    map_backend = kernel.map_backend
    map_batch_rows = kernel.map_batch_rows
    fuse_y_maps = kernel.fuse_y_maps
    lax_map_axes = frozenset(kernel.static_lax_map_axes)
    cache_key = (
        parallel_stencil,
        map_backend,
        map_batch_rows,
        fuse_y_maps,
        tuple(sorted(lax_map_axes)),
    )
    all_caches = context.metadata.setdefault("_vlasov_static_operator_jax_cache", {})
    if cache_key in all_caches:
        return all_caches[cache_key]

    numpy_cache = _static_operator_cache(context, n_mesh, parallel_stencil=parallel_stencil)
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
        "maps": _jax_padded_maps(maps_np, n_mesh, jnp, map_backend=map_backend),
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
    psolvers = {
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
    use_lax_phi_map = "phi" in lax_map_axes
    use_lax_species_map = "species" in lax_map_axes
    use_lax_mu_map = "mu" in lax_map_axes
    stencil_kwargs = {
        "parallel_stencil": parallel_stencil,
        "map_backend": map_backend,
        "map_batch_rows": map_batch_rows,
        "fuse_y_maps": fuse_y_maps,
    }

    def stack_kernel(f_stack, phi, apar, bpar, species_params_stack, arrays, psolvers):
        return static_stack_kernel(
            f_stack,
            phi,
            apar,
            bpar,
            species_params_stack,
            arrays,
            psolvers,
            with_bpar=with_bpar,
            with_em_flutter=with_em_flutter,
            with_nlin_polarization=with_nlin_polarization,
            with_hyp_y=with_hyp_y,
            with_hyp_xz=with_hyp_xz,
            with_hyp_vp=with_hyp_vp,
            with_buffer_diffusion=with_buffer_diffusion,
            use_lax_species_map=use_lax_species_map,
            use_lax_mu_map=use_lax_mu_map,
            **stencil_kwargs,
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
        psolvers,
    ):
        return static_stack_kernel(
            f_stack,
            phi,
            apar,
            bpar,
            species_params_stack,
            arrays,
            psolvers,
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
            **stencil_kwargs,
        )

    def toroidal_kernel(f, phi, apar, bpar, species_params_stack, arrays, psolvers):
        return static_toroidal_kernel(
            f,
            phi,
            apar,
            bpar,
            species_params_stack,
            arrays,
            psolvers,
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
            **stencil_kwargs,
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
        psolvers,
    ):
        return static_toroidal_kernel(
            f,
            phi,
            apar,
            bpar,
            species_params_stack,
            arrays,
            psolvers,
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
            **stencil_kwargs,
        )

    def toroidal_center_kernel(
        f,
        phi,
        apar,
        bpar,
        species_params_stack,
        arrays,
        psolvers,
        *,
        local_start,
        local_size,
        sequential_species=False,
        rhs_part="full",
        dfdvp_stack=None,
        hyp_vp_stack=None,
    ):
        return static_toroidal_center_kernel(
            f,
            phi,
            apar,
            bpar,
            species_params_stack,
            arrays,
            psolvers,
            local_start=local_start,
            local_size=local_size,
            rhs_part=rhs_part,
            dfdvp_stack=dfdvp_stack,
            hyp_vp_stack=hyp_vp_stack,
            with_bpar=with_bpar,
            with_em_flutter=with_em_flutter,
            with_nlin_polarization=with_nlin_polarization,
            with_hyp_y=with_hyp_y,
            with_hyp_xz=with_hyp_xz,
            with_hyp_vp=with_hyp_vp,
            with_buffer_diffusion=with_buffer_diffusion,
            use_lax_phi_map=use_lax_phi_map,
            use_lax_species_map=use_lax_species_map or sequential_species,
            use_lax_mu_map=use_lax_mu_map,
            **stencil_kwargs,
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
        psolvers,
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
            psolvers,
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
            **stencil_kwargs,
        )

    cache = {
        "arrays": arrays,
        "psolvers": psolvers,
        "species_params_by_name": species_params_by_name,
        "parallel_stencil": parallel_stencil,
        "stack_kernel": jax.jit(stack_kernel),
        "stack_kernel_with_vp_terms": jax.jit(stack_kernel_with_vp_terms),
        "toroidal_kernel": jax.jit(toroidal_kernel),
        "toroidal_kernel_with_vp_terms": jax.jit(toroidal_kernel_with_vp_terms),
        "toroidal_center_kernel": jax.jit(
            toroidal_center_kernel,
            static_argnames=("local_size", "sequential_species", "rhs_part"),
        ),
        "toroidal_center_kernel_with_vp_terms": jax.jit(
            toroidal_center_kernel_with_vp_terms,
            static_argnames=("local_size",),
        ),
    }
    all_caches[cache_key] = cache
    return cache




def _map_operators(
    context: Any,
    n_mesh: int,
    *,
    parallel_stencil: str | None = None,
) -> dict[str, sparse.csr_matrix]:
    maps = {
        "mm": _csr_matrix(context.equilibrium.map_matrices["map_negative2_plane001"], n_mesh),
        "m": _csr_matrix(context.equilibrium.map_matrices["map_negative1_plane001"], n_mesh),
        "p": _csr_matrix(context.equilibrium.map_matrices["map_positive1_plane001"], n_mesh),
        "pp": _csr_matrix(context.equilibrium.map_matrices["map_positive2_plane001"], n_mesh),
    }
    if _resolve_parallel_stencil(parallel_stencil) == "skew":
        # Transposed field-line maps for the skew-symmetrized parallel derivative.
        maps.update({name + "T": maps[name].T.tocsr() for name in ("mm", "m", "p", "pp")})
    return maps


def _csr_matrix(csr: dict[str, np.ndarray], n_mesh: int) -> sparse.csr_matrix:
    indptr = np.asarray(csr["i"], dtype=np.int64) - 1
    indices = np.asarray(csr["j"], dtype=np.int64) - 1
    data = np.asarray(csr["val"], dtype=np.float64)
    return sparse.csr_matrix((data, indices, indptr), shape=(n_mesh, n_mesh))


def _jax_padded_maps(
    maps: dict[str, sparse.csr_matrix],
    n_mesh: int,
    jnp: Any,
    *,
    map_backend: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Convert fixed PARALLAX map matrices to padded row gathers for JAX."""

    backend = KernelTuningPolicy.from_env().map_backend if map_backend is None else map_backend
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
        if backend == "csr":
            # Keep the original sparse row ordering and coefficients. Fields
            # retain their small padded gathers; distribution maps use SpMM.
            result[name].update(
                csr_data=jnp.asarray(csr.data, dtype=jnp.float64),
                csr_indices=jnp.asarray(csr.indices, dtype=jnp.int32),
                csr_indptr=jnp.asarray(csr.indptr, dtype=jnp.int32))
    return result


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
    if _resolve_parallel_stencil(parallel_stencil) == "skew":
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
    stencil = _resolve_parallel_stencil(parallel_stencil)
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
    phi_y = y_stencils_toroidal(phi_all, arrays["maps"], phi_index, map_backend=map_backend, map_batch_rows=map_batch_rows)
    apar_y = y_stencils_toroidal(apar_all, arrays["maps"], phi_index, map_backend=map_backend, map_batch_rows=map_batch_rows)
    if with_bpar:
        bpar_y = y_stencils_toroidal(bpar_all, arrays["maps"], phi_index, map_backend=map_backend, map_batch_rows=map_batch_rows)
    if with_nlin_polarization:
        h2_y = y_stencils_toroidal(h2_all, arrays["maps"], phi_index, map_backend=map_backend, map_batch_rows=map_batch_rows)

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


def static_stack_kernel(
    f_stack,
    phi,
    apar,
    bpar,
    species_params_stack,
    arrays,
    psolvers,
    *,
    dfdvp_stack=None,
    hyp_vp_stack=None,
    with_bpar: bool,
    with_em_flutter: bool,
    with_nlin_polarization: bool,
    with_hyp_y: bool,
    with_hyp_xz: bool,
    with_hyp_vp: bool,
    with_buffer_diffusion: bool,
    use_lax_species_map: bool = False,
    use_lax_mu_map: bool = False,
    parallel_stencil: str | None = None,
    map_backend: str | None = None,
    map_batch_rows: int | None = None,
    fuse_y_maps: bool | None = None,
):

    field_terms = prepare_field_terms(
        phi,
        apar,
        bpar,
        arrays,
        psolvers,
        with_bpar=with_bpar,
        with_nlin_polarization=with_nlin_polarization,
        parallel_stencil=parallel_stencil,
        map_backend=map_backend,
        map_batch_rows=map_batch_rows,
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
            psolvers,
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
            parallel_stencil=parallel_stencil,
            map_backend=map_backend,
            map_batch_rows=map_batch_rows,
            fuse_y_maps=fuse_y_maps,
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
    psolvers,
    *,
    dfdvp_stack=None,
    hyp_vp_stack=None,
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
    parallel_stencil: str | None = None,
    map_backend: str | None = None,
    map_batch_rows: int | None = None,
    fuse_y_maps: bool | None = None,
):

    use_external_vp_terms = dfdvp_stack is not None and hyp_vp_stack is not None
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
            psolvers,
            with_bpar=with_bpar,
            with_nlin_polarization=with_nlin_polarization,
            parallel_stencil=parallel_stencil,
            map_backend=map_backend,
            map_batch_rows=map_batch_rows,
        )

        def species_body(species_f, species_params, species_dfdvp, species_hyp_vp):
            return static_species_kernel(
                species_f[phi_index],
                phi[phi_index],
                apar[phi_index],
                bpar[phi_index],
                field_terms,
                species_params,
                arrays,
                psolvers,
                dfdvp_all=species_dfdvp[phi_index],
                hyp_vp_all=species_hyp_vp[phi_index],
                use_external_vp_terms=use_external_vp_terms,
                with_bpar=with_bpar,
                with_em_flutter=with_em_flutter,
                with_hyp_y=with_hyp_y,
                with_hyp_xz=with_hyp_xz,
                with_hyp_vp=with_hyp_vp,
                with_buffer_diffusion=with_buffer_diffusion,
                f_toroidal=species_f,
                phi_index=phi_index,
                use_lax_mu_map=use_lax_mu_map,
                parallel_stencil=parallel_stencil,
                map_backend=map_backend,
                map_batch_rows=map_batch_rows,
                fuse_y_maps=fuse_y_maps,
            )

        if use_lax_species_map:
            # Slice inside the loop rather than transpose full distributions.
            def indexed_species(index):
                return species_body(f[:, index], species_params_stack[index],
                                    dfdvp_stack[:, index], hyp_vp_stack[:, index])
            return jax.lax.map(indexed_species, jnp.arange(f.shape[1]))
        # Batch arrays directly: vmapping integer indices introduces gathers
        # that SPMD implements with distribution-sized species all-reduces.
        return jax.vmap(species_body, in_axes=(1, 0, 1, 1))(
            f, species_params_stack, dfdvp_stack, hyp_vp_stack,
        )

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
    psolvers,
    *,
    local_start: int,
    local_size: int,
    dfdvp_stack=None,
    hyp_vp_stack=None,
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
    rhs_part: str = "full",
    parallel_stencil: str | None = None,
    map_backend: str | None = None,
    map_batch_rows: int | None = None,
    fuse_y_maps: bool | None = None,
):

    start = jnp.asarray(local_start, dtype=jnp.int32)
    size = int(local_size)
    if rhs_part not in {"full", "local", "toroidal"}:
        raise ValueError("rhs_part must be full, local, or toroidal")
    if rhs_part != "full" and size != 1:
        raise ValueError("split RHS requires a single center plane")
    tuple_stencil = isinstance(f, tuple)
    if tuple_stencil and (size != 1 or len(f) != 5):
        raise ValueError("tuple stencil requires five neighbors and one center plane")
    use_external_vp_terms = dfdvp_stack is not None and hyp_vp_stack is not None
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
            psolvers,
            with_bpar=with_bpar,
            with_nlin_polarization=with_nlin_polarization,
            parallel_stencil=parallel_stencil,
            map_backend=map_backend,
            map_batch_rows=map_batch_rows,
        )

        def species_body(species_f, species_params, species_dfdvp, species_hyp_vp):
            f_index = 2 if tuple_stencil else (0 if rhs_part == "local" else phi_index)
            return static_species_kernel(
                species_f[f_index],
                phi[phi_index],
                apar[phi_index],
                bpar[phi_index],
                field_terms,
                species_params,
                arrays,
                psolvers,
                dfdvp_all=species_dfdvp[f_index],
                hyp_vp_all=species_hyp_vp[f_index],
                use_external_vp_terms=use_external_vp_terms,
                with_bpar=with_bpar,
                with_em_flutter=with_em_flutter,
                with_hyp_y=with_hyp_y,
                with_hyp_xz=with_hyp_xz,
                with_hyp_vp=with_hyp_vp,
                with_buffer_diffusion=with_buffer_diffusion,
                f_toroidal=species_f,
                phi_index=phi_index,
                use_lax_mu_map=use_lax_mu_map,
                rhs_part=rhs_part,
                parallel_stencil=parallel_stencil,
                map_backend=map_backend,
                map_batch_rows=map_batch_rows,
                fuse_y_maps=fuse_y_maps,
            )

        if use_lax_species_map:
            # Slice inside the loop rather than transpose full distributions.
            def indexed_species(index):
                if tuple_stencil:
                    return species_body(tuple(plane[index] for plane in f), species_params_stack[index],
                                        tuple(plane[index] for plane in dfdvp_stack),
                                        tuple(plane[index] for plane in hyp_vp_stack))
                return species_body(f[:, index], species_params_stack[index],
                                    dfdvp_stack[:, index], hyp_vp_stack[:, index])
            species_count = f[2].shape[0] if tuple_stencil else f.shape[1]
            return jax.lax.map(indexed_species, jnp.arange(species_count))
        species_axis = 0 if tuple_stencil else 1
        return jax.vmap(species_body, in_axes=(species_axis, 0, species_axis, species_axis))(
            f, species_params_stack, dfdvp_stack, hyp_vp_stack,
        )

    phi_indices = start + jnp.arange(size)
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
    psolvers,
    *,
    dfdvp_all,
    hyp_vp_all,
    use_external_vp_terms: bool,
    with_bpar: bool,
    with_em_flutter: bool,
    with_hyp_y: bool,
    with_hyp_xz: bool,
    with_hyp_vp: bool,
    with_buffer_diffusion: bool,
    f_toroidal=None,
    phi_index=None,
    use_lax_mu_map: bool = False,
    rhs_part: str = "full",
    parallel_stencil: str | None = None,
    map_backend: str | None = None,
    map_batch_rows: int | None = None,
    fuse_y_maps: bool | None = None,
):

    mass, charge, temp_scaling, prefac_bpar, with_em_flutter_param = species_params
    prefac_bps = jnp.sqrt(2.0 * mass * temp_scaling) * psolvers["rho_over_l"] / charge
    prefac_orth = psolvers["rho_over_l"] / charge
    prefac_par = 1.0 / jnp.sqrt(2.0 * mass * temp_scaling)
    if with_em_flutter:
        prefac_flutter_xyz = with_em_flutter_param * jnp.sqrt(2.0 * temp_scaling / mass) * charge
        prefac_flutter_vp = with_em_flutter_param * psolvers["rho_over_l"] / jnp.sqrt(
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
    if rhs_part == "local":
        dfdy_all, hyp_y_all = jnp.zeros_like(f), jnp.zeros_like(f)
    elif f_toroidal is None:
        dfdy_all, hyp_y_all = y_first_hyper(
            f,
            arrays["maps"],
            arrays["y_prefac"],
            with_hyp_y=with_hyp_y,
            parallel_stencil=parallel_stencil,
            map_backend=map_backend,
            map_batch_rows=map_batch_rows,
        )
    else:
        dfdy_all, hyp_y_all = y_first_hyper_toroidal(
            f,
            f_toroidal,
            arrays["maps"],
            arrays["y_prefac"],
            phi_index,
            with_hyp_y=with_hyp_y,
            parallel_stencil=parallel_stencil,
            map_backend=map_backend,
            map_batch_rows=map_batch_rows,
            fuse_y_maps=fuse_y_maps,
        )
    if rhs_part == "toroidal":
        dfdvp_stage_all, hyp_vp_stage_all = jnp.zeros_like(f), jnp.zeros_like(f)
    elif use_external_vp_terms:
        dfdvp_stage_all = dfdvp_all
        hyp_vp_stage_all = hyp_vp_all
    else:
        dfdvp_stage_all, hyp_vp_stage_all = vp_terms_all(
            f,
            psolvers["prefac_cd_vp"],
            psolvers["prefac_hyp_vp"],
            with_hyp_vp=with_hyp_vp,
        )

    # Keep mapped toroidal reductions separate from velocity-stencil consumers.
    # Fusing these paths for vp=20, mu=16 produces a spilling GPU kernel (see
    # docs/parallelism/phi_species_slowdown_20260910.md). The barrier is an
    # identity and leaves the stencil formulas unchanged.
    dfdy_all, hyp_y_all, dfdvp_stage_all, hyp_vp_stage_all = _batchable_barrier(
        (dfdy_all, hyp_y_all, dfdvp_stage_all, hyp_vp_stage_all)
    )

    def mu_body(m_index):
        mu_value = arrays["mu"][m_index]
        grad_h_x = grad_h_x_base + mu_value * grad_h_x_mu
        grad_h_y = grad_h_y_base + mu_value * grad_h_y_mu
        grad_h_z = grad_h_z_base + mu_value * grad_h_z_mu
        f_mu = f[:, :, m_index]
        dfdy = dfdy_all[:, :, m_index]
        hyp_y = hyp_y_all[:, :, m_index]
        if rhs_part == "toroidal":
            # Exactly the distribution-y terms of the full operator. Field
            # derivatives remain complete, including nonlinear polarization.
            pb_y = -dfdy * (
                -arrays["gyx"][:, None]
                * (grad_h_z[..., None] - prefac_flutter_xyz * field_terms["dadz"][..., None] * vp_row)
                + arrays["gyz"][:, None]
                * (grad_h_x[..., None] - prefac_flutter_xyz * field_terms["dadx"][..., None] * vp_row))
            bx_y = pb_y * arrays["inv_g"][:, None] * prefac_orth
            bs_y = -2.0 * prefac_par * arrays["abs_b"][:, None] * dfdy * vp_row
            bs_y = bs_y + 2.0 * prefac_orth * vp_row * vp_row * (
                (arrays["dgyzdx_over_g"] - arrays["dgyxdz_over_g"])[:, None] * dfdy)
            bs_y = bs_y * temp_scaling
            return ((bs_y + bx_y) / bps + hyp_y) * arrays["is_compute"][:, None]
        zeta_base = zeta_base_no_mu
        if with_bpar:
            zeta_base = zeta_base + prefac_bpar * mu_value * bpar[..., None]
        arakawa_bracket, dfdx, dfdz, hyp_xz, dif_xz = xz_distribution_stencils_and_arakawa(
            zeta_base,
            f_mu,
            arrays["neighbor"],
            psolvers["prefac_cd_xz"],
            psolvers["prefac_hyp_xz"],
            arrays["prefac_buffer"][:, None],
            with_hyp_xz=with_hyp_xz,
            with_buffer_diffusion=with_buffer_diffusion,
        )
        dfdvp = dfdvp_stage_all[:, :, m_index]
        hyp_vp = hyp_vp_stage_all[:, :, m_index]

        grad_h_y_flutter = grad_h_y[..., None] - prefac_flutter_xyz * field_terms["dady"][..., None] * vp_row
        pb = psolvers["prefac_arakawa"] * arakawa_bracket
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


def _static_lax_map_axes() -> frozenset[str]:
    return frozenset(KernelTuningPolicy.from_env().static_lax_map_axes)


def _parallel_psolvers(
    context: Any,
    *,
    parallel_stencil: str | None = None,
) -> dict[str, np.ndarray]:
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
    prefac = {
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
    if _resolve_parallel_stencil(parallel_stencil) == "skew":
        # D_s = (D - W^{-1} D^T W)/2 with the phase-space weight W = J |B|, for which the
        # continuous b.grad is skew-adjoint (div B = 0). D^T W f is applied as transposed
        # maps acting on c_k W f; rows outside the computational domain stay zero.
        weight = np.asarray(context.equilibrium.fields["jacobian"], dtype=np.float64) * np.asarray(
            context.equilibrium.fields["absB"], dtype=np.float64)
        weight = np.where(is_compute == 1.0, weight, 1.0)
        for k, name in ((0, "mm"), (1, "m"), (3, "p"), (4, "pp")):
            prefac["skw_pre_" + name] = coeffs_first[:, k] * weight
        prefac["skw_post"] = is_compute / weight
    return prefac


@lru_cache(maxsize=4096)
def _finite_difference_weights(nodes: tuple[float, ...], derivative_order: int) -> np.ndarray:
    x = np.asarray(nodes, dtype=np.float64)
    a = np.vstack([x**power for power in range(x.size)])
    b = np.zeros(x.size, dtype=np.float64)
    b[derivative_order] = float(factorial(derivative_order))
    return np.linalg.solve(a, b)
