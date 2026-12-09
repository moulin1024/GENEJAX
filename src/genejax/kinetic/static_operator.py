"""JAX static Vlasov operator cache and backward-compatible public surface."""

from __future__ import annotations

from typing import Any

import jax
import numpy as np

from genejax.kinetic.static_field_terms import (
    prepare_field_terms,
    prepare_field_terms_toroidal,
)
from genejax.kinetic.static_geometry import (
    _PACKED_STATIC_ARRAY_KEYS,
    _csr_matrix,
    _finite_difference_weights,
    _jax_padded_maps,
    _map_operators,
    _neighbor_accessor,
    _parallel_psolvers,
    _static_operator_cache,
    resolve_parallel_stencil,
    structured_packed_static_arrays,
)
from genejax.kinetic.static_plane_kernels import (
    static_stack_kernel,
    static_toroidal_center_kernel,
    static_toroidal_kernel,
)
from genejax.kinetic.static_species_kernel import (
    _batchable_barrier,
    _batchable_barrier_rule,
    static_species_kernel,
)
from genejax.model.policies import KernelTuningPolicy, PhysicsPolicy

_resolve_parallel_stencil = resolve_parallel_stencil


def _static_lax_map_axes() -> frozenset[str]:
    return frozenset(KernelTuningPolicy.from_env().static_lax_map_axes)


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
    common_flags = {
        "with_bpar": with_bpar,
        "with_em_flutter": with_em_flutter,
        "with_nlin_polarization": with_nlin_polarization,
        "with_hyp_y": with_hyp_y,
        "with_hyp_xz": with_hyp_xz,
        "with_hyp_vp": with_hyp_vp,
        "with_buffer_diffusion": with_buffer_diffusion,
        "use_lax_mu_map": use_lax_mu_map,
        "parallel_stencil": parallel_stencil,
        "map_backend": map_backend,
        "map_batch_rows": map_batch_rows,
        "fuse_y_maps": fuse_y_maps,
    }

    def stack_kernel(f_stack, phi, apar, bpar, species_params_stack, arrays, psolvers):
        return static_stack_kernel(
            f_stack, phi, apar, bpar, species_params_stack, arrays, psolvers,
            use_lax_species_map=use_lax_species_map, **common_flags,
        )

    def stack_kernel_with_vp_terms(
        f_stack, phi, apar, bpar, dfdvp_stack, hyp_vp_stack, species_params_stack, arrays, psolvers,
    ):
        return static_stack_kernel(
            f_stack, phi, apar, bpar, species_params_stack, arrays, psolvers,
            dfdvp_stack=dfdvp_stack, hyp_vp_stack=hyp_vp_stack,
            use_lax_species_map=use_lax_species_map, **common_flags,
        )

    def toroidal_kernel(f, phi, apar, bpar, species_params_stack, arrays, psolvers):
        return static_toroidal_kernel(
            f, phi, apar, bpar, species_params_stack, arrays, psolvers,
            use_lax_phi_map=use_lax_phi_map, use_lax_species_map=use_lax_species_map,
            **common_flags,
        )

    def toroidal_kernel_with_vp_terms(
        f, phi, apar, bpar, dfdvp, hyp_vp, species_params_stack, arrays, psolvers,
    ):
        return static_toroidal_kernel(
            f, phi, apar, bpar, species_params_stack, arrays, psolvers,
            dfdvp_stack=dfdvp, hyp_vp_stack=hyp_vp,
            use_lax_phi_map=use_lax_phi_map, use_lax_species_map=use_lax_species_map,
            **common_flags,
        )

    def toroidal_center_kernel(
        f, phi, apar, bpar, species_params_stack, arrays, psolvers,
        *, local_start, local_size, sequential_species=False, rhs_part="full",
        dfdvp_stack=None, hyp_vp_stack=None,
    ):
        return static_toroidal_center_kernel(
            f, phi, apar, bpar, species_params_stack, arrays, psolvers,
            local_start=local_start, local_size=local_size, rhs_part=rhs_part,
            dfdvp_stack=dfdvp_stack, hyp_vp_stack=hyp_vp_stack,
            use_lax_phi_map=use_lax_phi_map,
            use_lax_species_map=use_lax_species_map or sequential_species,
            **common_flags,
        )

    def toroidal_center_kernel_with_vp_terms(
        f, phi, apar, bpar, dfdvp, hyp_vp, species_params_stack, arrays, psolvers,
        *, local_start, local_size,
    ):
        return static_toroidal_center_kernel(
            f, phi, apar, bpar, species_params_stack, arrays, psolvers,
            local_start=local_start, local_size=local_size,
            dfdvp_stack=dfdvp, hyp_vp_stack=hyp_vp,
            use_lax_phi_map=use_lax_phi_map, use_lax_species_map=use_lax_species_map,
            **common_flags,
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


__all__ = [
    "_PACKED_STATIC_ARRAY_KEYS",
    "_batchable_barrier",
    "_batchable_barrier_rule",
    "_csr_matrix",
    "_finite_difference_weights",
    "_jax_padded_maps",
    "_map_operators",
    "_neighbor_accessor",
    "_parallel_psolvers",
    "_resolve_parallel_stencil",
    "_static_lax_map_axes",
    "_static_operator_cache",
    "prepare_field_terms",
    "prepare_field_terms_toroidal",
    "resolve_parallel_stencil",
    "static_operator_cache",
    "static_species_kernel",
    "static_stack_kernel",
    "static_toroidal_center_kernel",
    "static_toroidal_kernel",
    "structured_packed_static_arrays",
]
