"""Plane-level and species-level static Vlasov kernel composition."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from genejax.kinetic.static_field_terms import (
    prepare_field_terms,
    prepare_field_terms_toroidal,
)
from genejax.kinetic.static_species_kernel import static_species_kernel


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
                return species_body(
                    f[:, index],
                    species_params_stack[index],
                    dfdvp_stack[:, index],
                    hyp_vp_stack[:, index],
                )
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
                    return species_body(
                        tuple(plane[index] for plane in f),
                        species_params_stack[index],
                        tuple(plane[index] for plane in dfdvp_stack),
                        tuple(plane[index] for plane in hyp_vp_stack),
                    )
                return species_body(
                    f[:, index],
                    species_params_stack[index],
                    dfdvp_stack[:, index],
                    hyp_vp_stack[:, index],
                )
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
