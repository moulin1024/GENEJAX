"""Bounded owned-RZ kinetic tiles backed by native JAX Pallas-Triton GPU kernels."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from genejax.backend.jax.kinetic_pallas import (
    pack_rz_static_kinetic_arrays,
    prepare_coll_params_2d,
    prepare_fields_packed_toroidal,
)
from genejax.backend.jax.owned_tiles import OwnedTileKernels
from genejax.backend.jax.phi_species import phi_halos, stencil_tile
from genejax.field_solver.ohm.builders import ohm_inputs_from_distribution_kernel


class RZTileKernels(OwnedTileKernels):
    """RZ-sharded kinetic tiles reading compact 1-ring remote ghost rows."""

    def __init__(
        self,
        model,
        *,
        layout,
        operator=None,
        cached_collog=None,
        minimum_memory=False,
        policies=None,
    ):
        self.rz = layout.rz_plan
        super().__init__(
            model,
            layout=layout,
            operator=operator,
            cached_collog=cached_collog,
            minimum_memory=minimum_memory,
            policies=policies,
        )
        d, f, u = layout.distribution_spec, layout.field_spec, layout.unique_field_spec
        # Unique field-plane source ownership, distinct from the replicated
        # fields consumed by kinetic updates and collision moments.
        self.maxwell = self._lift(self._maxwell, (d,), (u,) * 4)
        self.ohm = self._lift(self._ohm, (d, f, f, f, f), (u, u))
        self.ohm_cached = self._lift(self._ohm_cached, (d, f, f, f, f), (u, u, d))

    def _init_pallas_static(self) -> None:
        self._rz_pallas_static = pack_rz_static_kinetic_arrays(
            self.static["static_arrays"],
            self.rz,
            parallel_stencil=self.operator.static_vlasov.parallel_stencil,
        )

    def _mu_arrays(self, arrays, f):
        return self.rz.spatial_arrays(super()._mu_arrays(arrays, f))

    def _is_compute_array(self):
        return self.rz.distribution.mask(
            self.rz.distribution.take(self.static["static_arrays"]["is_compute"])
        )

    def _reduce_ohm_moments(self, lam_sp, b_sp):
        lam, source = self._scatter_sources((jnp.sum(lam_sp, axis=1), jnp.sum(b_sp, axis=1)))
        arrays = self.rz.spatial_arrays(self.model.ohm_arrays)
        boundary = (arrays["is_compute"] != 1) & (arrays["not_in_target"] == 0)
        return (
            self.rz.distribution.mask(jnp.where(boundary[None], 1.0, lam), axis=1),
            self.rz.distribution.mask(source, axis=1),
        )

    def _pallas_prep(self, f, phi, apar, bpar, epar, collog):
        coeff = self._coefficients(f)
        ghosts = self.rz.distribution.exchange(f, axis=2, include_owned=False)
        ghost_halos = phi_halos(ghosts, self.block.phi_parts)
        fh = phi_halos(f, self.block.phi_parts)

        field = jnp.stack((phi, apar, bpar), axis=-1)
        field_ext = self.rz.fields.exchange(field, axis=1)
        eh_ext = phi_halos(field_ext, self.block.phi_parts)
        epar_pad = (
            None
            if epar is None
            else jnp.pad(epar, ((0, 0), (0, self.rz.fields.extended_width - epar.shape[1])))
        )
        ext_static = self.rz.spatial_arrays(self.static["static_arrays"], extended=True)
        fields_packed_ext = prepare_fields_packed_toroidal(
            field_ext,
            eh_ext,
            epar_pad,
            ext_static,
            self.static["static_psolvers"],
            with_bpar=self._pallas_flags["with_bpar"],
            with_nlin_polarization=self._with_nlin_polarization,
            parallel_stencil=self.operator.static_vlasov.parallel_stencil,
        )
        slots = self.rz.fields.rank_array(self.rz.f_to_field)
        fields_packed = fields_packed_ext[:, :, slots]

        if self.has_collision:
            moments = self._collision_moment_stack(f, coeff[2])
            coll_params = prepare_coll_params_2d(
                moments,
                collog if self.cached else None,
                self.collision["collision_arrays"],
                self.collision["collision_params"],
                species_offset=coeff[0],
                n_sp_local=f.shape[1],
            )
        else:
            coll_params = jnp.zeros((f.shape[0], f.shape[1], f.shape[2], 1, 4), dtype=f.dtype)
        rz_rank = jax.lax.axis_index("rz")
        packed_static = jax.tree_util.tree_map(lambda a: a[rz_rank], self._rz_pallas_static)
        local_static = OwnedTileKernels._mu_arrays(self, self.static["static_arrays"], f)
        return (
            fh,
            None,
            (ghosts, ghost_halos[0], ghost_halos[1]),
            packed_static,
            fields_packed,
            coll_params,
            coeff,
            local_static["vp"],
            local_static["mu"],
        )

    # Pure-JAX fallback helpers (used on CPU or when Pallas is disabled)
    def _setup(self, f, phi, apar, bpar, collog):
        coeff = self._coefficients(f)
        moments = self._collision_moment_stack(f, coeff[2]) if self.has_collision else None
        ghosts = self.rz.distribution.exchange(f, axis=2, include_owned=False)
        ghost_phi = phi_halos(ghosts, self.block.phi_parts)
        field = jnp.stack((phi, apar, bpar), axis=-1)
        field = self.rz.fields.exchange(field, axis=1)
        return (
            field,
            phi_halos(f, self.block.phi_parts),
            phi_halos(field, self.block.phi_parts),
            (*coeff, moments, None, ghosts, ghost_phi),
        )

    def _extended_plane(self, owned, ghost):
        small = jnp.concatenate((owned, ghost), axis=1)
        small = self.rz.distribution.mask(small, axis=1, extended=True)
        slots = self.rz.fields.rank_array(self.rz.f_to_field)
        shape = (small.shape[0], self.rz.fields.extended_width, *small.shape[2:])
        return jnp.zeros(shape, small.dtype).at[:, slots].add(small)

    def _pre(self, f, field, f_halos, field_halos, index, coeff, collog, previous=None):
        owned = stencil_tile(f, f_halos, index, previous, stack=False)
        ghosts = stencil_tile(coeff[8], coeff[9], index, stack=False)
        tile = tuple(self._extended_plane(a, b) for a, b in zip(owned, ghosts, strict=True))
        fields = stencil_tile(field, field_halos, index)
        arrays = OwnedTileKernels._mu_arrays(self, self.static["static_arrays"], f)
        arrays = self.rz.spatial_arrays(arrays, extended=True)
        psolvers = self.rz.spatial_arrays(self.static["static_psolvers"], extended=True)
        rhs = self._static_center(tile, fields, coeff, arrays, psolvers)
        rhs = rhs[:, : self.rz.distribution.width]
        if self.has_collision:
            rhs = rhs + self._collision_part(f[index], index, coeff, collog)
        return self.rz.distribution.mask(rhs, axis=1)

    def _scatter_sources(self, values):
        return jax.tree_util.tree_map(
            lambda x: jax.lax.psum_scatter(x, ("mu", "species"), scatter_dimension=0, tiled=True),
            values,
        )

    def _maxwell(self, f):
        values = self._maxwell_local(f)
        values = jax.tree_util.tree_map(lambda x: self.rz.distribution.mask(x, axis=1), values)
        return self._scatter_sources(values)

    def _bpar(self, f):
        return self.rz.distribution.mask(super()._bpar(f), axis=1)

    def _ohm_impl(self, f, phi, apar, bpar, collog, *, retain: bool):
        if self.use_kinetic_pallas:
            return super()._ohm_impl(f, phi, apar, bpar, collog, retain=retain)
        field, fh, eh, coeff = self._setup(f, phi, apar, bpar, collog)

        def plane(i):
            pre = self._pre(f, field, fh, eh, i, coeff, collog)
            moments = tuple(
                x[0] for x in ohm_inputs_from_distribution_kernel(f[i][None], pre[None], coeff[5])
            )
            return (*moments, pre) if retain else moments

        values = jax.lax.map(plane, jnp.arange(f.shape[0]))
        lam, source = self._scatter_sources(values[:2])
        arrays = self.rz.spatial_arrays(self.model.ohm_arrays)
        boundary = (arrays["is_compute"] != 1) & (arrays["not_in_target"] == 0)
        lam = self.rz.distribution.mask(jnp.where(boundary[None], 1.0, lam), axis=1)
        source = self.rz.distribution.mask(source, axis=1)
        return (lam, source, values[2]) if retain else (lam, source)
