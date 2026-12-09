"""Bounded owned-RZ kinetic tiles; distribution halos contain ghosts only."""
import jax
import jax.numpy as jnp

from genejax.backend.jax.owned_tiles import OwnedTileKernels
from genejax.backend.jax.phi_species import phi_halos, stencil_tile
from genejax.field_solver.ohm.builders import ohm_inputs_from_distribution_kernel


class RZTileKernels(OwnedTileKernels):
    def __init__(self, model, *, layout, cached_collog=None, minimum_memory=False, policies=None):
        self.rz = layout.rz_plan
        super().__init__(model, layout=layout, cached_collog=cached_collog,
                         minimum_memory=minimum_memory, policies=policies)
        self.tuple_stencil = True
        self.overlap_planes = 0
        d, f, u = layout.distribution_spec, layout.field_spec, layout.unique_field_spec
        # Unique field-plane source ownership, distinct from the replicated
        # fields consumed by kinetic updates and collision moments.
        self.maxwell = self._lift(self._maxwell, (d,), (u,) * 4)
        self.ohm = self._lift(self._ohm, (d, f, f, f, f), (u, u))
        self.ohm_cached = self._lift(self._ohm_cached, (d, f, f, f, f), (u, u, d))

    def _mu_arrays(self, arrays, f):
        return self.rz.spatial_arrays(super()._mu_arrays(arrays, f))

    def _overlap_count(self, f):
        return 0

    def _setup(self, f, phi, apar, bpar, collog):
        coeff = self._coefficients(f)
        moments = self._collision_moment_stack(f, coeff[2])
        # Snapshot only remote RZ rows, not another full owned distribution.
        ghosts = self.rz.distribution.exchange(f, axis=2, include_owned=False)
        ghost_phi = phi_halos(ghosts, self.block.phi_parts)
        field = jnp.stack((phi, apar, bpar), axis=-1)
        field = self.rz.fields.exchange(field, axis=1)
        return (field, phi_halos(f, self.block.phi_parts), phi_halos(field, self.block.phi_parts),
                (*coeff, moments, None, None, ghosts, ghost_phi))

    def _extended_plane(self, owned, ghost):
        small = jnp.concatenate((owned, ghost), axis=1)
        small = self.rz.distribution.mask(small, axis=1, extended=True)
        slots = self.rz.fields.rank_array(self.rz.f_to_field)
        shape = (small.shape[0], self.rz.fields.extended_width, *small.shape[2:])
        return jnp.zeros(shape, small.dtype).at[:, slots].add(small)

    def _pre(self, f, field, f_halos, field_halos, index, coeff, collog, previous=None):
        owned = stencil_tile(f, f_halos, index, previous, stack=False)
        ghosts = stencil_tile(coeff[9], coeff[10], index, stack=False)
        tile = tuple(self._extended_plane(a, b) for a, b in zip(owned, ghosts, strict=True))
        fields = stencil_tile(field, field_halos, index)
        arrays = OwnedTileKernels._mu_arrays(self, self.static["static_arrays"], f)
        arrays = self.rz.spatial_arrays(arrays, extended=True)
        psolvers = self.rz.spatial_arrays(self.static["static_psolvers"], extended=True)
        rhs = self._static_center(tile, fields, coeff, arrays, psolvers)
        rhs = rhs[:, :self.rz.distribution.width]
        rhs = rhs + self._collision_part(f[index], index, coeff, collog)
        return self.rz.distribution.mask(rhs, axis=1)

    def _scatter_sources(self, values):
        return jax.tree.map(lambda x: jax.lax.psum_scatter(x, ("mu", "species"),
            scatter_dimension=0, tiled=True), values)

    def _maxwell(self, f):
        values = self._maxwell_local(f)
        values = jax.tree.map(lambda x: self.rz.distribution.mask(x, axis=1), values)
        return self._scatter_sources(values)

    def _ohm_impl(self, f, phi, apar, bpar, collog, *, retain, return_halos=False):
        field, fh, eh, coeff = self._setup(f, phi, apar, bpar, collog)
        def plane(i):
            pre = self._pre(f, field, fh, eh, i, coeff, collog)
            moments = tuple(x[0] for x in ohm_inputs_from_distribution_kernel(f[i][None], pre[None], coeff[5]))
            return (*moments, pre) if retain else moments
        values = jax.lax.map(plane, jnp.arange(f.shape[0]))
        lam, source = self._scatter_sources(values[:2])
        arrays = self.rz.spatial_arrays(self.model.ohm_arrays)
        boundary = (arrays["is_compute"] != 1) & (arrays["not_in_target"] == 0)
        lam = self.rz.distribution.mask(jnp.where(boundary[None], 1., lam), axis=1)
        source = self.rz.distribution.mask(source, axis=1)
        return (lam, source, values[2]) if retain else (lam, source)
