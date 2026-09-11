"""Owned phi/species/mu tiles with bounded kinetic and moment workspace.

Only two boundary planes cross phi ranks. Species communication contains
collision moments or field sources. Mu communicates only raw moments and
field sources; velocity distributions remain owned.
"""

import os
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
try:
    from jax import shard_map
except ImportError:  # JAX 0.4.34
    from jax.experimental.shard_map import shard_map

from genejax.kinetic.collision_operator import (
    _jax_collision_moments, _jax_bgk_collision_kernel_from_moments,
    _jax_collision_raw_moments, _jax_normalize_collision_moments,
    _jax_coulomb_logarithm,
)
from genejax.kinetic.terms.induction.epar import accumulate_dynamic_induction
from genejax.field_solver.inputs.builders import maxwell_field_inputs_kernel
from genejax.field_solver.ohm.builders import ohm_inputs_from_distribution_kernel
from genejax.backend.phi_species import LocalBlock, phi_halos, stencil_tile


def _species_arrays(arrays, keys, start, count):
    return {key: (jax.lax.dynamic_slice_in_dim(value, start, count)
                  if key in keys else value) for key, value in arrays.items()}


class OwnedTileKernels:
    """Local kernels lifted over the phi × species mesh and optional mu axis."""

    def __init__(self, model, *, layout=None, cached_collog=None):
        self.layout = layout
        self.block = LocalBlock() if layout is None else LocalBlock(
            layout.mesh.shape["phi"], layout.mesh.shape["species"],
            mu_parts=layout.mesh.shape.get("mu", 1))
        overlap = int(os.environ.get("GENEJAX_OVERLAP_PLANES", "0"))
        if not 0 <= overlap <= 2:
            raise ValueError("GENEJAX_OVERLAP_PLANES must be between 0 and 2")
        self.overlap_planes = overlap if self.block.phi_parts > 1 else 0
        self.overlap_allow_partial = os.environ.get("GENEJAX_OVERLAP_ALLOW_PARTIAL", "0") == "1"
        self.unroll_local_prefix = os.environ.get("GENEJAX_LOCAL_PREFIX_UNROLL", "0") == "1"
        self.tuple_stencil = os.environ.get("GENEJAX_TUPLE_STENCIL", "0") == "1"
        self.model = model
        self.cached = cached_collog is not None
        self.collog = cached_collog
        self.static = model.kinetic_static_arrays["static"]
        self.collision = model.kinetic_static_arrays["collision"]
        self.induction = model.kinetic_static_arrays["induction"]["dynamic_arrays"]
        if model.prescribed_sources is not None or model.plans["collision"].include_relaxation:
            raise ValueError("bounded tiles currently require production BGK without prescribed sources or extra relaxation")
        d, f = (P("phi", "species") if layout is None else layout.distribution_spec), P("phi")
        self.coulomb_log = self._lift(self._coulomb_log, (d,), f)
        self.maxwell = self._lift(self._maxwell, (d,), (f, f, f, f))
        self.ohm = self._lift(self._ohm, (d, f, f, f, f), (f, f))
        self.ohm_cached = self._lift(self._ohm_cached, (d, f, f, f, f), (f, f, d))
        self.finish_rhs = self._lift(self._finish_rhs, (d, d, f), d, donate=(0,))
        self.rhs = self._lift(self._rhs, (d, f, f, f, f, f), d)
        self.first = self._lift(self._first,
            (d, f, f, f, f, f, P(), P()), (d, d))
        # The stage is overwritten only after saving the two backward planes.
        # Original f remains read-only; stage and accumulator transfer ownership.
        self.advance = self._lift(self._advance,
            (d, d, d, f, f, f, f, f, P(), P()), (d, d), donate=(1, 2))
        self.final = self._lift(self._final,
            (d, d, f, f, f, f, f, P()), d, donate=(1,))

    def _lift(self, fn, inputs, outputs, donate=()):
        if self.layout is not None:
            fn = shard_map(fn, mesh=self.layout.mesh, in_specs=inputs,
                           out_specs=outputs, check_rep=False)
        return jax.jit(fn, donate_argnums=donate)

    def _coefficients(self, f):
        count = f.shape[1]
        start = (jax.lax.axis_index("species") * count
                 if self.layout is not None else 0)
        local_collision = _species_arrays(self.collision["collision_arrays"],
            {"mass", "charge", "temp_scaling", "prefac_bps"}, start, count)
        local_induction = _species_arrays(self.induction,
            {"mass", "charge", "temp_scaling"}, start, count)
        local_maxwell = _species_arrays(self.model.field_inputs_static,
            {"charge", "prefac_co_qn", "prefac_b_amp", "prefac_b_bpar", "prefac_bps"}, start, count)
        local_ohm = _species_arrays(self.model.ohm_arrays,
            {"lambda_psolvers", "b_psolvers", "prefac_bps"}, start, count)
        species = jax.lax.dynamic_slice_in_dim(self.static["static_species_params"], start, count)
        return (start, species, self._mu_arrays(local_collision, f), local_induction,
                self._mu_arrays(local_maxwell, f), self._mu_arrays(local_ohm, f))

    def _mu_arrays(self, arrays, f):
        if self.block.mu_parts == 1:
            return arrays
        count = f.shape[-1]
        start = jax.lax.axis_index("mu") * count
        return _species_arrays(arrays, {"mu", "mu_weights"}, start, count)

    def _sum_species(self, values):
        axes = ("species", "mu") if self.block.mu_parts > 1 else "species"
        return jax.tree_util.tree_map(lambda x: jax.lax.psum(x, axes), values) if self.layout is not None else values

    def _collision_moment_stack(self, f, arrays):
        params = self.collision["collision_params"]
        if self.block.mu_parts > 1:
            raw = jax.lax.map(lambda plane: _jax_collision_raw_moments(plane, arrays, params), f)
            raw = jax.lax.psum(raw, "mu")
            moments = _jax_normalize_collision_moments(raw, params)
        else:
            moments = jax.lax.map(lambda plane: _jax_collision_moments(plane, arrays, params), f)
        if self.block.species_parts > 1:
            moments = jax.lax.all_gather(moments, "species", axis=moments.ndim - 1, tiled=True)
        return moments

    def _coulomb_log(self, f):
        moments = self._collision_moment_stack(f, self._coefficients(f)[2])
        return _jax_coulomb_logarithm(moments, self.collision["collision_params"])

    def _pre(self, f, field, f_halos, field_halos, index, coeff, collog, previous=None):
        ft = stencil_tile(field, field_halos, index)
        def static(part):
            return self._static_part(stencil_tile(f, f_halos, index, previous,
                                                  stack=not self.tuple_stencil), ft, coeff, part)
        def full():
            return static("full") + self._collision_part(f[index], index, coeff, collog)
        if self._overlap_count(f):
            def finish():
                return coeff[7][index] + static("toroidal")
            if coeff[7].shape[0] == f.shape[0]:
                return finish()
            return jax.lax.cond(index < coeff[7].shape[0], finish, full)
        return full()

    def _static_part(self, distribution, fields, coeff, part):
        shape_source = distribution[2] if isinstance(distribution, tuple) else distribution
        return self.static["static_toroidal_center_kernel"](
            distribution, fields[..., 0], fields[..., 1], fields[..., 2],
            coeff[1], self._mu_arrays(self.static["static_arrays"], shape_source), self.static["static_psolvers"],
            local_start=2, local_size=1, sequential_species=True, rhs_part=part)[0]

    def _collision_part(self, local, index, coeff, collog):
        start, _, ca, _, _, _ = coeff[:6]
        if self.block.species_parts > 1 or self.block.mu_parts > 1:
            moments = coeff[6][index]
        else:
            moments = _jax_collision_moments(local, ca, self.collision["collision_params"])
        return _jax_bgk_collision_kernel_from_moments(
            local, moments, collog[index] if self.cached else None,
            self._mu_arrays(self.collision["collision_arrays"], local), self.collision["collision_params"],
            species_offset=start)

    def _overlap_count(self, f):
        # A mixed split/unsplit loop inflated XLA workspace and regressed
        # larger owned blocks. Keep the normal fused path unless the whole
        # block fits the bounded prefix. Partial overlap remains an explicit
        # diagnostic option for numerical and compiler experiments.
        if self.overlap_allow_partial or f.shape[0] <= self.overlap_planes:
            return min(self.overlap_planes, f.shape[0])
        return 0

    def _setup(self, f, phi, apar, bpar, collog):
        field = jnp.stack((phi, apar, bpar), axis=-1)
        coeff = self._coefficients(f)
        if self.block.species_parts > 1 or self.block.mu_parts > 1:
            # Reduce one owned plane at a time, then exchange only the small
            # moment stack once per stage. No collective remains in the
            # kinetic plane loop. Snapshot before donated stage overwrites.
            moments = self._collision_moment_stack(f, coeff[2])
            coeff = (*coeff, moments)
        else:
            coeff = (*coeff, None)
        if self._overlap_count(f):
            # Small field halos must be ready for local field derivatives;
            # distribution halo transfer is independent of the local prefix.
            eh = phi_halos(field, self.block.phi_parts)
            fh = phi_halos(f, self.block.phi_parts)
            def local_plane(i):
                ft = stencil_tile(field, eh, i)
                return (self._static_part(f[i][None], ft, coeff, "local")
                        + self._collision_part(f[i], i, coeff, collog))
            # Preserve the measured unrolled mu=1 profile. For mu sharding,
            # prefer a one-plane workspace bound over exposing both planes
            # concurrently; this does not serialize work across devices.
            if self.block.mu_parts > 1 and not self.unroll_local_prefix:
                # Unrolling both local planes at local_mu=10 produced >9 GB
                # of simultaneous XLA temporaries on GH200. Keep local-term
                # workspace bounded to one plane while retaining the split.
                prefix = jax.lax.map(local_plane, jnp.arange(self._overlap_count(f)))
            else:
                # At most two owned planes. Optional for mu sharding to
                # expose local work to the latency-hiding scheduler; measure
                # workspace before adopting this on a new velocity layout.
                prefix = jnp.stack([local_plane(i)
                    for i in range(self._overlap_count(f))])
            return field, fh, eh, (*coeff, prefix)
        return (field, phi_halos(f, self.block.phi_parts),
                phi_halos(field, self.block.phi_parts), coeff)

    def _maxwell(self, f):
        coeff = self._coefficients(f)[4]
        values = jax.lax.map(lambda plane: tuple(x[0] for x in
            maxwell_field_inputs_kernel(plane[None], coeff)), f)
        return self._sum_species(values)

    def _ohm(self, f, phi, apar, bpar, collog):
        return self._ohm_impl(f, phi, apar, bpar, collog, retain=False)

    def _ohm_cached(self, f, phi, apar, bpar, collog):
        return self._ohm_impl(f, phi, apar, bpar, collog, retain=True)

    def _ohm_impl(self, f, phi, apar, bpar, collog, *, retain):
        field, fh, eh, coeff = self._setup(f, phi, apar, bpar, collog)
        def plane(index):
            pre = self._pre(f, field, fh, eh, index, coeff, collog)
            moments = tuple(x[0] for x in ohm_inputs_from_distribution_kernel(
                f[index][None], pre[None], coeff[5]))
            return (*moments, pre) if retain else moments
        values = jax.lax.map(plane, jnp.arange(f.shape[0]))
        lam, rhs = self._sum_species(values[:2])
        # Target boundary rows carry an affine identity contribution, once
        # per equation rather than once per contributing species rank.
        arrays = self.model.ohm_arrays
        boundary = (arrays["is_compute"] != 1) & (arrays["not_in_target"] == 0)
        moments = (jnp.where(boundary[None], 1.0, lam), rhs)
        return (*moments, values[2]) if retain else moments

    def _finish_rhs(self, pre, f, epar):
        """Donate the retained pre-dynamic RHS; induction scratch is one plane."""
        coeff = self._coefficients(f)[3]
        def body(i, out):
            rhs = accumulate_dynamic_induction(out[i][None], f[i][None],
                                                epar[i][None], coeff)[0]
            return jax.lax.dynamic_update_index_in_dim(out, rhs, i, axis=0)
        return jax.lax.fori_loop(0, f.shape[0], body, pre)

    def _derivative(self, f, field, fh, eh, index, coeff, collog, epar, previous=None):
        pre = self._pre(f, field, fh, eh, index, coeff, collog, previous)
        return accumulate_dynamic_induction(pre[None], f[index][None],
                                            epar[index][None], coeff[3])[0]

    def _rhs(self, f, phi, apar, bpar, epar, collog):
        field, fh, eh, coeff = self._setup(f, phi, apar, bpar, collog)
        return jax.lax.map(lambda i: self._derivative(
            f, field, fh, eh, i, coeff, collog, epar), jnp.arange(f.shape[0]))

    def _first(self, original, phi, apar, bpar, epar, collog, weight, next_scale):
        """Produce both stage-1 outputs directly; original stays read-only."""
        field, fh, eh, coeff = self._setup(original, phi, apar, bpar, collog)
        def plane(i):
            rhs = self._derivative(original, field, fh, eh, i, coeff, collog, epar)
            return original[i] + weight * rhs, original[i] + next_scale * rhs
        return jax.lax.map(plane, jnp.arange(original.shape[0]))

    def _advance(self, original, accumulated, stage,
                 phi, apar, bpar, epar, collog, weight, next_scale):
        # Donation matches inputs and outputs in order. Matching accumulator
        # then stage avoids two full-size copies around the loop on XLA GPU.
        field, fh, eh, coeff = self._setup(stage, phi, apar, bpar, collog)
        def body(i, buffers):
            acc, current, previous = buffers
            rhs = self._derivative(current, field, fh, eh, i, coeff, collog, epar, previous)
            previous = jnp.stack((previous[1], current[i]))
            acc = jax.lax.dynamic_update_index_in_dim(acc, acc[i] + weight * rhs, i, axis=0)
            current = jax.lax.dynamic_update_index_in_dim(current, original[i] + next_scale * rhs, i, axis=0)
            return acc, current, previous
        acc, nxt, _ = jax.lax.fori_loop(0, stage.shape[0], body, (accumulated, stage, fh[0]))
        return acc, nxt

    def _final(self, stage, accumulated, phi, apar, bpar, epar, collog, weight):
        field, fh, eh, coeff = self._setup(stage, phi, apar, bpar, collog)
        def body(i, acc):
            rhs = self._derivative(stage, field, fh, eh, i, coeff, collog, epar)
            return jax.lax.dynamic_update_index_in_dim(acc, acc[i] + weight * rhs, i, axis=0)
        return jax.lax.fori_loop(0, stage.shape[0], body, accumulated)

    def log_for(self, f):
        if self.collog is not None:
            return self.collog
        # Placeholder has field shape; it is never consumed without a cache.
        return jnp.zeros((f.shape[0], f.shape[2]), dtype=f.dtype)
