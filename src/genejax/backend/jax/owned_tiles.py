"""Owned phi/vp/mu/species tiles with bounded kinetic and moment workspace.

Only two boundary planes cross phi ranks. Species communication contains
collision moments or field sources. Mu communicates only raw moments and
field sources. Vp exchanges two boundary cells for fourth-order stencils;
all interior distribution cells remain owned.
"""

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

try:
    from jax import shard_map
except ImportError:  # JAX 0.4.34
    from jax.experimental.shard_map import shard_map

from genejax.backend.jax.phi_species import LocalBlock, phi_halos, stencil_tile, vp_halos
from genejax.field_solver.inputs.builders import maxwell_b_bpar_kernel, maxwell_field_inputs_kernel
from genejax.field_solver.ohm.builders import (
    adjoint_vp_weights,
    ohm_inputs_from_distribution_kernel,
    ohm_velocity_weights,
)
from genejax.kinetic._stencils import vp_terms_all
from genejax.kinetic.collision_operator import (
    _jax_bgk_collision_kernel_from_moments,
    _jax_collision_moments,
    _jax_collision_raw_moments,
    _jax_coulomb_logarithm,
    _jax_normalize_collision_moments,
)
from genejax.kinetic.terms.induction.epar import accumulate_dynamic_induction
from genejax.model.policies import ExecutionPolicies, resolve_execution_policies


def _species_arrays(arrays, keys, start, count):
    return {key: (jax.lax.dynamic_slice_in_dim(value, start, count)
                  if key in keys else value) for key, value in arrays.items()}


class OwnedTileKernels:
    """Local kernels lifted over the phi/species mesh and optional vp/mu axes."""

    def __init__(
        self,
        model,
        *,
        layout=None,
        cached_collog=None,
        minimum_memory=False,
        policies: ExecutionPolicies | None = None,
    ):
        resolved = resolve_execution_policies(policies, model=model)
        self.policies = resolved
        self.minimum_memory = minimum_memory
        self.minimum_rhs_mu_tile = resolved.memory.minimum_rhs_mu_tile
        self.layout = layout
        self.block = LocalBlock() if layout is None else LocalBlock(
            layout.mesh.shape["phi"], layout.mesh.shape["species"],
            mu_parts=layout.mesh.shape.get("mu", 1), vp_parts=layout.mesh.shape.get("vp", 1))
        overlap = resolved.kernel.overlap_planes
        self.overlap_planes = overlap if self.block.phi_parts > 1 else 0
        self.overlap_allow_partial = resolved.kernel.overlap_allow_partial
        self.unroll_local_prefix = resolved.kernel.local_prefix_unroll
        self.tuple_stencil = resolved.kernel.tuple_stencil or self.block.vp_parts > 1
        if minimum_memory:
            self.overlap_planes = 0
            self.overlap_allow_partial = False
            self.unroll_local_prefix = False
            self.tuple_stencil = True
        self.model = model
        self.cached = cached_collog is not None
        self.collog = cached_collog
        self.static = model.kinetic_static_arrays["static"]
        self.collision = model.kinetic_static_arrays["collision"]
        self.induction = model.kinetic_static_arrays["induction"]["dynamic_arrays"]
        self.velocity_axes = tuple(a for a in ("mu", "vp")
                                   if layout is not None and layout.mesh.shape.get(a, 1) > 1)
        self.ohm_arrays = model.ohm_arrays
        if self.block.vp_parts > 1:
            a = self.ohm_arrays
            weights = ohm_velocity_weights(a["vp"], a["vp_weights"], a["mu_weights"])
            self.ohm_arrays = {**a, "vp_lambda_weights": adjoint_vp_weights(weights, a["vp"]),
                               "vp2_lambda_weights": adjoint_vp_weights(weights * a["vp"][:, None], a["vp"])}
        if model.prescribed_sources is not None or model.plans["collision"].include_relaxation:
            raise ValueError("bounded tiles currently require production BGK without prescribed sources or extra relaxation")
        d = P("phi", "species") if layout is None else layout.distribution_spec
        f = P("phi") if layout is None else layout.field_spec
        self.coulomb_log = self._lift(self._coulomb_log, (d,), f)
        self.maxwell = self._lift(self._maxwell, (d,), (f, f, f, f))
        self.bpar = self._lift(self._bpar, (d,), f)
        self.ohm = self._lift(self._ohm, (d, f, f, f, f), (f, f))
        self.ohm_cached = self._lift(self._ohm_cached, (d, f, f, f, f), (f, f, d))
        self.reuse_endpoint_dfdvp = False  # Enabled explicitly by the LSRK runner.
        self.reuse_vp_halos = (not minimum_memory and self.block.vp_parts > 1
                               and resolved.memory.reuse_vp_halos)
        if self.block.vp_parts > 1:
            # Boundary outputs use the same ownership spec as f, with a
            # global vp extent of 2 * vp_parts (two cells per owner).
            self.ohm_cached_halos = self._lift(
                lambda *args: self._ohm_impl(*args, retain=True, return_halos=True),
                (d, f, f, f, f), (f, f, d, d, d))
            self.finish_rhs_halos = self._lift(
                lambda pre, original, epar, lower, upper:
                    self._finish_rhs(pre, original, epar, boundary=(lower, upper)),
                (d, d, f, d, d), d, donate=(0,))
        self.ohm_cached_dfdvp = self._lift(
            lambda *args: self._ohm_impl(*args, retain=True, return_dfdvp=True),
            (d, f, f, f, f), (f, f, d, d))
        self.finish_rhs_dfdvp = self._lift(self._finish_rhs_dfdvp,
            (d, d, f), d, donate=(0,))
        self.finish_rhs = self._lift(self._finish_rhs, (d, d, f), d, donate=(0,))
        self.rhs = self._lift(self._rhs, (d, f, f, f, f, f), d)
        self.lsrk_first = self._lift(self._lsrk_first, (d, f, f, f, f, f, P()), d)
        self.lsrk_residual = self._lift(self._lsrk_residual,
            (d, d, f, f, f, f, f, P(), P()), d, donate=(1,))
        self.lsrk_update = self._lift(lambda current, residual, b: current + b * residual,
                                      (d, d, P()), d, donate=(0,))
        self.lsrk_cached_first = self._lift(lambda rhs, dt: dt * rhs,
                                           (d, P()), d, donate=(0,))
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

    def enable_lsrk_host_residual(self):
        """Explicit pinned-host tile transfers, without XLA host-offload passes."""
        from genejax.backend.jax.host_residual import StreamedResidualKernels
        if any(device.platform != "gpu" for device in jax.local_devices()):
            raise ValueError("pinned-host residual storage requires GPUs")
        self.host_residual = StreamedResidualKernels(
            self,
            memory_policy=self.policies.memory,
            observability_policy=self.policies.observability,
        )
        self.lsrk_prepare = self.host_residual.prepare
        self.lsrk_first = self.host_residual.first
        self.lsrk_residual = self.host_residual.advance
        self.lsrk_update = self.host_residual.update
        self.lsrk_rolling_first = self.host_residual.rolling_first
        self.lsrk_rolling_advance = self.host_residual.rolling_advance
        self.lsrk_rolling_rotate = self.host_residual.rotate_previous
        self.lsrk_rolling_update = self.host_residual.update_tile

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
        local_ohm = _species_arrays(self.ohm_arrays,
            {"lambda_psolvers", "b_psolvers", "prefac_bps"}, start, count)
        species = jax.lax.dynamic_slice_in_dim(self.static["static_species_params"], start, count)
        return (start, species, self._mu_arrays(local_collision, f), self._mu_arrays(local_induction, f),
                self._mu_arrays(local_maxwell, f), self._mu_arrays(local_ohm, f))

    def _mu_arrays(self, arrays, f):
        # Slice original global quadrature, preserving Simpson endpoint weights
        # and the global dv even when a shard begins in the middle of vp.
        if self.block.vp_parts > 1:
            count = f.shape[-2]
            start = jax.lax.axis_index("vp") * count
            arrays = {**arrays, "inv_dv": 1.0 / (arrays["vp"][1] - arrays["vp"][0])}
            arrays = _species_arrays(arrays, {"vp", "vp_weights", "vp_lambda_weights", "vp2_lambda_weights"}, start, count)
        if self.block.mu_parts == 1:
            return arrays
        count = f.shape[-1]
        start = jax.lax.axis_index("mu") * count
        arrays = _species_arrays(arrays, {"mu", "mu_weights"}, start, count)
        return {k: (jax.lax.dynamic_slice_in_dim(v, start, count, axis=1)
                    if k in {"vp_lambda_weights", "vp2_lambda_weights"} else v) for k, v in arrays.items()}

    def _sum_species(self, values):
        axes = ("species", *self.velocity_axes)
        return jax.tree_util.tree_map(lambda x: jax.lax.psum(x, axes), values) if self.layout is not None else values

    def _collision_moment_stack(self, f, arrays):
        params = self.collision["collision_params"]
        if self.velocity_axes:
            raw = jax.lax.map(lambda plane: _jax_collision_raw_moments(plane, arrays, params), f)
            raw = jax.lax.psum(raw, self.velocity_axes)
            moments = _jax_normalize_collision_moments(raw, params)
        else:
            moments = jax.lax.map(lambda plane: _jax_collision_moments(plane, arrays, params), f)
        if self.block.species_parts > 1:
            moments = jax.lax.all_gather(moments, "species", axis=moments.ndim - 1, tiled=True)
        return moments

    def _coulomb_log(self, f):
        moments = self._collision_moment_stack(f, self._coefficients(f)[2])
        return _jax_coulomb_logarithm(moments, self.collision["collision_params"])

    def _pre(self, f, field, f_halos, field_halos, index, coeff, collog, previous=None, vp_terms=None):
        ft = stencil_tile(field, field_halos, index)
        def static(part):
            return self._static_part(stencil_tile(f, f_halos, index, previous,
                                                  stack=not self.tuple_stencil), ft, coeff, part,
                                     self._vp_boundary(coeff, index), vp_terms=vp_terms)
        def full():
            return static("full") + self._collision_part(f[index], index, coeff, collog)
        if self._overlap_count(f):
            def finish():
                return coeff[7][index] + static("toroidal")
            if coeff[7].shape[0] == f.shape[0]:
                return finish()
            return jax.lax.cond(index < coeff[7].shape[0], finish, full)
        return full()

    @staticmethod
    def _vp_boundary(coeff, index, *, with_phi=False):
        if coeff[8] is None:
            return None
        return tuple(v[index][None] if with_phi else v[index] for v in coeff[8])

    def _static_part(self, distribution, fields, coeff, part, boundary=None, vp_terms=None):
        shape_source = distribution[2] if isinstance(distribution, tuple) else distribution
        return self._static_center(distribution, fields, coeff,
            self._mu_arrays(self.static["static_arrays"], shape_source),
            self.static["static_psolvers"], part=part, boundary=boundary, vp_terms=vp_terms)

    def _static_center(self, distribution, fields, coeff, arrays, psolvers,
                       *, part="full", boundary=None, vp_terms=None):
        def evaluate(values, local_arrays, halos, retained_terms=None):
            extra = {}
            if self.block.vp_parts > 1 and part != "toroidal":
                center = values[2] if isinstance(values, tuple) else values[0]
                d, h = (retained_terms if retained_terms is not None else
                        vp_terms_all(center, psolvers["prefac_cd_vp"], psolvers["prefac_hyp_vp"],
                                     with_hyp_vp=self.static["with_hyp_vp"], halos=halos))
                extra = dict(dfdvp_stack=(d,) * 5 if isinstance(values, tuple) else d[None],
                             hyp_vp_stack=(h,) * 5 if isinstance(values, tuple) else h[None])
            return self.static["static_toroidal_center_kernel"](
                values, fields[..., 0], fields[..., 1], fields[..., 2],
                coeff[1], local_arrays, psolvers, local_start=2, local_size=1,
                sequential_species=True, rhs_part=part, **extra)[0]
        if not self.minimum_memory:
            return evaluate(distribution, arrays, boundary, vp_terms)
        # Slice BEFORE interpolation and VP derivatives: putting only the
        # final algebra in a mu loop would leave full-mu map temporaries live.
        # Mu has no derivative coupling in this production kinetic operator.
        # The existing stage-level moment/halo collectives stay outside this loop.
        center = distribution[2]
        def tile(start, count, out):
            def one(value):
                return jax.lax.dynamic_slice_in_dim(value, start, count, axis=value.ndim - 1)
            local_arrays = {**arrays, "mu": one(arrays["mu"])}
            values = tuple(one(value) for value in distribution)
            halos = None if boundary is None else tuple(one(value) for value in boundary)
            result = evaluate(values, local_arrays, halos,
                              None if vp_terms is None else tuple(one(v) for v in vp_terms))
            return jax.lax.dynamic_update_slice(out, result, (0,) * (out.ndim - 1) + (start,))
        # A two-point tile keeps CSR's dense columns contiguous in the native
        # layout. Single-mu tiles triggered whole-distribution layout changes
        # and transposes in GPU XLA. Handle odd tails without padding f.
        width = min(self.minimum_rhs_mu_tile, center.shape[-1])
        count, tail = divmod(center.shape[-1], width)
        out = jax.lax.fori_loop(0, count, lambda i, out: tile(i * width, width, out),
                                jnp.zeros_like(center))
        return tile(count * width, tail, out) if tail else out

    def _collision_part(self, local, index, coeff, collog):
        start, _, ca, _, _, _ = coeff[:6]
        if self.block.species_parts > 1 or self.velocity_axes:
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
        if self.block.species_parts > 1 or self.velocity_axes:
            # Reduce one owned plane at a time, then exchange only the small
            # moment stack once per stage. No collective remains in the
            # kinetic plane loop. Snapshot before donated stage overwrites.
            moments = self._collision_moment_stack(f, coeff[2])
            coeff = (*coeff, moments)
        else:
            coeff = (*coeff, None)
        vh = vp_halos(f, self.block.vp_parts) if self.block.vp_parts > 1 else None
        if self._overlap_count(f):
            # Small field halos must be ready for local field derivatives;
            # distribution halo transfer is independent of the local prefix.
            eh = phi_halos(field, self.block.phi_parts)
            fh = phi_halos(f, self.block.phi_parts)
            def local_plane(i):
                ft = stencil_tile(field, eh, i)
                return (self._static_part(f[i][None], ft, coeff, "local",
                                         None if vh is None else tuple(v[i] for v in vh))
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
                # At most four owned planes. Optional for mu sharding to
                # expose local work to the latency-hiding scheduler; measure
                # workspace before adopting this on a new velocity layout.
                prefix = jnp.stack([local_plane(i)
                    for i in range(self._overlap_count(f))])
            return field, fh, eh, (*coeff, prefix, vh)
        return (field, phi_halos(f, self.block.phi_parts),
                phi_halos(field, self.block.phi_parts), (*coeff, None, vh))

    def _maxwell(self, f):
        return self._sum_species(self._maxwell_local(f))

    def _maxwell_local(self, f, *, bpar_only=False):
        coeff = self._coefficients(f)[4]
        if self.minimum_memory:
            return jax.lax.map(lambda i: self._minimum_maxwell_plane(f[i], coeff, bpar_only=bpar_only),
                               jnp.arange(f.shape[0]))
        values = jax.lax.map(lambda plane: tuple(x[0] for x in
            maxwell_field_inputs_kernel(plane[None], coeff)), f)
        return values

    @staticmethod
    def _minimum_maxwell_plane(plane, arrays, *, bpar_only=False):
        """Linear velocity moments, without a BLAS-induced full-f transpose."""
        moment_count = 2 if bpar_only else 5
        def tile(start, count, moments):
            values = jax.lax.dynamic_slice_in_dim(plane, start, count, axis=3)
            mu = jax.lax.dynamic_slice_in_dim(arrays["mu"], start, count)
            muw = jax.lax.dynamic_slice_in_dim(arrays["mu_weights"], start, count)
            vp = arrays["vp"][:, None]
            w = jnp.pi * arrays["vp_weights"][:, None] * muw[None, :]
            weights = (w * mu[None, :], w * vp * mu[None, :]) if bpar_only else (
                w, w * vp, w * vp * vp, w * mu[None, :], w * vp * mu[None, :])
            return moments + jnp.stack([jnp.sum(values * weight[None, None], axis=(-2, -1))
                                        for weight in weights])
        width = min(2, plane.shape[-1])
        count, tail = divmod(plane.shape[-1], width)
        moments = jax.lax.fori_loop(0, count, lambda i, m: tile(i * width, width, m),
            jnp.zeros((moment_count, plane.shape[0], plane.shape[1]), plane.dtype))
        if tail:
            moments = tile(count * width, tail, moments)
        def project(moment, key, *, bps=False):
            weight = arrays[key] * (arrays["prefac_bps"] if bps else 1.)
            return jnp.sum(weight[:, None] * moment, axis=0)
        b, curl = arrays["abs_b"], arrays["curl_normb_y"]
        magnetic = (b * project(moments[-2], "prefac_b_bpar")
                    + curl * project(moments[-1], "prefac_b_bpar", bps=True))
        if bpar_only:
            return magnetic
        co = arrays["jacobian"] / (b * b) * (
            b * project(moments[0], "prefac_co_qn")
            + curl * project(moments[1], "prefac_co_qn", bps=True))
        qn = b * project(moments[0], "charge") + curl * project(moments[1], "charge", bps=True)
        amp = b * project(moments[1], "prefac_b_amp") + curl * project(moments[2], "prefac_b_amp", bps=True)
        mask = arrays["is_compute"] == 1
        return co, jnp.where(mask, qn, 0.), jnp.where(mask, amp, 0.), magnetic

    def _bpar(self, f):
        # FERK4's predicted stages need only B_parallel. Do not form and
        # reduce the three discarded quasineutrality/Ampere sources.
        if self.minimum_memory:
            return self._sum_species(self._maxwell_local(f, bpar_only=True))
        coeff = self._coefficients(f)[4]
        values = jax.lax.map(lambda plane: maxwell_b_bpar_kernel(plane[None], coeff)[0], f)
        return self._sum_species(values)

    def _ohm(self, f, phi, apar, bpar, collog):
        return self._ohm_impl(f, phi, apar, bpar, collog, retain=False)

    def _ohm_cached(self, f, phi, apar, bpar, collog):
        return self._ohm_impl(f, phi, apar, bpar, collog, retain=True)

    def _ohm_impl(self, f, phi, apar, bpar, collog, *, retain, return_halos=False, return_dfdvp=False):
        field, fh, eh, coeff = self._setup(f, phi, apar, bpar, collog)
        if return_dfdvp and (not retain or self.block.vp_parts <= 1 or return_halos):
            raise ValueError("derivative retention requires cached VP-sharded Ohm without halo retention")
        def plane(index):
            terms = None
            if return_dfdvp:
                p = self.static["static_psolvers"]
                terms = vp_terms_all(f[index], p["prefac_cd_vp"], p["prefac_hyp_vp"],
                                     with_hyp_vp=self.static["with_hyp_vp"],
                                     halos=self._vp_boundary(coeff, index))
            pre = self._pre(f, field, fh, eh, index, coeff, collog, vp_terms=terms)
            moments = tuple(x[0] for x in ohm_inputs_from_distribution_kernel(
                f[index][None], pre[None], coeff[5]))
            if return_dfdvp:
                return (*moments, pre, terms[0])
            return (*moments, pre) if retain else moments
        values = jax.lax.map(plane, jnp.arange(f.shape[0]))
        lam, rhs = self._sum_species(values[:2])
        # Target boundary rows carry an affine identity contribution, once
        # per equation rather than once per contributing species rank.
        arrays = self.model.ohm_arrays
        boundary = (arrays["is_compute"] != 1) & (arrays["not_in_target"] == 0)
        moments = (jnp.where(boundary[None], 1.0, lam), rhs)
        if return_dfdvp:
            return (*moments, values[2], values[3])
        if return_halos:
            return (*moments, values[2], *coeff[8])
        return (*moments, values[2]) if retain else moments

    def _finish_rhs_dfdvp(self, pre, dfdvp, epar):
        """Consume endpoint derivative without reading f or exchanging VP halos."""
        coeff = self._coefficients(dfdvp)[3]
        def body(i, out):
            derivative = dfdvp[i][None]
            rhs = accumulate_dynamic_induction(out[i][None], derivative, epar[i][None],
                                                coeff, dfdvp=derivative)[0]
            return jax.lax.dynamic_update_index_in_dim(out, rhs, i, axis=0)
        return jax.lax.fori_loop(0, pre.shape[0], body, pre)

    def _finish_rhs(self, pre, f, epar, *, boundary=None):
        """Donate the retained pre-dynamic RHS; induction scratch is one plane."""
        coeff = self._coefficients(f)[3]
        vh = boundary
        if vh is None and self.block.vp_parts > 1:
            vh = vp_halos(f, self.block.vp_parts)
        def body(i, out):
            rhs = accumulate_dynamic_induction(out[i][None], f[i][None],
                                                epar[i][None], coeff,
                                                vp_halos=None if vh is None else tuple(v[i][None] for v in vh))[0]
            return jax.lax.dynamic_update_index_in_dim(out, rhs, i, axis=0)
        return jax.lax.fori_loop(0, f.shape[0], body, pre)

    def _derivative(self, f, field, fh, eh, index, coeff, collog, epar, previous=None):
        pre = self._pre(f, field, fh, eh, index, coeff, collog, previous)
        return accumulate_dynamic_induction(pre[None], f[index][None],
                                            epar[index][None], coeff[3],
                                            vp_halos=self._vp_boundary(coeff, index, with_phi=True))[0]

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

    def _lsrk_first(self, f, phi, apar, bpar, epar, collog, dt):
        # a_1=0: construct the residual directly, with no zero register or full RHS.
        field, fh, eh, coeff = self._setup(f, phi, apar, bpar, collog)
        return jax.lax.map(lambda i: dt * self._derivative(
            f, field, fh, eh, i, coeff, collog, epar), jnp.arange(f.shape[0]))

    def _lsrk_residual(self, f, residual, phi, apar, bpar, epar, collog, a, dt):
        # All stencil reads see the same immutable stage. Only r is overwritten.
        field, fh, eh, coeff = self._setup(f, phi, apar, bpar, collog)
        def body(i, out):
            rhs = self._derivative(f, field, fh, eh, i, coeff, collog, epar)
            return jax.lax.dynamic_update_index_in_dim(out, a * out[i] + dt * rhs, i, axis=0)
        return jax.lax.fori_loop(0, f.shape[0], body, residual)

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
