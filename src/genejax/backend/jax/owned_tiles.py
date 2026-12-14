"""Owned phi/vp/mu/species tiles with bounded kinetic and moment workspace.

Only two boundary planes cross phi ranks. Species communication contains
collision moments or field sources. Mu communicates only raw moments and
field sources. Vp exchanges two boundary cells for fourth-order stencils;
all interior distribution cells remain owned.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from genejax.backend.jax.compat import shard_map
from genejax.backend.jax.cuda_kinetic import (
    MODE_FERK4_ADVANCE,
    MODE_FERK4_FINAL,
    MODE_FERK4_FIRST,
    MODE_LSRK_FIRST,
    MODE_LSRK_FIRST_FUSED,
    MODE_LSRK_HOST_STAGE,
    MODE_LSRK_RESIDUAL,
    MODE_LSRK_STAGE_FUSED,
    MODE_OHM,
    MODE_OHM_CACHED,
    MODE_RHS,
    allocate_host_residual_handle,
    build_scalars,
    call_finish_rhs_ffi,
    call_kinetic_stage_ffi,
    call_velocity_moments_ffi,
    cuda_kinetic_available,
    free_host_residual_handle,
    pack_static_cuda_arrays,
    prepare_coll_params_2d,
    prepare_fields_packed_toroidal,
)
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
        n_vp_local = int(self.static["static_arrays"]["vp"].shape[0]) // self.block.vp_parts
        n_mu_local = int(self.static["static_arrays"]["mu"].shape[0]) // self.block.mu_parts
        global_n_sp = int(self.collision["collision_arrays"]["mass"].shape[0])
        self.use_cuda_kinetic = (
            resolved.kernel.fused_cuda_kinetic
            and resolved.physics.parallel_stencil == "native"
            and (layout is None or "rz" not in layout.mesh.shape)
            and cuda_kinetic_available()
            and n_vp_local >= 2
            and ((n_vp_local + 4) * n_mu_local + 2 * n_vp_local * n_mu_local) <= 5600
            and global_n_sp <= 8
        )
        if self.use_cuda_kinetic:
            self._cuda_static = pack_static_cuda_arrays(self.static["static_arrays"])
            vp_host = np.asarray(self.static["static_arrays"]["vp"], dtype=np.float64)
            self._cuda_inv_dv = float(1.0 / (vp_host[1] - vp_host[0]))
            self._cuda_flags = {
                key: bool(self.static.get(key, False))
                for key in (
                    "with_bpar",
                    "with_em_flutter",
                    "with_hyp_y",
                    "with_hyp_xz",
                    "with_hyp_vp",
                    "with_buffer_diffusion",
                )
            }
            self._with_nlin_polarization = bool(self.static.get("with_nlin_polarization", True))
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
        if self.use_cuda_kinetic:
            self.lsrk_first_fused = self._lift(
                self._lsrk_first_fused, (d, f, f, f, f, f, P(), P()), (d, d), donate=(0,))
            self.lsrk_stage_fused = self._lift(
                self._lsrk_stage_fused, (d, d, f, f, f, f, f, P(), P(), P()), (d, d), donate=(0, 1))
            self.lsrk_stage_fused_last = self._lift(
                self._lsrk_stage_fused_last, (d, d, f, f, f, f, f, P(), P(), P()), (d, d), donate=(0, 1))
            self.lsrk_cached_first_fused = self._lift(
                self._lsrk_cached_first_fused, (d, d, P(), P()), (d, d), donate=(0, 1))

    def _lift(self, fn, inputs, outputs, donate=()):
        if self.layout is not None:
            fn = shard_map(fn, mesh=self.layout.mesh, in_specs=inputs,
                           out_specs=outputs, check_rep=False)
        return jax.jit(fn, donate_argnums=donate)

    def enable_lsrk_host_residual(self):
        """Explicit pinned-host tile transfers, without XLA host-offload passes."""
        if any(device.platform != "gpu" for device in jax.local_devices()):
            raise ValueError("pinned-host residual storage requires GPUs")
        if self.use_cuda_kinetic:
            self.host_residual = CudaHostResidualStage(self)
            return
        from genejax.backend.jax.host_residual import StreamedResidualKernels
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
        if self.use_cuda_kinetic:
            vp = arrays["vp"][:, None]
            mu = arrays["mu"][None, :]
            w = jnp.pi * arrays["vp_weights"][:, None] * arrays["mu_weights"][None, :]
            vp2 = vp * vp
            weights = jnp.stack((w, w * vp, w * vp2, w * vp2 * vp, w * mu, w * vp * mu), axis=0)
            m = call_velocity_moments_ffi(f, weights)  # (n_phi, n_sp, n_mesh, 6)
            prefac_bps = arrays.get(
                "prefac_bps",
                jnp.sqrt(2.0 * arrays["mass"] * arrays["temp_scaling"]) * params["rho_over_l"] / arrays["charge"],
            )
            abs_f = arrays["abs_b"][None, None, :]
            curl_f = prefac_bps[None, :, None] * arrays["curl_normb_y"][None, None, :]
            density = abs_f * m[..., 0] + curl_f * m[..., 1]
            flow = abs_f * m[..., 1] + curl_f * m[..., 2]
            energy = (
                abs_f * m[..., 2]
                + curl_f * m[..., 3]
                + abs_f * (abs_f * m[..., 4] + curl_f * m[..., 5])
            )
            # raw shape: (n_phi, n_mesh, 3, n_sp)
            raw = jnp.moveaxis(jnp.stack((density, flow, energy), axis=-1), 1, -1)
            if self.velocity_axes:
                raw = jax.lax.psum(raw, self.velocity_axes)
            moments = _jax_normalize_collision_moments(raw, params)
            if self.block.species_parts > 1:
                moments = jax.lax.all_gather(moments, "species", axis=moments.ndim - 1, tiled=True)
            return moments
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
        if self.use_cuda_kinetic:
            vp = coeff["vp"][:, None]
            mu = coeff["mu"][None, :]
            w = jnp.pi * coeff["vp_weights"][:, None] * coeff["mu_weights"][None, :]
            weights = (
                jnp.stack((w * mu, w * vp * mu), axis=0)
                if bpar_only
                else jnp.stack((w, w * vp, w * vp * vp, w * mu, w * vp * mu), axis=0)
            )
            m = call_velocity_moments_ffi(f, weights)  # (n_phi, n_sp, n_mesh, K)

            def project(idx, key, *, bps=False):
                weight = coeff[key] * (coeff["prefac_bps"] if bps else 1.0)
                return jnp.sum(weight[None, :, None] * m[..., idx], axis=1)

            b, curl = coeff["abs_b"][None, :], coeff["curl_normb_y"][None, :]
            magnetic = (
                b * project(-2, "prefac_b_bpar")
                + curl * project(-1, "prefac_b_bpar", bps=True)
            )
            if bpar_only:
                return magnetic
            co = (coeff["jacobian"] / (coeff["abs_b"] * coeff["abs_b"]))[None, :] * (
                b * project(0, "prefac_co_qn")
                + curl * project(1, "prefac_co_qn", bps=True)
            )
            qn = b * project(0, "charge") + curl * project(1, "charge", bps=True)
            amp = b * project(1, "prefac_b_amp") + curl * project(2, "prefac_b_amp", bps=True)
            mask = coeff["is_compute"][None, :] == 1
            return co, jnp.where(mask, qn, 0.0), jnp.where(mask, amp, 0.0), magnetic
        if self.minimum_memory:
            return jax.lax.map(lambda i: self._minimum_maxwell_plane(f[i], coeff, bpar_only=bpar_only),
                               jnp.arange(f.shape[0]))
        values = jax.lax.map(lambda plane: tuple(x[0] for x in
            maxwell_field_inputs_kernel(plane[None], coeff)), f)
        return values

    @staticmethod
    def _minimum_maxwell_plane(plane, arrays, *, bpar_only=False):
        """Linear velocity moments, without a BLAS-induced full-f transpose."""
        vp = arrays["vp"][:, None]
        mu = arrays["mu"][None, :]
        w = jnp.pi * arrays["vp_weights"][:, None] * arrays["mu_weights"][None, :]
        weights = (w * mu, w * vp * mu) if bpar_only else (
            w, w * vp, w * vp * vp, w * mu, w * vp * mu)
        moments = jnp.stack([jnp.sum(plane * weight[None, None], axis=(-2, -1))
                             for weight in weights])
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
        if self.use_cuda_kinetic or self.minimum_memory:
            return self._sum_species(self._maxwell_local(f, bpar_only=True))
        coeff = self._coefficients(f)[4]
        values = jax.lax.map(lambda plane: maxwell_b_bpar_kernel(plane[None], coeff)[0], f)
        return self._sum_species(values)

    def _ohm(self, f, phi, apar, bpar, collog):
        return self._ohm_impl(f, phi, apar, bpar, collog, retain=False)

    def _ohm_cached(self, f, phi, apar, bpar, collog):
        return self._ohm_impl(f, phi, apar, bpar, collog, retain=True)

    def _cuda_prep(self, f, phi, apar, bpar, epar, collog):
        field = jnp.stack((phi, apar, bpar), axis=-1)
        coeff = self._coefficients(f)
        moments = self._collision_moment_stack(f, coeff[2])
        fh = phi_halos(f, self.block.phi_parts)
        eh = phi_halos(field, self.block.phi_parts)
        vh = vp_halos(f, self.block.vp_parts) if self.block.vp_parts > 1 else None
        fields_packed = prepare_fields_packed_toroidal(
            field,
            eh,
            epar,
            self.static["static_arrays"],
            self.static["static_psolvers"],
            with_bpar=self._cuda_flags["with_bpar"],
            with_nlin_polarization=self._with_nlin_polarization,
        )
        coll_params = prepare_coll_params_2d(
            moments,
            collog if self.cached else None,
            self.collision["collision_arrays"],
            self.collision["collision_params"],
            species_offset=coeff[0],
            n_sp_local=f.shape[1],
        )
        local_static = self._mu_arrays(self.static["static_arrays"], f)
        return fh, vh, fields_packed, coll_params, coeff, local_static["vp"], local_static["mu"]

    def _ohm_impl(self, f, phi, apar, bpar, collog, *, retain, return_halos=False, return_dfdvp=False):
        if return_dfdvp and (not retain or self.block.vp_parts <= 1 or return_halos):
            raise ValueError("derivative retention requires cached VP-sharded Ohm without halo retention")
        if self.use_cuda_kinetic and not return_dfdvp:
            fh, vh, fields_packed, coll_params, coeff, vp_loc, mu_loc = self._cuda_prep(
                f, phi, apar, bpar, None, collog
            )
            ohm_c = coeff[5]
            ohm_vw = ohm_velocity_weights(ohm_c["vp"], ohm_c["vp_weights"], ohm_c["mu_weights"])
            ohm_sp = jnp.stack(
                (ohm_c["lambda_psolvers"], ohm_c["b_psolvers"], ohm_c["prefac_bps"]),
                axis=-1,
            )
            scalars = build_scalars(self.static["static_psolvers"])
            mom_t = jax.ShapeDtypeStruct((f.shape[0], f.shape[1], f.shape[2]), f.dtype)
            if retain:
                res_t = (mom_t, mom_t, jax.ShapeDtypeStruct(f.shape, f.dtype))
                lam_sp, b_sp, pre = call_kinetic_stage_ffi(
                    mode=MODE_OHM_CACHED,
                    f=f,
                    f_halos=fh,
                    vp_halos=vh,
                    packed_static=self._cuda_static,
                    fields_packed=fields_packed,
                    coll_params=coll_params,
                    species_params=coeff[1],
                    vp=vp_loc,
                    mu=mu_loc,
                    scalars=scalars,
                    flags=self._cuda_flags,
                    extra_args=(ohm_vw, ohm_sp),
                    result_types=res_t,
                    include_induction=False,
                )
            else:
                res_t = (mom_t, mom_t)
                lam_sp, b_sp = call_kinetic_stage_ffi(
                    mode=MODE_OHM,
                    f=f,
                    f_halos=fh,
                    vp_halos=vh,
                    packed_static=self._cuda_static,
                    fields_packed=fields_packed,
                    coll_params=coll_params,
                    species_params=coeff[1],
                    vp=vp_loc,
                    mu=mu_loc,
                    scalars=scalars,
                    flags=self._cuda_flags,
                    extra_args=(ohm_vw, ohm_sp),
                    result_types=res_t,
                    include_induction=False,
                )
            lam, rhs = self._sum_species((jnp.sum(lam_sp, axis=1), jnp.sum(b_sp, axis=1)))
            arrays = self.model.ohm_arrays
            boundary = (arrays["is_compute"] != 1) & (arrays["not_in_target"] == 0)
            moments = (jnp.where(boundary[None], 1.0, lam), rhs)
            if return_halos:
                return (*moments, pre, *vh)
            return (*moments, pre) if retain else moments
        field, fh, eh, coeff = self._setup(f, phi, apar, bpar, collog)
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
        coeff_all = self._coefficients(f)
        coeff = coeff_all[3]
        vh = boundary
        if vh is None and self.block.vp_parts > 1:
            vh = vp_halos(f, self.block.vp_parts)
        if self.use_cuda_kinetic:
            return call_finish_rhs_ffi(
                pre,
                f,
                epar,
                vh,
                self.static["static_arrays"]["is_compute"],
                coeff_all[1],
                self._cuda_inv_dv,
            )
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
        if self.use_cuda_kinetic:
            fh, vh, fields_packed, coll_params, coeff, vp_loc, mu_loc = self._cuda_prep(
                f, phi, apar, bpar, epar, collog
            )
            scalars = build_scalars(self.static["static_psolvers"])
            return call_kinetic_stage_ffi(
                mode=MODE_RHS,
                f=f,
                f_halos=fh,
                vp_halos=vh,
                packed_static=self._cuda_static,
                fields_packed=fields_packed,
                coll_params=coll_params,
                species_params=coeff[1],
                vp=vp_loc,
                mu=mu_loc,
                scalars=scalars,
                flags=self._cuda_flags,
                result_types=jax.ShapeDtypeStruct(f.shape, f.dtype),
            )
        field, fh, eh, coeff = self._setup(f, phi, apar, bpar, collog)
        return jax.lax.map(lambda i: self._derivative(
            f, field, fh, eh, i, coeff, collog, epar), jnp.arange(f.shape[0]))

    def _first(self, original, phi, apar, bpar, epar, collog, weight, next_scale):
        """Produce both stage-1 outputs directly; original stays read-only."""
        if self.use_cuda_kinetic:
            fh, vh, fields_packed, coll_params, coeff, vp_loc, mu_loc = self._cuda_prep(
                original, phi, apar, bpar, epar, collog
            )
            scalars = build_scalars(self.static["static_psolvers"], a=weight, b=next_scale)
            out_t = jax.ShapeDtypeStruct(original.shape, original.dtype)
            return call_kinetic_stage_ffi(
                mode=MODE_FERK4_FIRST,
                f=original,
                f_halos=fh,
                vp_halos=vh,
                packed_static=self._cuda_static,
                fields_packed=fields_packed,
                coll_params=coll_params,
                species_params=coeff[1],
                vp=vp_loc,
                mu=mu_loc,
                scalars=scalars,
                flags=self._cuda_flags,
                result_types=(out_t, out_t),
            )
        field, fh, eh, coeff = self._setup(original, phi, apar, bpar, collog)
        def plane(i):
            rhs = self._derivative(original, field, fh, eh, i, coeff, collog, epar)
            return original[i] + weight * rhs, original[i] + next_scale * rhs
        return jax.lax.map(plane, jnp.arange(original.shape[0]))

    def _lsrk_first(self, f, phi, apar, bpar, epar, collog, dt):
        # a_1=0: construct the residual directly, with no zero register or full RHS.
        if self.use_cuda_kinetic:
            fh, vh, fields_packed, coll_params, coeff, vp_loc, mu_loc = self._cuda_prep(
                f, phi, apar, bpar, epar, collog
            )
            scalars = build_scalars(self.static["static_psolvers"], dt=dt)
            return call_kinetic_stage_ffi(
                mode=MODE_LSRK_FIRST,
                f=f,
                f_halos=fh,
                vp_halos=vh,
                packed_static=self._cuda_static,
                fields_packed=fields_packed,
                coll_params=coll_params,
                species_params=coeff[1],
                vp=vp_loc,
                mu=mu_loc,
                scalars=scalars,
                flags=self._cuda_flags,
                result_types=jax.ShapeDtypeStruct(f.shape, f.dtype),
            )
        field, fh, eh, coeff = self._setup(f, phi, apar, bpar, collog)
        return jax.lax.map(lambda i: dt * self._derivative(
            f, field, fh, eh, i, coeff, collog, epar), jnp.arange(f.shape[0]))

    def _lsrk_residual(self, f, residual, phi, apar, bpar, epar, collog, a, dt):
        # All stencil reads see the same immutable stage. Only r is overwritten.
        if self.use_cuda_kinetic:
            fh, vh, fields_packed, coll_params, coeff, vp_loc, mu_loc = self._cuda_prep(
                f, phi, apar, bpar, epar, collog
            )
            scalars = build_scalars(self.static["static_psolvers"], a=a, dt=dt)
            return call_kinetic_stage_ffi(
                mode=MODE_LSRK_RESIDUAL,
                f=f,
                f_halos=fh,
                vp_halos=vh,
                packed_static=self._cuda_static,
                fields_packed=fields_packed,
                coll_params=coll_params,
                species_params=coeff[1],
                vp=vp_loc,
                mu=mu_loc,
                scalars=scalars,
                flags=self._cuda_flags,
                extra_args=(residual,),
                result_types=jax.ShapeDtypeStruct(residual.shape, residual.dtype),
                input_output_aliases={16: 0},
            )
        field, fh, eh, coeff = self._setup(f, phi, apar, bpar, collog)
        def body(i, out):
            rhs = self._derivative(f, field, fh, eh, i, coeff, collog, epar)
            return jax.lax.dynamic_update_index_in_dim(out, a * out[i] + dt * rhs, i, axis=0)
        return jax.lax.fori_loop(0, f.shape[0], body, residual)

    @staticmethod
    def _lsrk_cached_first_fused(f, cached_rhs, b, dt):
        residual = dt * cached_rhs
        return f + b * residual, residual

    def _lsrk_first_fused(self, f, phi, apar, bpar, epar, collog, b, dt):
        fh, vh, fields_packed, coll_params, coeff, vp_loc, mu_loc = self._cuda_prep(
            f, phi, apar, bpar, epar, collog
        )
        scalars = build_scalars(self.static["static_psolvers"], b=b, dt=dt)
        f_t = jax.ShapeDtypeStruct(f.shape, f.dtype)
        ring_t = jax.ShapeDtypeStruct((3, *f.shape[1:]), f.dtype)
        f_out, res_out, _ = call_kinetic_stage_ffi(
            mode=MODE_LSRK_FIRST_FUSED,
            f=f,
            f_halos=fh,
            vp_halos=vh,
            packed_static=self._cuda_static,
            fields_packed=fields_packed,
            coll_params=coll_params,
            species_params=coeff[1],
            vp=vp_loc,
            mu=mu_loc,
            scalars=scalars,
            flags=self._cuda_flags,
            result_types=(f_t, f_t, ring_t),
            input_output_aliases={0: 0},
        )
        return f_out, res_out

    def _lsrk_stage_fused_impl(self, f, residual, phi, apar, bpar, epar, collog, a, b, dt, *, is_last):
        fh, vh, fields_packed, coll_params, coeff, vp_loc, mu_loc = self._cuda_prep(
            f, phi, apar, bpar, epar, collog
        )
        scalars = build_scalars(self.static["static_psolvers"], a=a, b=b, dt=dt)
        f_t = jax.ShapeDtypeStruct(f.shape, f.dtype)
        ring_t = jax.ShapeDtypeStruct((3, *f.shape[1:]), f.dtype)
        f_out, res_out, _ = call_kinetic_stage_ffi(
            mode=MODE_LSRK_STAGE_FUSED,
            f=f,
            f_halos=fh,
            vp_halos=vh,
            packed_static=self._cuda_static,
            fields_packed=fields_packed,
            coll_params=coll_params,
            species_params=coeff[1],
            vp=vp_loc,
            mu=mu_loc,
            scalars=scalars,
            flags=self._cuda_flags,
            extra_args=(residual,),
            result_types=(f_t, f_t, ring_t),
            input_output_aliases={0: 0, 16: 1},
            is_last=is_last,
        )
        return f_out, res_out

    def _lsrk_stage_fused(self, f, residual, phi, apar, bpar, epar, collog, a, b, dt):
        return self._lsrk_stage_fused_impl(f, residual, phi, apar, bpar, epar, collog, a, b, dt, is_last=False)

    def _lsrk_stage_fused_last(self, f, residual, phi, apar, bpar, epar, collog, a, b, dt):
        return self._lsrk_stage_fused_impl(f, residual, phi, apar, bpar, epar, collog, a, b, dt, is_last=True)

    def _advance(self, original, accumulated, stage,
                 phi, apar, bpar, epar, collog, weight, next_scale):
        # Donation matches inputs and outputs in order. Matching accumulator
        # then stage avoids two full-size copies around the loop on XLA GPU.
        if self.use_cuda_kinetic:
            fh, vh, fields_packed, coll_params, coeff, vp_loc, mu_loc = self._cuda_prep(
                stage, phi, apar, bpar, epar, collog
            )
            scalars = build_scalars(self.static["static_psolvers"], a=weight, b=next_scale)
            f_t = jax.ShapeDtypeStruct(stage.shape, stage.dtype)
            ring_t = jax.ShapeDtypeStruct((3, *stage.shape[1:]), stage.dtype)
            acc, nxt, _ = call_kinetic_stage_ffi(
                mode=MODE_FERK4_ADVANCE,
                f=stage,
                f_halos=fh,
                vp_halos=vh,
                packed_static=self._cuda_static,
                fields_packed=fields_packed,
                coll_params=coll_params,
                species_params=coeff[1],
                vp=vp_loc,
                mu=mu_loc,
                scalars=scalars,
                flags=self._cuda_flags,
                extra_args=(original, accumulated),
                result_types=(f_t, f_t, ring_t),
                input_output_aliases={17: 0, 0: 1},
            )
            return acc, nxt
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
        if self.use_cuda_kinetic:
            fh, vh, fields_packed, coll_params, coeff, vp_loc, mu_loc = self._cuda_prep(
                stage, phi, apar, bpar, epar, collog
            )
            scalars = build_scalars(self.static["static_psolvers"], a=weight)
            return call_kinetic_stage_ffi(
                mode=MODE_FERK4_FINAL,
                f=stage,
                f_halos=fh,
                vp_halos=vh,
                packed_static=self._cuda_static,
                fields_packed=fields_packed,
                coll_params=coll_params,
                species_params=coeff[1],
                vp=vp_loc,
                mu=mu_loc,
                scalars=scalars,
                flags=self._cuda_flags,
                extra_args=(accumulated,),
                result_types=jax.ShapeDtypeStruct(accumulated.shape, accumulated.dtype),
                input_output_aliases={16: 0},
            )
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


class CudaHostResidualStage:
    """Single-FFI-call 3-way overlapped H2D + compute + D2H host residual stage."""

    def __init__(self, tiles: OwnedTileKernels):
        self.tiles = tiles
        self.handle_id = allocate_host_residual_handle()
        self.last_stage_timing: dict[str, float] = {}
        d = P("phi", "species") if tiles.layout is None else tiles.layout.distribution_spec
        f = P("phi") if tiles.layout is None else tiles.layout.field_spec
        self._stage_first = tiles._lift(
            lambda cur, phi, apar, bpar, epar, log, a, b, dt: self._run(
                cur, phi, apar, bpar, epar, log, a, b, dt, is_first=True, is_last=False
            ),
            (d, f, f, f, f, f, P(), P(), P()),
            d,
            donate=(0,),
        )
        self._stage_mid = tiles._lift(
            lambda cur, phi, apar, bpar, epar, log, a, b, dt: self._run(
                cur, phi, apar, bpar, epar, log, a, b, dt, is_first=False, is_last=False
            ),
            (d, f, f, f, f, f, P(), P(), P()),
            d,
            donate=(0,),
        )
        self._stage_last = tiles._lift(
            lambda cur, phi, apar, bpar, epar, log, a, b, dt: self._run(
                cur, phi, apar, bpar, epar, log, a, b, dt, is_first=False, is_last=True
            ),
            (d, f, f, f, f, f, P(), P(), P()),
            d,
            donate=(0,),
        )

    def _run(self, cur, phi, apar, bpar, epar, log, a, b, dt, *, is_first: bool, is_last: bool):
        fh, vh, fields_packed, coll_params, coeff, vp_loc, mu_loc = self.tiles._cuda_prep(
            cur, phi, apar, bpar, epar, log
        )
        scalars = build_scalars(self.tiles.static["static_psolvers"], a=a, b=b, dt=dt)
        f_t = jax.ShapeDtypeStruct(cur.shape, cur.dtype)
        scratch_t = jax.ShapeDtypeStruct((6, *cur.shape[1:]), cur.dtype)
        f_out, _ = call_kinetic_stage_ffi(
            mode=MODE_LSRK_HOST_STAGE,
            f=cur,
            f_halos=fh,
            vp_halos=vh,
            packed_static=self.tiles._cuda_static,
            fields_packed=fields_packed,
            coll_params=coll_params,
            species_params=coeff[1],
            vp=vp_loc,
            mu=mu_loc,
            scalars=scalars,
            flags=self.tiles._cuda_flags,
            result_types=(f_t, scratch_t),
            input_output_aliases={0: 0},
            has_side_effect=True,
            host_handle=self.handle_id,
            is_first=is_first,
            is_last=is_last,
            include_induction=True,
        )
        return f_out

    def stage(self, current, residual, phi, apar, bpar, epar, log, a, b, dt, final=False):
        if final and residual is None:
            raise ValueError("final fused stage requires the previous residual")
        is_first = residual is None
        fn = self._stage_first if is_first else (self._stage_last if final else self._stage_mid)
        nxt = fn(current, phi, apar, bpar, epar, log, a, b, dt)
        return nxt, None if final else self.handle_id

    def close(self):
        if self.handle_id:
            free_host_residual_handle(self.handle_id)
            self.handle_id = 0

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
