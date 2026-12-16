"""Owned phi/vp/mu/species tiles backed by native JAX Pallas-Triton GPU kernels.

Only two boundary planes cross phi ranks. Species communication contains
collision moments or field sources. Mu communicates only raw moments and
field sources. Vp exchanges two boundary cells for fourth-order stencils;
all interior distribution cells remain owned.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from genejax.backend.jax.compat import shard_map
from genejax.backend.jax.kinetic_pallas import (
    MODE_FERK4_ADVANCE,
    MODE_FERK4_FINAL,
    MODE_FERK4_FIRST,
    MODE_LSRK_FIRST,
    MODE_LSRK_FIRST_FUSED,
    MODE_LSRK_RESIDUAL,
    MODE_LSRK_STAGE_FUSED,
    MODE_OHM,
    MODE_OHM_CACHED,
    MODE_RHS,
    PallasHostResidualStage,
    build_scalars,
    call_finish_rhs_pallas,
    call_kinetic_stage_pallas,
    pack_static_kinetic_arrays,
    pallas_kinetic_available,
    prepare_coll_params_2d,
    prepare_fields_packed_pallas,
    velocity_moments_cublas,
)
from genejax.backend.jax.phi_species import (
    PhiSpeciesSharding,
    phi_halos,
    stencil_tile,
    vp_halos,
)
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
from genejax.operators.gyrokinetic import GyrokineticRhsOperator, build_gyrokinetic_rhs_operator


def _species_arrays(arrays, keys, start, count):
    return {
        key: (jax.lax.dynamic_slice_in_dim(value, start, count) if key in keys else value)
        for key, value in arrays.items()
    }


class OwnedTileKernels:
    """Local kernels lifted over the phi/species mesh and optional vp/mu/rz axes."""

    def __init__(
        self,
        model,
        *,
        layout=None,
        operator: GyrokineticRhsOperator | None = None,
        cached_collog=None,
        minimum_memory: bool = False,
        policies: ExecutionPolicies | None = None,
    ):
        resolved = resolve_execution_policies(policies, model=model)
        self.policies = resolved
        self.minimum_memory = minimum_memory
        self.operator = (
            build_gyrokinetic_rhs_operator(model, parallel_stencil=resolved.physics.parallel_stencil)
            if operator is None
            else operator
        )
        if layout is None:
            layout = PhiSpeciesSharding.single_device(
                axis_sizes={
                    "phi": int(model.mesh["n_phi"]),
                    "species": len(model.species),
                    "mesh": int(model.mesh["n_mesh"]),
                    "v_parallel": int(model.velocity_grid.vp.size),
                    "mu": int(model.velocity_grid.mu.size),
                }
            )
        self.layout = layout
        self.block = layout.block
        self._use_shard_map = not layout.is_single_device
        self.model = model
        self.cached = cached_collog is not None
        self.collog = cached_collog
        self.static = model.kinetic_static_arrays["static"]
        self.collision = model.kinetic_static_arrays["collision"]
        self.induction = model.kinetic_static_arrays["induction"]["dynamic_arrays"]
        self.velocity_axes = tuple(
            a for a in ("mu", "vp") if layout.mesh.shape.get(a, 1) > 1
        )
        self.ohm_arrays = model.ohm_arrays
        if self.block.vp_parts > 1:
            a = self.ohm_arrays
            weights = ohm_velocity_weights(a["vp"], a["vp_weights"], a["mu_weights"])
            self.ohm_arrays = {
                **a,
                "vp_lambda_weights": adjoint_vp_weights(weights, a["vp"]),
                "vp2_lambda_weights": adjoint_vp_weights(weights * a["vp"][:, None], a["vp"]),
            }
        static_plan = self.operator.static_vlasov.plan
        coll_plan = self.operator.collision.plan
        ind_plan = self.operator.induction.plan
        if not ind_plan.include_epar:
            raise ValueError("owned tile lowering requires inductive E_parallel term")
        if coll_plan.include_relaxation and not np.all(
            np.asarray(self.collision.get("collision_frequency", 0.0)) == 0.0
        ):
            raise ValueError(
                "bounded tiles currently require production BGK without extra relaxation"
            )
        self.has_static = bool(static_plan.include_production_fci)
        if self.has_static and not self.static.get("production_static_rhs", False):
            raise ValueError("operator enables production_fci but static arrays lack FCI maps")
        self.has_collision = bool(coll_plan.include_bgk)
        if self.has_collision and not self.collision.get("production_collision_rhs", False):
            raise ValueError("operator enables BGK collision but collision arrays lack BGK kernel")

        self._use_skew = self.operator.static_vlasov.parallel_stencil == "skew"
        if (
            self._use_skew
            and self.has_static
            and "mmT" not in self.static["static_arrays"]["maps"]
        ):
            raise ValueError(
                "operator selects skew parallel_stencil but static arrays lack transpose maps"
            )
        self.use_kinetic_pallas = (
            self.has_static and resolved.kernel.fused_kinetic_pallas and pallas_kinetic_available()
        )
        if self.use_kinetic_pallas:
            self._init_pallas_static()
            vp_host = np.asarray(self.static["static_arrays"]["vp"], dtype=np.float64)
            self._pallas_inv_dv = float(1.0 / (vp_host[1] - vp_host[0]))
            self._pallas_flags = {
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

        d = self.layout.distribution_spec
        f = self.layout.field_spec
        self.coulomb_log = self._lift(self._coulomb_log, (d,), f)
        self.maxwell = self._lift(self._maxwell, (d,), (f, f, f, f))
        self.bpar = self._lift(self._bpar, (d,), f)
        self.ohm = self._lift(self._ohm, (d, f, f, f, f), (f, f))
        self.ohm_cached = self._lift(self._ohm_cached, (d, f, f, f, f), (f, f, d))
        self.finish_rhs = self._lift(self._finish_rhs, (d, d, f), d, donate=(0,))
        self.rhs = self._lift(self._rhs, (d, f, f, f, f, f), d)
        self.lsrk_first = self._lift(self._lsrk_first, (d, f, f, f, f, f, P()), d)
        self.lsrk_residual = self._lift(
            self._lsrk_residual, (d, d, f, f, f, f, f, P(), P()), d, donate=(1,)
        )
        self.lsrk_update = self._lift(
            lambda current, residual, b: current + b * residual, (d, d, P()), d, donate=(0,)
        )
        self.lsrk_cached_first = self._lift(lambda rhs, dt: dt * rhs, (d, P()), d, donate=(0,))
        self.first = self._lift(self._first, (d, f, f, f, f, f, P(), P()), (d, d))
        self.advance = self._lift(
            self._advance, (d, d, d, f, f, f, f, f, P(), P()), (d, d), donate=(1, 2)
        )
        self.final = self._lift(self._final, (d, d, f, f, f, f, f, P()), d, donate=(1,))
        if self.use_kinetic_pallas:
            self.lsrk_first_fused = self._lift(
                self._lsrk_first_fused, (d, f, f, f, f, f, P(), P()), (d, d), donate=(0,)
            )
            self.lsrk_stage_fused = self._lift(
                self._lsrk_stage_fused,
                (d, d, f, f, f, f, f, P(), P(), P()),
                (d, d),
                donate=(0, 1),
            )
            self.lsrk_stage_fused_last = self._lift(
                self._lsrk_stage_fused_last,
                (d, d, f, f, f, f, f, P(), P(), P()),
                (d, d),
                donate=(0, 1),
            )
            self.lsrk_cached_first_fused = self._lift(
                self._lsrk_cached_first_fused, (d, d, P(), P()), (d, d), donate=(0, 1)
            )

    def _init_pallas_static(self) -> None:
        self._pallas_static = pack_static_kinetic_arrays(
            self.static["static_arrays"],
            parallel_stencil=self.operator.static_vlasov.parallel_stencil,
        )

    def _lift(self, fn, inputs, outputs, donate=()):
        if self._use_shard_map:
            fn = shard_map(
                fn, mesh=self.layout.mesh, in_specs=inputs, out_specs=outputs, check_rep=False
            )
        return jax.jit(fn, donate_argnums=donate)

    def enable_lsrk_host_residual(self) -> None:
        """Enable pure-JAX pinned-host 2N LSRK residual staging."""
        self.host_residual = PallasHostResidualStage(self)

    def set_cached_collog(self, collog: Any) -> None:
        """Bind a precomputed fixed-initial Coulomb logarithm onto this tile bundle."""
        self.collog = collog
        self.cached = collog is not None

    def _coefficients(self, f):
        count = f.shape[1]
        start = jax.lax.axis_index("species") * count if self.block.species_parts > 1 else 0
        local_collision = (
            _species_arrays(
                self.collision["collision_arrays"],
                {"mass", "charge", "temp_scaling", "prefac_bps"},
                start,
                count,
            )
            if self.has_collision
            else None
        )
        local_induction = _species_arrays(
            self.induction, {"mass", "charge", "temp_scaling"}, start, count
        )
        local_maxwell = _species_arrays(
            self.model.field_inputs_static,
            {"charge", "prefac_co_qn", "prefac_b_amp", "prefac_b_bpar", "prefac_bps"},
            start,
            count,
        )
        local_ohm = _species_arrays(
            self.ohm_arrays, {"lambda_psolvers", "b_psolvers", "prefac_bps"}, start, count
        )
        species = (
            jax.lax.dynamic_slice_in_dim(self.static["static_species_params"], start, count)
            if self.has_static
            else None
        )
        return (
            start,
            species,
            self._mu_arrays(local_collision, f) if local_collision is not None else None,
            self._mu_arrays(local_induction, f),
            self._mu_arrays(local_maxwell, f),
            self._mu_arrays(local_ohm, f),
        )

    def _mu_arrays(self, arrays, f):
        if self.block.vp_parts > 1:
            count = f.shape[-2]
            start = jax.lax.axis_index("vp") * count
            arrays = {**arrays, "inv_dv": 1.0 / (arrays["vp"][1] - arrays["vp"][0])}
            arrays = _species_arrays(
                arrays,
                {"vp", "vp_weights", "vp_lambda_weights", "vp2_lambda_weights"},
                start,
                count,
            )
        if self.block.mu_parts == 1:
            return arrays
        count = f.shape[-1]
        start = jax.lax.axis_index("mu") * count
        arrays = _species_arrays(arrays, {"mu", "mu_weights"}, start, count)
        return {
            k: (
                jax.lax.dynamic_slice_in_dim(v, start, count, axis=1)
                if k in {"vp_lambda_weights", "vp2_lambda_weights"}
                else v
            )
            for k, v in arrays.items()
        }

    def _sum_species(self, values):
        axes = tuple(
            a for a in ("species", *self.velocity_axes) if self.layout.mesh.shape.get(a, 1) > 1
        )
        return (
            jax.tree_util.tree_map(lambda x: jax.lax.psum(x, axes), values)
            if axes
            else values
        )

    def _is_compute_array(self):
        return self.static["static_arrays"]["is_compute"]

    def _reduce_ohm_moments(self, lam_sp, b_sp):
        lam, rhs = self._sum_species((jnp.sum(lam_sp, axis=1), jnp.sum(b_sp, axis=1)))
        arrays = self.model.ohm_arrays
        boundary = (arrays["is_compute"] != 1) & (arrays["not_in_target"] == 0)
        return jnp.where(boundary[None], 1.0, lam), rhs

    def _collision_moment_stack(self, f, arrays):
        params = self.collision["collision_params"]
        if self.use_kinetic_pallas:
            vp = arrays["vp"][:, None]
            mu = arrays["mu"][None, :]
            w = jnp.pi * arrays["vp_weights"][:, None] * arrays["mu_weights"][None, :]
            vp2 = vp * vp
            weights = jnp.stack((w, w * vp, w * vp2, w * vp2 * vp, w * mu, w * vp * mu), axis=0)
            m = velocity_moments_cublas(f, weights)
            prefac_bps = arrays.get(
                "prefac_bps",
                jnp.sqrt(2.0 * arrays["mass"] * arrays["temp_scaling"])
                * params["rho_over_l"]
                / arrays["charge"],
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
        if not self.has_collision:
            return jnp.zeros((f.shape[0], f.shape[2]), dtype=f.dtype)
        moments = self._collision_moment_stack(f, self._coefficients(f)[2])
        return _jax_coulomb_logarithm(moments, self.collision["collision_params"])

    # ------------------------------------------------------------------
    # Pure-JAX fallback helpers (used on CPU or when Pallas is disabled)
    # ------------------------------------------------------------------
    @staticmethod
    def _vp_boundary(coeff, index, *, with_phi=False):
        if coeff[7] is None:
            return None
        return tuple(v[index][None] if with_phi else v[index] for v in coeff[7])

    def _static_center(self, distribution, fields, coeff, arrays, psolvers, *, boundary=None):
        extra = {}
        if self.block.vp_parts > 1:
            d, h = vp_terms_all(
                distribution[2],
                psolvers["prefac_cd_vp"],
                psolvers["prefac_hyp_vp"],
                with_hyp_vp=self.static["with_hyp_vp"],
                halos=boundary,
            )
            extra = dict(dfdvp_stack=(d,) * 5, hyp_vp_stack=(h,) * 5)
        return self.static["static_toroidal_center_kernel"](
            distribution,
            fields[..., 0],
            fields[..., 1],
            fields[..., 2],
            coeff[1],
            arrays,
            psolvers,
            local_start=2,
            local_size=1,
            sequential_species=True,
            **extra,
        )[0]

    def _collision_part(self, local, index, coeff, collog):
        start, _, ca, _, _, _ = coeff[:6]
        if self.block.species_parts > 1 or self.velocity_axes:
            moments = coeff[6][index]
        else:
            moments = _jax_collision_moments(local, ca, self.collision["collision_params"])
        return _jax_bgk_collision_kernel_from_moments(
            local,
            moments,
            collog[index] if self.cached else None,
            self._mu_arrays(self.collision["collision_arrays"], local),
            self.collision["collision_params"],
            species_offset=start,
        )

    def _setup(self, f, phi, apar, bpar, collog):
        field = jnp.stack((phi, apar, bpar), axis=-1)
        coeff = self._coefficients(f)
        moments = (
            self._collision_moment_stack(f, coeff[2])
            if (self.has_collision and (self.block.species_parts > 1 or self.velocity_axes))
            else None
        )
        vh = vp_halos(f, self.block.vp_parts) if self.block.vp_parts > 1 else None
        return (
            field,
            phi_halos(f, self.block.phi_parts),
            phi_halos(field, self.block.phi_parts),
            (*coeff, moments, vh),
        )

    def _pre(self, f, field, f_halos, field_halos, index, coeff, collog, previous=None):
        if self.has_static:
            tile = stencil_tile(f, f_halos, index, previous, stack=False)
            ft = stencil_tile(field, field_halos, index)
            static = self._static_center(
                tile,
                ft,
                coeff,
                self._mu_arrays(self.static["static_arrays"], tile[2]),
                self.static["static_psolvers"],
                boundary=self._vp_boundary(coeff, index),
            )
        else:
            static = jnp.zeros_like(f[index])
        if not self.has_collision:
            return static
        return static + self._collision_part(f[index], index, coeff, collog)

    def _derivative(self, f, field, fh, eh, index, coeff, collog, epar, previous=None):
        pre = self._pre(f, field, fh, eh, index, coeff, collog, previous)
        return accumulate_dynamic_induction(
            pre[None],
            f[index][None],
            epar[index][None],
            coeff[3],
            vp_halos=self._vp_boundary(coeff, index, with_phi=True),
        )[0]

    # ------------------------------------------------------------------
    # Native JAX Pallas-Triton preparation & dispatch
    # ------------------------------------------------------------------
    def _pallas_prep(self, f, phi, apar, bpar, epar, collog):
        field = jnp.stack((phi, apar, bpar), axis=-1)
        coeff = self._coefficients(f)
        fh = phi_halos(f, self.block.phi_parts)
        eh = phi_halos(field, self.block.phi_parts)
        vh = vp_halos(f, self.block.vp_parts) if self.block.vp_parts > 1 else None
        fields_packed = prepare_fields_packed_pallas(
            field,
            eh,
            epar,
            self._pallas_static,
            self.static["static_psolvers"],
            with_bpar=self._pallas_flags["with_bpar"],
            with_nlin_polarization=self._with_nlin_polarization,
            use_skew=self._use_skew,
        )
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
        local_static = self._mu_arrays(self.static["static_arrays"], f)
        return (
            fh,
            vh,
            None,
            self._pallas_static,
            fields_packed,
            coll_params,
            coeff,
            local_static["vp"],
            local_static["mu"],
        )

    def _pallas_stage(
        self,
        mode,
        f,
        phi,
        apar,
        bpar,
        epar,
        collog,
        *,
        a=0.0,
        b=0.0,
        dt=0.0,
        extra_args=(),
        is_last: bool = False,
        include_induction: bool = True,
    ):
        fh, vh, f_ghosts, packed_static, fields_packed, coll_params, coeff, vp_loc, mu_loc = (
            self._pallas_prep(f, phi, apar, bpar, epar, collog)
        )
        scalars = build_scalars(self.static["static_psolvers"], a=a, b=b, dt=dt)
        return call_kinetic_stage_pallas(
            mode=mode,
            f=f,
            f_halos=fh,
            vp_halos=vh,
            f_ghosts=f_ghosts,
            packed_static=packed_static,
            fields_packed=fields_packed,
            coll_params=coll_params,
            species_params=coeff[1],
            vp=vp_loc,
            mu=mu_loc,
            scalars=scalars,
            flags=self._pallas_flags,
            extra_args=extra_args,
            is_last=is_last,
            include_induction=include_induction,
            use_skew=self._use_skew,
        )

    # ------------------------------------------------------------------
    # Field source reductions (Maxwell, Bpar, Ohm)
    # ------------------------------------------------------------------
    def _maxwell(self, f):
        return self._sum_species(self._maxwell_local(f))

    def _maxwell_local(self, f, *, bpar_only: bool = False):
        coeff = self._coefficients(f)[4]
        if self.use_kinetic_pallas:
            vp = coeff["vp"][:, None]
            mu = coeff["mu"][None, :]
            w = jnp.pi * coeff["vp_weights"][:, None] * coeff["mu_weights"][None, :]
            weights = (
                jnp.stack((w * mu, w * vp * mu), axis=0)
                if bpar_only
                else jnp.stack((w, w * vp, w * vp * vp, w * mu, w * vp * mu), axis=0)
            )
            m = velocity_moments_cublas(f, weights)

            def project(idx, key, *, bps: bool = False):
                weight = coeff[key] * (coeff["prefac_bps"] if bps else 1.0)
                return jnp.sum(weight[None, :, None] * m[..., idx], axis=1)

            b, curl = coeff["abs_b"][None, :], coeff["curl_normb_y"][None, :]
            magnetic = (
                b * project(-2, "prefac_b_bpar") + curl * project(-1, "prefac_b_bpar", bps=True)
            )
            if bpar_only:
                return magnetic
            co = (coeff["jacobian"] / (coeff["abs_b"] * coeff["abs_b"]))[None, :] * (
                b * project(0, "prefac_co_qn") + curl * project(1, "prefac_co_qn", bps=True)
            )
            qn = b * project(0, "charge") + curl * project(1, "charge", bps=True)
            amp = b * project(1, "prefac_b_amp") + curl * project(2, "prefac_b_amp", bps=True)
            mask = coeff["is_compute"][None, :] == 1
            return co, jnp.where(mask, qn, 0.0), jnp.where(mask, amp, 0.0), magnetic
        if bpar_only:
            return jax.lax.map(lambda plane: maxwell_b_bpar_kernel(plane[None], coeff)[0], f)
        return jax.lax.map(lambda plane: tuple(x[0] for x in maxwell_field_inputs_kernel(plane[None], coeff)), f)

    def _bpar(self, f):
        return self._sum_species(self._maxwell_local(f, bpar_only=True))

    def _ohm(self, f, phi, apar, bpar, collog):
        return self._ohm_impl(f, phi, apar, bpar, collog, retain=False)

    def _ohm_cached(self, f, phi, apar, bpar, collog):
        return self._ohm_impl(f, phi, apar, bpar, collog, retain=True)

    def _ohm_impl(self, f, phi, apar, bpar, collog, *, retain: bool):
        if self.use_kinetic_pallas:
            fh, vh, f_ghosts, packed_static, fields_packed, coll_params, coeff, vp_loc, mu_loc = (
                self._pallas_prep(f, phi, apar, bpar, None, collog)
            )
            ohm_c = coeff[5]
            ohm_vw = ohm_velocity_weights(ohm_c["vp"], ohm_c["vp_weights"], ohm_c["mu_weights"])
            ohm_sp = jnp.stack(
                (ohm_c["lambda_psolvers"], ohm_c["b_psolvers"], ohm_c["prefac_bps"]), axis=-1
            )
            scalars = build_scalars(self.static["static_psolvers"])
            out = call_kinetic_stage_pallas(
                mode=MODE_OHM_CACHED if retain else MODE_OHM,
                f=f,
                f_halos=fh,
                vp_halos=vh,
                f_ghosts=f_ghosts,
                packed_static=packed_static,
                fields_packed=fields_packed,
                coll_params=coll_params,
                species_params=coeff[1],
                vp=vp_loc,
                mu=mu_loc,
                scalars=scalars,
                flags=self._pallas_flags,
                extra_args=(ohm_vw, ohm_sp),
                include_induction=False,
                use_skew=self._use_skew,
            )
            moments = self._reduce_ohm_moments(out[0], out[1])
            return (*moments, out[2]) if retain else moments
        field, fh, eh, coeff = self._setup(f, phi, apar, bpar, collog)

        def plane(index):
            pre = self._pre(f, field, fh, eh, index, coeff, collog)
            moments = tuple(
                x[0] for x in ohm_inputs_from_distribution_kernel(f[index][None], pre[None], coeff[5])
            )
            return (*moments, pre) if retain else moments

        values = jax.lax.map(plane, jnp.arange(f.shape[0]))
        lam, rhs = self._sum_species(values[:2])
        arrays = self.model.ohm_arrays
        boundary = (arrays["is_compute"] != 1) & (arrays["not_in_target"] == 0)
        moments = (jnp.where(boundary[None], 1.0, lam), rhs)
        return (*moments, values[2]) if retain else moments

    def _finish_rhs(self, pre, f, epar):
        """Donate the retained pre-dynamic RHS and accumulate dynamic induction."""
        coeff_all = self._coefficients(f)
        vh = vp_halos(f, self.block.vp_parts) if self.block.vp_parts > 1 else None
        if self.use_kinetic_pallas:
            return call_finish_rhs_pallas(
                pre, f, epar, vh, self._is_compute_array(), coeff_all[1], self._pallas_inv_dv
            )
        coeff = coeff_all[3]

        def body(i, out):
            rhs = accumulate_dynamic_induction(
                out[i][None],
                f[i][None],
                epar[i][None],
                coeff,
                vp_halos=None if vh is None else tuple(v[i][None] for v in vh),
            )[0]
            return jax.lax.dynamic_update_index_in_dim(out, rhs, i, axis=0)

        return jax.lax.fori_loop(0, f.shape[0], body, pre)

    # ------------------------------------------------------------------
    # Kinetic RHS & RK/LSRK stage update kernels
    # ------------------------------------------------------------------
    def _rhs(self, f, phi, apar, bpar, epar, collog):
        if self.use_kinetic_pallas:
            return self._pallas_stage(MODE_RHS, f, phi, apar, bpar, epar, collog)
        field, fh, eh, coeff = self._setup(f, phi, apar, bpar, collog)
        return jax.lax.map(
            lambda i: self._derivative(f, field, fh, eh, i, coeff, collog, epar),
            jnp.arange(f.shape[0]),
        )

    def _first(self, original, phi, apar, bpar, epar, collog, weight, next_scale):
        if self.use_kinetic_pallas:
            return self._pallas_stage(
                MODE_FERK4_FIRST, original, phi, apar, bpar, epar, collog,
                a=weight, b=next_scale,
            )
        field, fh, eh, coeff = self._setup(original, phi, apar, bpar, collog)

        def plane(i):
            rhs = self._derivative(original, field, fh, eh, i, coeff, collog, epar)
            return original[i] + weight * rhs, original[i] + next_scale * rhs

        return jax.lax.map(plane, jnp.arange(original.shape[0]))

    def _lsrk_first(self, f, phi, apar, bpar, epar, collog, dt):
        if self.use_kinetic_pallas:
            return self._pallas_stage(
                MODE_LSRK_FIRST, f, phi, apar, bpar, epar, collog, dt=dt,
            )
        field, fh, eh, coeff = self._setup(f, phi, apar, bpar, collog)
        return jax.lax.map(
            lambda i: dt * self._derivative(f, field, fh, eh, i, coeff, collog, epar),
            jnp.arange(f.shape[0]),
        )

    def _lsrk_residual(self, f, residual, phi, apar, bpar, epar, collog, a, dt):
        if self.use_kinetic_pallas:
            return self._pallas_stage(
                MODE_LSRK_RESIDUAL, f, phi, apar, bpar, epar, collog,
                a=a, dt=dt, extra_args=(residual,),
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
        return self._pallas_stage(
            MODE_LSRK_FIRST_FUSED, f, phi, apar, bpar, epar, collog, b=b, dt=dt,
        )

    def _lsrk_stage_fused_impl(
        self, f, residual, phi, apar, bpar, epar, collog, a, b, dt, *, is_last: bool
    ):
        return self._pallas_stage(
            MODE_LSRK_STAGE_FUSED, f, phi, apar, bpar, epar, collog,
            a=a, b=b, dt=dt, extra_args=(residual,), is_last=is_last,
        )

    def _lsrk_stage_fused(self, f, residual, phi, apar, bpar, epar, collog, a, b, dt):
        return self._lsrk_stage_fused_impl(
            f, residual, phi, apar, bpar, epar, collog, a, b, dt, is_last=False
        )

    def _lsrk_stage_fused_last(self, f, residual, phi, apar, bpar, epar, collog, a, b, dt):
        return self._lsrk_stage_fused_impl(
            f, residual, phi, apar, bpar, epar, collog, a, b, dt, is_last=True
        )

    def _advance(self, original, accumulated, stage, phi, apar, bpar, epar, collog, weight, next_scale):
        if self.use_kinetic_pallas:
            return self._pallas_stage(
                MODE_FERK4_ADVANCE, stage, phi, apar, bpar, epar, collog,
                a=weight, b=next_scale, extra_args=(original, accumulated),
            )
        field, fh, eh, coeff = self._setup(stage, phi, apar, bpar, collog)

        def body(i, buffers):
            acc, current, previous = buffers
            rhs = self._derivative(current, field, fh, eh, i, coeff, collog, epar, previous)
            previous = jnp.stack((previous[1], current[i]))
            acc = jax.lax.dynamic_update_index_in_dim(acc, acc[i] + weight * rhs, i, axis=0)
            current = jax.lax.dynamic_update_index_in_dim(
                current, original[i] + next_scale * rhs, i, axis=0
            )
            return acc, current, previous

        acc, nxt, _ = jax.lax.fori_loop(0, stage.shape[0], body, (accumulated, stage, fh[0]))
        return acc, nxt

    def _final(self, stage, accumulated, phi, apar, bpar, epar, collog, weight):
        if self.use_kinetic_pallas:
            return self._pallas_stage(
                MODE_FERK4_FINAL, stage, phi, apar, bpar, epar, collog,
                a=weight, extra_args=(accumulated,),
            )
        field, fh, eh, coeff = self._setup(stage, phi, apar, bpar, collog)

        def body(i, acc):
            rhs = self._derivative(stage, field, fh, eh, i, coeff, collog, epar)
            return jax.lax.dynamic_update_index_in_dim(acc, acc[i] + weight * rhs, i, axis=0)

        return jax.lax.fori_loop(0, stage.shape[0], body, accumulated)

    def log_for(self, f):
        if self.collog is not None:
            return self.collog
        return jnp.zeros((f.shape[0], f.shape[2]), dtype=f.dtype)
