"""Static Vlasov RHS operators.

GENEX's non-spectral static RHS is larger than the current restart payload: it
needs 4 field-line maps, field-line lengths, 5-point RZ neighbors, buffer-zone
classification, and several magnetic-field derivative/metric arrays. This
module keeps the implemented streaming operator explicit and provides a strict
readiness check for the full GENEX operator so the timestep cannot silently call
a reduced RHS while claiming full equivalence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import jax
import jax.numpy as jnp
from jax.experimental import sparse as jsparse


class MissingStaticRhsInputs(RuntimeError):
    """Raised when the full GENEX static RHS cannot be evaluated."""


_JITTED_FULL_RHS_CACHE: dict[tuple[int, int], Callable[..., tuple[jax.Array, jax.Array, jax.Array]]] = {}


FULL_STATIC_RHS_MESH_FIELDS = (
    "point_dabsBdx",
    "point_dabsBdy",
    "point_dabsBdz",
    "point_normb_R",
    "point_normb_Z",
    "point_inv_g",
    "point_dgyxdy_over_g",
    "point_dgyzdy_over_g",
    "point_dgyxdz_over_g",
    "point_dgyzdx_over_g",
    "neighbor_indices",
    "buf_zone",
)

FULL_STATIC_RHS_CONTEXT_FIELDS = (
    "mapping_positive1",
    "mapping_positive2",
    "mapping_negative1",
    "mapping_negative2",
    "fieldline_length_positive1",
    "fieldline_length_positive2",
    "fieldline_length_negative1",
    "fieldline_length_negative2",
)


@dataclass(frozen=True)
class StaticRhsReadiness:
    ready: bool
    missing_mesh_fields: tuple[str, ...]
    missing_context_fields: tuple[str, ...]
    missing_config_fields: tuple[str, ...]

    def require(self) -> None:
        if self.ready:
            return
        parts: list[str] = []
        if self.missing_mesh_fields:
            parts.append("mesh fields: " + ", ".join(self.missing_mesh_fields))
        if self.missing_context_fields:
            parts.append("context fields: " + ", ".join(self.missing_context_fields))
        if self.missing_config_fields:
            parts.append("config fields: " + ", ".join(self.missing_config_fields))
        raise MissingStaticRhsInputs("full GENEX static RHS is missing " + "; ".join(parts))


def check_full_static_rhs_ready(init: Any, context: Any) -> StaticRhsReadiness:
    mesh = init.mesh
    missing_mesh = tuple(name for name in FULL_STATIC_RHS_MESH_FIELDS if getattr(mesh, name, None) is None)
    missing_context = tuple(name for name in FULL_STATIC_RHS_CONTEXT_FIELDS if getattr(context, name, None) is None)
    config = getattr(init.config, "static_rhs", None)
    required_config_fields = (
        "int_order",
        "advection_scheme",
        "hyp_xz",
        "hyp_y",
        "hyp_vp",
        "buf_zone_size",
        "buf_zone_strength",
        "buf_zone_size_axis",
        "buf_zone_strength_axis",
        "with_rhs",
        "with_em_flutter",
        "with_nlin_polarization",
        "with_bpar",
        "flr_model",
    )
    missing_config = [
        f"static_rhs.{name}"
        for name in required_config_fields
        if config is None or getattr(config, name, None) is None
    ]
    if config is not None and getattr(config, "with_bpar", False):
        state_has_bpar = getattr(init.state, "parallel_magnetic_perturbation", None) is not None
        if not state_has_bpar:
            missing_config.append("state.parallel_magnetic_perturbation required when static_rhs.with_bpar=true")
    return StaticRhsReadiness(
        ready=not missing_mesh and not missing_context and not missing_config,
        missing_mesh_fields=missing_mesh,
        missing_context_fields=missing_context,
        missing_config_fields=tuple(missing_config),
    )


def apply_mapping_to_planes(active_distribution: jax.Array, mapping: jsparse.BCOO) -> jax.Array:
    n_species, n_phi, n_active, n_vp, n_mu = active_distribution.shape
    vectors = jnp.transpose(active_distribution, (2, 0, 1, 3, 4)).reshape(n_active, -1)
    mapped = mapping @ vectors
    n_out = int(mapping.shape[0])
    return jnp.transpose(mapped.reshape(n_out, n_species, n_phi, n_vp, n_mu), (1, 2, 0, 3, 4))


def apply_mapping_to_scalar_planes(active_values: jax.Array, mapping: jsparse.BCOO) -> jax.Array:
    values = jnp.transpose(active_values, (1, 0))
    mapped = mapping @ values
    return jnp.transpose(mapped, (1, 0))


def _compute_mapping(context: Any, name: str) -> jsparse.BCOO:
    compute_mapping = getattr(context, "mapping_compute_" + name, None)
    if compute_mapping is not None:
        return compute_mapping
    return getattr(context, "mapping_" + name)


def _select_compute_rows(mapped: jax.Array, compute_rows: jax.Array, n_compute: int, axis: int) -> jax.Array:
    if int(mapped.shape[axis]) == int(n_compute):
        return mapped
    return jnp.take(mapped, compute_rows, axis=axis)


def _derivative_weights(x: jax.Array, order: int) -> jax.Array:
    powers = jnp.arange(5, dtype=jnp.float64)
    matrix = x[:, None, :] ** powers[None, :, None]
    rhs = jnp.zeros((x.shape[0], 5), dtype=jnp.float64).at[:, order].set(float(math.factorial(order)))
    return jnp.linalg.solve(matrix, rhs[..., None]).squeeze(-1)


def _neighbor(mesh: Any, di: int, dj: int) -> jax.Array:
    return jnp.asarray(mesh.neighbor_indices[di + 2, dj + 2, :], dtype=jnp.int32)


def _neighbor_at(mesh: Any, points: jax.Array, di: int, dj: int) -> jax.Array:
    return jnp.take(_neighbor(mesh, di, dj), points, axis=0)


def _point_array(mesh: Any, name: str) -> jax.Array:
    return jnp.asarray(getattr(mesh, name), dtype=jnp.float64)


def _first_rz(values: jax.Array, mesh: Any, di: int, dj: int, prefac: float) -> jax.Array:
    if di:
        mm = _neighbor(mesh, -2 * di, 0)
        m = _neighbor(mesh, -di, 0)
        p = _neighbor(mesh, di, 0)
        pp = _neighbor(mesh, 2 * di, 0)
    else:
        mm = _neighbor(mesh, 0, -2 * dj)
        m = _neighbor(mesh, 0, -dj)
        p = _neighbor(mesh, 0, dj)
        pp = _neighbor(mesh, 0, 2 * dj)
    return prefac * (
        (-1.0 / 12.0) * jnp.take(values, pp, axis=-1)
        + (2.0 / 3.0) * jnp.take(values, p, axis=-1)
        - (2.0 / 3.0) * jnp.take(values, m, axis=-1)
        + (1.0 / 12.0) * jnp.take(values, mm, axis=-1)
    )


def _first_rz_distribution(distribution: jax.Array, mesh: Any, di: int, dj: int, prefac: float) -> jax.Array:
    if di:
        mm = _neighbor(mesh, -2 * di, 0)
        m = _neighbor(mesh, -di, 0)
        p = _neighbor(mesh, di, 0)
        pp = _neighbor(mesh, 2 * di, 0)
    else:
        mm = _neighbor(mesh, 0, -2 * dj)
        m = _neighbor(mesh, 0, -dj)
        p = _neighbor(mesh, 0, dj)
        pp = _neighbor(mesh, 0, 2 * dj)
    return prefac * (
        (-1.0 / 12.0) * jnp.take(distribution, pp, axis=2)
        + (2.0 / 3.0) * jnp.take(distribution, p, axis=2)
        - (2.0 / 3.0) * jnp.take(distribution, m, axis=2)
        + (1.0 / 12.0) * jnp.take(distribution, mm, axis=2)
    )


def _first_rz_distribution_at_points(
    distribution: jax.Array,
    mesh: Any,
    points: jax.Array,
    di: int,
    dj: int,
    prefac: float,
) -> jax.Array:
    if di:
        mm = _neighbor_at(mesh, points, -2 * di, 0)
        m = _neighbor_at(mesh, points, -di, 0)
        p = _neighbor_at(mesh, points, di, 0)
        pp = _neighbor_at(mesh, points, 2 * di, 0)
    else:
        mm = _neighbor_at(mesh, points, 0, -2 * dj)
        m = _neighbor_at(mesh, points, 0, -dj)
        p = _neighbor_at(mesh, points, 0, dj)
        pp = _neighbor_at(mesh, points, 0, 2 * dj)
    return prefac * (
        (-1.0 / 12.0) * jnp.take(distribution, pp, axis=2)
        + (2.0 / 3.0) * jnp.take(distribution, p, axis=2)
        - (2.0 / 3.0) * jnp.take(distribution, m, axis=2)
        + (1.0 / 12.0) * jnp.take(distribution, mm, axis=2)
    )


def _weno3_left_interface(f_im1: jax.Array, f_i: jax.Array, f_ip1: jax.Array) -> jax.Array:
    eps = 1.0e-12
    p0 = -0.5 * f_im1 + 1.5 * f_i
    p1 = 0.5 * f_i + 0.5 * f_ip1
    beta0 = (f_i - f_im1) ** 2
    beta1 = (f_ip1 - f_i) ** 2
    alpha0 = (1.0 / 3.0) / (eps + beta0) ** 2
    alpha1 = (2.0 / 3.0) / (eps + beta1) ** 2
    return (alpha0 * p0 + alpha1 * p1) / (alpha0 + alpha1)


def _weno3_right_interface(f_i: jax.Array, f_ip1: jax.Array, f_ip2: jax.Array) -> jax.Array:
    eps = 1.0e-12
    p0 = 0.5 * f_i + 0.5 * f_ip1
    p1 = 1.5 * f_ip1 - 0.5 * f_ip2
    beta0 = (f_ip1 - f_i) ** 2
    beta1 = (f_ip2 - f_ip1) ** 2
    alpha0 = (2.0 / 3.0) / (eps + beta0) ** 2
    alpha1 = (1.0 / 3.0) / (eps + beta1) ** 2
    return (alpha0 * p0 + alpha1 * p1) / (alpha0 + alpha1)


def _weno3_vp_derivative(f: jax.Array, speed: jax.Array, dv: jax.Array) -> jax.Array:
    """Return an upwind WENO3 approximation to df/dvp.

    This is intentionally used as an experimental replacement for the
    nonconservative ``speed * df/dvp`` term, not as a conservative flux
    divergence. GENEX's centered path remains the default.
    """

    fp = jnp.pad(f, ((0, 0), (0, 0), (0, 0), (2, 2), (0, 0)), mode="edge")
    f_im1 = fp[:, :, :, 1:-3, :]
    f_i = fp[:, :, :, 2:-2, :]
    f_ip1 = fp[:, :, :, 3:-1, :]
    f_ip2 = fp[:, :, :, 4:, :]

    fhat_plus_r = _weno3_left_interface(f_im1, f_i, f_ip1)
    fhat_minus_r = _weno3_right_interface(f_i, f_ip1, f_ip2)

    fp_left = jnp.pad(fhat_plus_r, ((0, 0), (0, 0), (0, 0), (1, 0), (0, 0)), mode="edge")[:, :, :, :-1, :]
    fm_left = jnp.pad(fhat_minus_r, ((0, 0), (0, 0), (0, 0), (1, 0), (0, 0)), mode="edge")[:, :, :, :-1, :]
    df_plus = (fhat_plus_r - fp_left) / dv
    df_minus = (fhat_minus_r - fm_left) / dv
    return jnp.where(speed >= 0.0, df_plus, df_minus)


def _weno3_five_point_derivative(
    f_mm: jax.Array,
    f_m: jax.Array,
    f_0: jax.Array,
    f_p: jax.Array,
    f_pp: jax.Array,
    speed: jax.Array,
    spacing: jax.Array | float,
) -> jax.Array:
    fhat_plus_r = _weno3_left_interface(f_m, f_0, f_p)
    fhat_plus_l = _weno3_left_interface(f_mm, f_m, f_0)
    fhat_minus_r = _weno3_right_interface(f_0, f_p, f_pp)
    fhat_minus_l = _weno3_right_interface(f_m, f_0, f_p)
    df_plus = (fhat_plus_r - fhat_plus_l) / spacing
    df_minus = (fhat_minus_r - fhat_minus_l) / spacing
    return jnp.where(speed >= 0.0, df_plus, df_minus)


def _weno3_rz_distribution_at_points(
    distribution: jax.Array,
    mesh: Any,
    points: jax.Array,
    di: int,
    dj: int,
    speed: jax.Array,
    spacing: float,
) -> jax.Array:
    if di:
        mm = _neighbor_at(mesh, points, -2 * di, 0)
        m = _neighbor_at(mesh, points, -di, 0)
        p = _neighbor_at(mesh, points, di, 0)
        pp = _neighbor_at(mesh, points, 2 * di, 0)
    else:
        mm = _neighbor_at(mesh, points, 0, -2 * dj)
        m = _neighbor_at(mesh, points, 0, -dj)
        p = _neighbor_at(mesh, points, 0, dj)
        pp = _neighbor_at(mesh, points, 0, 2 * dj)
    return _weno3_five_point_derivative(
        jnp.take(distribution, mm, axis=2),
        jnp.take(distribution, m, axis=2),
        jnp.take(distribution, points, axis=2),
        jnp.take(distribution, p, axis=2),
        jnp.take(distribution, pp, axis=2),
        speed,
        float(spacing),
    )


def _arakawa(zeta: jax.Array, psi: jax.Array) -> jax.Array:
    z = zeta
    p = psi
    jplusplus = (z[2, 1] - z[0, 1]) * (p[1, 2] - p[1, 0]) - (z[1, 2] - z[1, 0]) * (p[2, 1] - p[0, 1])
    jpluscross = (
        z[2, 1] * (p[2, 2] - p[2, 0])
        - z[0, 1] * (p[0, 2] - p[0, 0])
        - z[1, 2] * (p[2, 2] - p[0, 2])
        + z[1, 0] * (p[2, 0] - p[0, 0])
    )
    jcrossplus = (
        z[2, 2] * (p[1, 2] - p[2, 1])
        - z[0, 0] * (p[0, 1] - p[1, 0])
        - z[0, 2] * (p[1, 2] - p[0, 1])
        + z[2, 0] * (p[2, 1] - p[1, 0])
    )
    return jplusplus + jpluscross + jcrossplus


def _arakawa_from_points(
    z00: jax.Array,
    z01: jax.Array,
    z02: jax.Array,
    z10: jax.Array,
    z11: jax.Array,
    z12: jax.Array,
    z20: jax.Array,
    z21: jax.Array,
    z22: jax.Array,
    p00: jax.Array,
    p01: jax.Array,
    p02: jax.Array,
    p10: jax.Array,
    p11: jax.Array,
    p12: jax.Array,
    p20: jax.Array,
    p21: jax.Array,
    p22: jax.Array,
) -> jax.Array:
    """Arakawa bracket without materializing stacked 3x3 stencil tensors."""

    del z11, p11
    jplusplus = (z21 - z01) * (p12 - p10) - (z12 - z10) * (p21 - p01)
    jpluscross = z21 * (p22 - p20) - z01 * (p02 - p00) - z12 * (p22 - p02) + z10 * (p20 - p00)
    jcrossplus = z22 * (p12 - p21) - z00 * (p01 - p10) - z02 * (p12 - p01) + z20 * (p21 - p10)
    return jplusplus + jpluscross + jcrossplus


def _compute_full_genex_static_rhs_arrays(
    distribution: jax.Array,
    phi: jax.Array,
    apar: jax.Array,
    bpar: jax.Array,
    *,
    mesh: Any,
    config: Any,
    context: Any,
) -> jax.Array:
    static = config.static_rhs
    species = tuple(config.species)
    n_species, n_phi, n_points, n_vp, n_mu = distribution.shape
    active_points = context.active_points
    compute_points = context.compute_points
    active_distribution = jnp.take(distribution, active_points, axis=2)
    active_phi = jnp.take(phi, active_points, axis=1)
    active_apar = jnp.take(apar, active_points, axis=1)
    active_bpar = jnp.take(bpar, active_points, axis=1)

    lengths = jnp.stack(
        (
            -context.fieldline_length_negative2,
            -context.fieldline_length_negative1,
            jnp.zeros_like(context.fieldline_length_positive1),
            context.fieldline_length_positive1,
            context.fieldline_length_positive2,
        ),
        axis=1,
    )
    w_cd_y = _derivative_weights(lengths, 1)
    use_hyp_y = float(static.hyp_y) != 0.0
    w_hyp_y = float(static.hyp_y) * _derivative_weights(lengths, 4) if use_hyp_y else None
    active_to_row = jnp.full((n_points,), -1, dtype=jnp.int32).at[active_points].set(jnp.arange(active_points.size, dtype=jnp.int32))
    compute_rows = active_to_row[compute_points]
    n_compute = int(compute_points.size)

    def scalar_map_to_compute(active_values: jax.Array, shift: int, name: str) -> jax.Array:
        mapped = apply_mapping_to_scalar_planes(jnp.roll(active_values, shift=shift, axis=0), _compute_mapping(context, name))
        return _select_compute_rows(mapped, compute_rows, n_compute, axis=1)

    phi_mm = scalar_map_to_compute(active_phi, 2, "negative2")
    phi_m = scalar_map_to_compute(active_phi, 1, "negative1")
    phi_p = scalar_map_to_compute(active_phi, -1, "positive1")
    phi_pp = scalar_map_to_compute(active_phi, -2, "positive2")
    apar_mm = scalar_map_to_compute(active_apar, 2, "negative2")
    apar_m = scalar_map_to_compute(active_apar, 1, "negative1")
    apar_p = scalar_map_to_compute(active_apar, -1, "positive1")
    apar_pp = scalar_map_to_compute(active_apar, -2, "positive2")
    if static.with_bpar:
        bpar_mm = scalar_map_to_compute(active_bpar, 2, "negative2")
        bpar_m = scalar_map_to_compute(active_bpar, 1, "negative1")
        bpar_p = scalar_map_to_compute(active_bpar, -1, "positive1")
        bpar_pp = scalar_map_to_compute(active_bpar, -2, "positive2")
    else:
        zero_scalar_compute = jnp.zeros((n_phi, n_compute), dtype=jnp.float64)
        bpar_mm = bpar_m = bpar_p = bpar_pp = zero_scalar_compute

    prefac_cd_xz = 1.0 / float(mesh.spacing_r)
    prefac_arakawa = 1.0 / (12.0 * float(mesh.spacing_r) ** 2)
    prefac_cd_vp = 1.0 / (context.vp[1] - context.vp[0])
    prefac_h2 = (float(config.normalization.rho_ref) / float(config.normalization.l_ref)) ** 2 if static.with_nlin_polarization else 0.0

    dphidx_h2 = 0.5 * prefac_cd_xz * (jnp.take(phi, _neighbor(mesh, 1, 0), axis=1) - jnp.take(phi, _neighbor(mesh, -1, 0), axis=1))
    dphidz_h2 = 0.5 * prefac_cd_xz * (jnp.take(phi, _neighbor(mesh, 0, 1), axis=1) - jnp.take(phi, _neighbor(mesh, 0, -1), axis=1))
    absb = _point_array(mesh, "point_absB")
    h2 = -prefac_h2 * (dphidx_h2 * dphidx_h2 + dphidz_h2 * dphidz_h2) / (2.0 * absb[None, :] ** 2)
    active_h2 = jnp.take(h2, active_points, axis=1)
    h2_mm = scalar_map_to_compute(active_h2, 2, "negative2")
    h2_m = scalar_map_to_compute(active_h2, 1, "negative1")
    h2_p = scalar_map_to_compute(active_h2, -1, "positive1")
    h2_pp = scalar_map_to_compute(active_h2, -2, "positive2")

    w1 = w_cd_y[compute_rows]
    f0a = active_distribution[:, :, compute_rows, :, :]
    dfdy = w1[None, None, :, 2, None, None] * f0a
    y_planes: dict[int, jax.Array] = {2: f0a}
    if use_hyp_y:
        wh = w_hyp_y[compute_rows]
        hyp_y = wh[None, None, :, 2, None, None] * f0a
    for weight_index, shift, mapping in (
        (0, 2, _compute_mapping(context, "negative2")),
        (1, 1, _compute_mapping(context, "negative1")),
        (3, -1, _compute_mapping(context, "positive1")),
        (4, -2, _compute_mapping(context, "positive2")),
    ):
        mapped = apply_mapping_to_planes(jnp.roll(active_distribution, shift=shift, axis=1), mapping)
        mapped = _select_compute_rows(mapped, compute_rows, n_compute, axis=2)
        y_planes[weight_index] = mapped
        dfdy = dfdy + w1[None, None, :, weight_index, None, None] * mapped
        if use_hyp_y:
            hyp_y = hyp_y + wh[None, None, :, weight_index, None, None] * mapped
    hyp_y = -hyp_y if use_hyp_y else jnp.zeros_like(f0a)

    scalar_y = {}
    for base, mm, m, p, pp in (
        ("phi", phi_mm, phi_m, phi_p, phi_pp),
        ("apar", apar_mm, apar_m, apar_p, apar_pp),
        ("bpar", bpar_mm, bpar_m, bpar_p, bpar_pp),
        ("h2", h2_mm, h2_m, h2_p, h2_pp),
    ):
        center = jnp.take(locals()[base if base != "h2" else "h2"], compute_points, axis=1) if base == "h2" else jnp.take(locals()[base], compute_points, axis=1)
        scalar_y[base] = (
            w1[None, :, 0] * mm
            + w1[None, :, 1] * m
            + w1[None, :, 2] * center
            + w1[None, :, 3] * p
            + w1[None, :, 4] * pp
        )

    dfdx = _first_rz_distribution_at_points(distribution, mesh, compute_points, 1, 0, prefac_cd_xz)
    dfdz = _first_rz_distribution_at_points(distribution, mesh, compute_points, 0, 1, prefac_cd_xz)
    dphidx = jnp.take(_first_rz(phi, mesh, 1, 0, prefac_cd_xz), compute_points, axis=1)
    dphidz = jnp.take(_first_rz(phi, mesh, 0, 1, prefac_cd_xz), compute_points, axis=1)
    dadx = jnp.take(_first_rz(apar, mesh, 1, 0, prefac_cd_xz), compute_points, axis=1)
    dadz = jnp.take(_first_rz(apar, mesh, 0, 1, prefac_cd_xz), compute_points, axis=1)
    if static.with_bpar:
        dbpdx = jnp.take(_first_rz(bpar, mesh, 1, 0, prefac_cd_xz), compute_points, axis=1)
        dbpdz = jnp.take(_first_rz(bpar, mesh, 0, 1, prefac_cd_xz), compute_points, axis=1)
    else:
        dbpdx = jnp.zeros((n_phi, n_compute), dtype=jnp.float64)
        dbpdz = jnp.zeros((n_phi, n_compute), dtype=jnp.float64)
    dh2dx = jnp.take(_first_rz(h2, mesh, 1, 0, prefac_cd_xz), compute_points, axis=1)
    dh2dz = jnp.take(_first_rz(h2, mesh, 0, 1, prefac_cd_xz), compute_points, axis=1)

    f = jnp.take(distribution, compute_points, axis=2)
    f_pad = jnp.pad(f, ((0, 0), (0, 0), (0, 0), (2, 2), (0, 0)), mode="edge")
    dfdvp = prefac_cd_vp * (
        (-1.0 / 12.0) * f_pad[:, :, :, 4:, :]
        + (2.0 / 3.0) * f_pad[:, :, :, 3:-1, :]
        - (2.0 / 3.0) * f_pad[:, :, :, 1:-3, :]
        + (1.0 / 12.0) * f_pad[:, :, :, :-4, :]
    )
    if float(static.hyp_vp) == 0.0:
        hyp_vp = jnp.zeros_like(dfdvp)
    else:
        hyp_vp = -float(static.hyp_vp) * (
            f_pad[:, :, :, :-4, :] - 4.0 * f_pad[:, :, :, 1:-3, :] + 6.0 * f_pad[:, :, :, 2:-2, :] - 4.0 * f_pad[:, :, :, 3:-1, :] + f_pad[:, :, :, 4:, :]
        )

    x_m1 = _neighbor_at(mesh, compute_points, -1, 0); x_p1 = _neighbor_at(mesh, compute_points, 1, 0)
    z_m1 = _neighbor_at(mesh, compute_points, 0, -1); z_p1 = _neighbor_at(mesh, compute_points, 0, 1)
    if float(static.hyp_xz) == 0.0:
        hyp_xz = jnp.zeros_like(f)
    else:
        x_m2 = _neighbor_at(mesh, compute_points, -2, 0); x_p2 = _neighbor_at(mesh, compute_points, 2, 0)
        z_m2 = _neighbor_at(mesh, compute_points, 0, -2); z_p2 = _neighbor_at(mesh, compute_points, 0, 2)
        xmzp = _neighbor_at(mesh, compute_points, -1, 1); xpzm = _neighbor_at(mesh, compute_points, 1, -1); xmzm = _neighbor_at(mesh, compute_points, -1, -1); xpzp = _neighbor_at(mesh, compute_points, 1, 1)
        hyp_x = (
            jnp.take(distribution, x_m2, axis=2) - 8.0 * jnp.take(distribution, x_m1, axis=2)
            + 2.0 * jnp.take(distribution, xmzp, axis=2) + 20.0 * f
            + 2.0 * jnp.take(distribution, xpzm, axis=2) - 8.0 * jnp.take(distribution, x_p1, axis=2)
            + jnp.take(distribution, x_p2, axis=2)
        )
        hyp_z = (
            jnp.take(distribution, z_m2, axis=2) - 8.0 * jnp.take(distribution, z_m1, axis=2)
            + 2.0 * jnp.take(distribution, xmzm, axis=2) + 2.0 * jnp.take(distribution, xpzp, axis=2)
            - 8.0 * jnp.take(distribution, z_p1, axis=2) + jnp.take(distribution, z_p2, axis=2)
        )
        hyp_xz = -float(static.hyp_xz) * (hyp_x + hyp_z)
    buf = jnp.asarray(mesh.buf_zone, dtype=jnp.int32)
    buf_prefac = jnp.where(
        buf == 3,
        float(static.buf_zone_strength_axis),
        jnp.where(buf > 0, float(static.buf_zone_strength), 0.0),
    )
    dif = buf_prefac[compute_points][None, None, :, None, None] * (
        jnp.take(distribution, x_m1, axis=2) - 4.0 * f + jnp.take(distribution, x_p1, axis=2)
        + jnp.take(distribution, z_m1, axis=2) + jnp.take(distribution, z_p1, axis=2)
    )
    dif_xz = dif

    mass = jnp.asarray([sp.mass for sp in species], dtype=jnp.float64)
    charge = jnp.asarray([sp.charge for sp in species], dtype=jnp.float64)
    temp_scaling = jnp.asarray([sp.temp_scaling for sp in species], dtype=jnp.float64)
    prefac_bps = jnp.sqrt(2.0 * mass * temp_scaling) * float(config.normalization.rho_ref) / (charge * float(config.normalization.l_ref))
    prefac_orth = float(config.normalization.rho_ref) / (float(config.normalization.l_ref) * charge)
    prefac_par = 1.0 / jnp.sqrt(2.0 * mass * temp_scaling)
    prefac_flutter_xyz = jnp.where(static.with_em_flutter, jnp.sqrt(2.0 * temp_scaling / mass) * charge, 0.0)
    prefac_flutter_vp = jnp.where(
        static.with_em_flutter,
        float(config.normalization.rho_ref) / float(config.normalization.l_ref) / jnp.sqrt(2.0 * mass * temp_scaling),
        0.0,
    )
    prefac_bpar = jnp.where(static.with_bpar, temp_scaling, 0.0)

    cp = compute_points
    absB = absb[cp]
    curl = _point_array(mesh, "point_curl_normb_y")[cp]
    dabsBdx = _point_array(mesh, "point_dabsBdx")[cp]
    dabsBdy = _point_array(mesh, "point_dabsBdy")[cp]
    dabsBdz = _point_array(mesh, "point_dabsBdz")[cp]
    gyx = _point_array(mesh, "point_normb_R")[cp]
    gyz = _point_array(mesh, "point_normb_Z")[cp]
    inv_g = _point_array(mesh, "point_inv_g")[cp]
    dgyzdy_g = _point_array(mesh, "point_dgyzdy_over_g")[cp]
    dgyxdy_g = _point_array(mesh, "point_dgyxdy_over_g")[cp]
    dgyzdx_g = _point_array(mesh, "point_dgyzdx_over_g")[cp]
    dgyxdz_g = _point_array(mesh, "point_dgyxdz_over_g")[cp]

    vp = context.vp
    mu = context.mu
    return _full_rhs_finalize(
        distribution,
        f,
        phi,
        apar,
        bpar,
        dfdx,
        dfdz,
        dfdy,
        dfdvp,
        dphidx,
        dphidz,
        scalar_y["phi"],
        dadx,
        dadz,
        scalar_y["apar"],
        dbpdx,
        dbpdz,
        scalar_y["bpar"],
        dh2dx,
        dh2dz,
        scalar_y["h2"],
        h2,
        hyp_xz,
        hyp_y,
        hyp_vp,
        dif_xz,
        mesh,
        compute_points,
        prefac_arakawa,
        mass,
        charge,
        temp_scaling,
        prefac_bps,
        prefac_orth,
        prefac_par,
        prefac_flutter_xyz,
        prefac_flutter_vp,
        prefac_bpar,
        absB,
        curl,
        dabsBdx,
        dabsBdy,
        dabsBdz,
        gyx,
        gyz,
        inv_g,
        dgyzdy_g,
        dgyxdy_g,
        dgyzdx_g,
        dgyxdz_g,
        vp,
        mu,
        bool(static.with_bpar),
        str(static.advection_scheme).lower() in ("weno3", "weno3-vp", "weno3_vp", "weno3-full", "weno3_full"),
        str(static.advection_scheme).lower() in ("weno3-full", "weno3_full"),
        1.0 / prefac_cd_vp,
        1.0 / prefac_cd_xz,
        y_planes[0],
        y_planes[1],
        y_planes[3],
        y_planes[4],
        lengths[compute_rows],
    )


def _full_rhs_finalize(
    distribution: jax.Array,
    f: jax.Array,
    phi: jax.Array,
    apar: jax.Array,
    bpar: jax.Array,
    dfdx: jax.Array,
    dfdz: jax.Array,
    dfdy: jax.Array,
    dfdvp: jax.Array,
    dphidx: jax.Array,
    dphidz: jax.Array,
    dphidy: jax.Array,
    dadx: jax.Array,
    dadz: jax.Array,
    dady: jax.Array,
    dbpdx: jax.Array,
    dbpdz: jax.Array,
    dbpdy: jax.Array,
    dh2dx: jax.Array,
    dh2dz: jax.Array,
    dh2dy: jax.Array,
    h2: jax.Array,
    hyp_xz: jax.Array,
    hyp_y: jax.Array,
    hyp_vp: jax.Array,
    dif_xz: jax.Array,
    mesh: Any,
    compute_points: jax.Array,
    prefac_arakawa: float,
    mass: jax.Array,
    charge: jax.Array,
    temp_scaling: jax.Array,
    prefac_bps: jax.Array,
    prefac_orth: jax.Array,
    prefac_par: jax.Array,
    prefac_flutter_xyz: jax.Array,
    prefac_flutter_vp: jax.Array,
    prefac_bpar: jax.Array,
    absB: jax.Array,
    curl: jax.Array,
    dabsBdx: jax.Array,
    dabsBdy: jax.Array,
    dabsBdz: jax.Array,
    gyx: jax.Array,
    gyz: jax.Array,
    inv_g: jax.Array,
    dgyzdy_g: jax.Array,
    dgyxdy_g: jax.Array,
    dgyzdx_g: jax.Array,
    dgyxdz_g: jax.Array,
    vp: jax.Array,
    mu: jax.Array,
    include_bpar: bool,
    use_weno3_vp: bool,
    use_weno3_spatial: bool,
    dvp: float,
    dr: float,
    f_y_mm: jax.Array,
    f_y_m: jax.Array,
    f_y_p: jax.Array,
    f_y_pp: jax.Array,
    fieldline_lengths: jax.Array,
) -> jax.Array:
    s = (slice(None), None, None, None, None)
    kcp = (None, slice(None), slice(None), None, None)
    g = (None, None, slice(None), None, None)
    v = (None, None, None, slice(None), None)
    u = (None, None, None, None, slice(None))

    mass_b = mass[s]
    charge_b = charge[s]
    temp_b = temp_scaling[s]
    prefac_bps_b = prefac_bps[s]
    prefac_orth_b = prefac_orth[s]
    prefac_par_b = prefac_par[s]
    prefac_flutter_xyz_b = prefac_flutter_xyz[s]
    prefac_flutter_vp_b = prefac_flutter_vp[s]
    prefac_bpar_b = prefac_bpar[s]
    vp_b = vp[v]
    mu_b = mu[u]

    def scalar(value: jax.Array) -> jax.Array:
        return value[kcp]

    def geom(value: jax.Array) -> jax.Array:
        return value[g]

    def grad_hx() -> jax.Array:
        bpar_term = prefac_bpar_b * mu_b * scalar(dbpdx) if include_bpar else 0.0
        return temp_b * mu_b * geom(dabsBdx) + charge_b * scalar(dphidx) + mass_b * scalar(dh2dx) + bpar_term

    def grad_hy() -> jax.Array:
        bpar_term = prefac_bpar_b * mu_b * scalar(dbpdy) if include_bpar else 0.0
        return temp_b * mu_b * geom(dabsBdy) + charge_b * scalar(dphidy) + mass_b * scalar(dh2dy) + bpar_term

    def grad_hz() -> jax.Array:
        bpar_term = prefac_bpar_b * mu_b * scalar(dbpdz) if include_bpar else 0.0
        return temp_b * mu_b * geom(dabsBdz) + charge_b * scalar(dphidz) + mass_b * scalar(dh2dz) + bpar_term

    h2_full = h2

    def zeta_psi_at(di: int, dj: int) -> tuple[jax.Array, jax.Array]:
        ngb = _neighbor(mesh, di, dj)
        phi_c = jnp.take(jnp.take(phi, ngb, axis=1), compute_points, axis=1)
        apar_c = jnp.take(jnp.take(apar, ngb, axis=1), compute_points, axis=1)
        if include_bpar:
            bpar_c = jnp.take(jnp.take(bpar, ngb, axis=1), compute_points, axis=1)
            bpar_term = prefac_bpar_b * mu_b * scalar(bpar_c)
        else:
            bpar_term = 0.0
        h2_c = jnp.take(jnp.take(h2_full, ngb, axis=1), compute_points, axis=1)
        f_c = jnp.take(jnp.take(distribution, ngb, axis=2), compute_points, axis=2)
        zeta_c = (
            charge_b * scalar(phi_c)
            + bpar_term
            - prefac_flutter_xyz_b * vp_b * scalar(apar_c)
            + mass_b * scalar(h2_c)
        )
        return zeta_c, f_c

    z00, p00 = zeta_psi_at(-1, -1)
    z01, p01 = zeta_psi_at(-1, 0)
    z02, p02 = zeta_psi_at(-1, 1)
    z10, p10 = zeta_psi_at(0, -1)
    z11, p11 = zeta_psi_at(0, 0)
    z12, p12 = zeta_psi_at(0, 1)
    z20, p20 = zeta_psi_at(1, -1)
    z21, p21 = zeta_psi_at(1, 0)
    z22, p22 = zeta_psi_at(1, 1)

    grad_hx_eff = grad_hx() - prefac_flutter_xyz_b * vp_b * scalar(dadx)
    grad_hy_eff = grad_hy() - prefac_flutter_xyz_b * vp_b * scalar(dady)
    grad_hz_eff = grad_hz() - prefac_flutter_xyz_b * vp_b * scalar(dadz)

    pb_coef_x = -(mu_b * temp_b * geom(dabsBdz) - geom(gyz) * grad_hy_eff)
    pb_coef_z = -(-mu_b * temp_b * geom(dabsBdx) + geom(gyx) * grad_hy_eff)
    pb_coef_y = -(-geom(gyx) * grad_hz_eff + geom(gyz) * grad_hx_eff)

    bs_speed_x = 2.0 * temp_b * vp_b * prefac_orth_b * vp_b * (-geom(dgyzdy_g))
    bs_speed_y = -2.0 * prefac_par_b * vp_b * geom(absB)
    bs_speed_y = bs_speed_y + 2.0 * vp_b * prefac_orth_b * vp_b * (geom(dgyzdx_g) - geom(dgyxdz_g))
    bs_speed_y = temp_b * bs_speed_y
    bs_speed_z = 2.0 * temp_b * vp_b * prefac_orth_b * vp_b * geom(dgyxdy_g)

    if use_weno3_spatial:
        dzeta_dx = 0.5 / float(dr) * (z21 - z01)
        dzeta_dz = 0.5 / float(dr) * (z12 - z10)
        speed_x = prefac_orth_b * geom(inv_g) * (pb_coef_x - dzeta_dz) + bs_speed_x
        speed_z = prefac_orth_b * geom(inv_g) * (pb_coef_z + dzeta_dx) + bs_speed_z
        speed_y = prefac_orth_b * geom(inv_g) * pb_coef_y + bs_speed_y
        dfdx_adv = _weno3_rz_distribution_at_points(distribution, mesh, compute_points, 1, 0, speed_x, dr)
        dfdz_adv = _weno3_rz_distribution_at_points(distribution, mesh, compute_points, 0, 1, speed_z, dr)
        dy = 0.5 * (fieldline_lengths[:, 3] - fieldline_lengths[:, 1])
        dy = jnp.maximum(jnp.abs(dy), 1.0e-300)[None, None, :, None, None]
        dfdy_adv = _weno3_five_point_derivative(f_y_mm, f_y_m, f, f_y_p, f_y_pp, speed_y, dy)
        spatial_adv = speed_x * dfdx_adv + speed_y * dfdy_adv + speed_z * dfdz_adv
    else:
        pb = float(prefac_arakawa) * _arakawa_from_points(
            z00, z01, z02, z10, z11, z12, z20, z21, z22,
            p00, p01, p02, p10, p11, p12, p20, p21, p22,
        )
        pb = pb + pb_coef_x * dfdx + pb_coef_y * dfdy + pb_coef_z * dfdz
        bx_adv = pb * geom(inv_g) * prefac_orth_b
        bs_adv = bs_speed_x * dfdx + bs_speed_y * dfdy + bs_speed_z * dfdz
        spatial_adv = bx_adv + bs_adv

    vp_speed = prefac_par_b * geom(absB) * grad_hy()
    vp_speed = vp_speed - prefac_orth_b * vp_b * (
        -geom(dgyzdy_g) * grad_hx()
        + (geom(dgyzdx_g) - geom(dgyxdz_g)) * grad_hy()
        + geom(dgyxdy_g) * grad_hz()
    )
    vp_speed = vp_speed - prefac_flutter_vp_b * geom(inv_g) * (
        grad_hx() * (scalar(dadz) - geom(gyz) * scalar(dady))
        + grad_hz() * (geom(gyx) * scalar(dady) - scalar(dadx))
        + grad_hy() * (geom(gyz) * scalar(dadx) - geom(gyx) * scalar(dadz))
    )
    dfdvp_adv = jax.lax.cond(
        use_weno3_vp,
        lambda _: _weno3_vp_derivative(f, vp_speed, dvp),
        lambda _: dfdvp,
        operand=None,
    )
    vp_adv = vp_speed * dfdvp_adv

    bps = geom(absB) + prefac_bps_b * vp_b * geom(curl)
    rhs_compute = (spatial_adv + vp_adv) / jnp.maximum(bps, 1.0e-300) + hyp_xz + hyp_y + hyp_vp + dif_xz
    vp_mask = (jnp.arange(vp.shape[0]) >= 2) & (jnp.arange(vp.shape[0]) < vp.shape[0] - 2)
    rhs_compute = jnp.where(vp_mask[None, None, None, :, None], rhs_compute, 0.0)
    return jnp.zeros_like(distribution).at[:, :, compute_points, :, :].set(rhs_compute)


@jax.jit
def recompute_moments(distribution: jax.Array, mu_weights: jax.Array, vp_weights: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return low-order moments of an RHS distribution.

    The temperature slot is intentionally zero until the GENEX energy moment
    path is wired in. GENEX's static RHS operator updates only the distribution;
    density/temperature must be recomputed by the field/diagnostic moment
    operators, not by treating density as energy.
    """
    weights = vp_weights[None, None, None, :, None] * mu_weights[None, None, None, None, :]
    density = jnp.sum(distribution * weights, axis=(3, 4))
    temperature = jnp.zeros_like(density)
    return density, temperature


def compute_parallel_streaming_static_rhs(
    state: Any,
    context: Any,
    state_factory: type,
    *,
    vp_weights: jax.Array,
    mu_weights: jax.Array,
) -> Any:
    """Current implemented static RHS: field-line-mapped parallel streaming.

    This is not the complete GENEX static RHS. It is kept as an explicit
    fallback while the full GENEX geometry/restart payload is being added.
    """
    active_distribution = jnp.take(state.distribution, context.active_points, axis=2)
    forward = apply_mapping_to_planes(jnp.roll(active_distribution, shift=-1, axis=1), context.mapping)
    backward = apply_mapping_to_planes(jnp.roll(active_distribution, shift=1, axis=1), context.mapping)
    parallel_derivative = (forward - backward) / (2.0 * context.dphi)
    rhs_active = -context.vp[None, None, None, :, None] * parallel_derivative
    rhs_distribution = jnp.zeros_like(state.distribution).at[:, :, context.active_points, :, :].set(rhs_active)
    rhs_density, rhs_temperature = recompute_moments(rhs_distribution, mu_weights, vp_weights)
    return state_factory(
        distribution=rhs_distribution,
        density=rhs_density,
        temperature=rhs_temperature,
        electrostatic_potential=jnp.zeros_like(state.electrostatic_potential),
        parallel_vector_potential=jnp.zeros_like(state.parallel_vector_potential),
        parallel_magnetic_perturbation=jnp.zeros_like(state.parallel_magnetic_perturbation),
        parallel_electric_field=jnp.zeros_like(state.parallel_electric_field),
    )


def _jitted_full_rhs_kernel(init: Any, context: Any) -> Callable[..., tuple[jax.Array, jax.Array, jax.Array]]:
    """Return a cached JIT kernel for one restart/context static RHS shape."""

    key = (id(init), id(context))
    cached = _JITTED_FULL_RHS_CACHE.get(key)
    if cached is not None:
        return cached

    def kernel(
        distribution: jax.Array,
        electrostatic_potential: jax.Array,
        parallel_vector_potential: jax.Array,
        parallel_magnetic_perturbation: jax.Array,
        vp_weights: jax.Array,
        mu_weights: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        if not init.config.static_rhs.with_rhs:
            rhs_distribution = jnp.zeros_like(distribution)
        else:
            rhs_distribution = _compute_full_genex_static_rhs_arrays(
                distribution,
                electrostatic_potential,
                parallel_vector_potential,
                parallel_magnetic_perturbation,
                mesh=init.mesh,
                config=init.config,
                context=context,
            )
        rhs_density, rhs_temperature = recompute_moments(rhs_distribution, mu_weights, vp_weights)
        return rhs_distribution, rhs_density, rhs_temperature

    compiled = jax.jit(kernel)
    _JITTED_FULL_RHS_CACHE[key] = compiled
    return compiled


def compute_full_genex_static_rhs(*, init: Any, state: Any, context: Any, state_factory: type, vp_weights: jax.Array, mu_weights: jax.Array) -> Any:
    """Compute the GENEX non-spectral static Vlasov RHS."""
    check_full_static_rhs_ready(init, context).require()
    kernel = _jitted_full_rhs_kernel(init, context)
    rhs_distribution, rhs_density, rhs_temperature = kernel(
        state.distribution,
        state.electrostatic_potential,
        state.parallel_vector_potential,
        state.parallel_magnetic_perturbation,
        vp_weights,
        mu_weights,
    )
    return state_factory(
        distribution=rhs_distribution,
        density=rhs_density,
        temperature=rhs_temperature,
        electrostatic_potential=jnp.zeros_like(state.electrostatic_potential),
        parallel_vector_potential=jnp.zeros_like(state.parallel_vector_potential),
        parallel_magnetic_perturbation=jnp.zeros_like(state.parallel_magnetic_perturbation),
        parallel_electric_field=jnp.zeros_like(state.parallel_electric_field),
    )
