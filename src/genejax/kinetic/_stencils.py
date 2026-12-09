"""Low-level JAX stencils used by the static Vlasov kernels.

Pure array-in/array-out functions: 4th-order centered differences in (x, z, vp),
plane-mapping y-stencils, the Arakawa Poisson bracket, and hyperdiffusion terms.
"""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp
from jax.custom_batching import sequential_vmap

_MAP_BATCH_ROWS = int(os.environ.get("GENEJAX_MAP_BATCH_ROWS", "128"))
if not 1 <= _MAP_BATCH_ROWS <= 4096:
    raise ValueError("GENEJAX_MAP_BATCH_ROWS must be between 1 and 4096")
_FUSE_Y_MAPS = os.environ.get("GENEJAX_FUSE_Y_MAPS", "0") == "1"
_MAP_BACKEND = os.environ.get("GENEJAX_MAP_BACKEND", "tile")
_PARALLEL_STENCIL = os.environ.get("GENEJAX_PARALLEL_STENCIL", "native")
if _MAP_BACKEND not in {"tile", "csr"}:
    raise ValueError("GENEJAX_MAP_BACKEND must be tile or csr")


def take_at(values, indices):
    return values[indices]


def xz_first_derivatives(values, neighbor, prefac):
    arr = values
    d_dx = prefac * (
        -take_at(arr, neighbor[(2, 0)]) / 12.0
        + 2.0 * take_at(arr, neighbor[(1, 0)]) / 3.0
        - 2.0 * take_at(arr, neighbor[(-1, 0)]) / 3.0
        + take_at(arr, neighbor[(-2, 0)]) / 12.0
    )
    d_dz = prefac * (
        -take_at(arr, neighbor[(0, 2)]) / 12.0
        + 2.0 * take_at(arr, neighbor[(0, 1)]) / 3.0
        - 2.0 * take_at(arr, neighbor[(0, -1)]) / 3.0
        + take_at(arr, neighbor[(0, -2)]) / 12.0
    )
    return d_dx, d_dz


def xz_second_order_derivatives(values, neighbor, prefac):
    arr = values
    d_dx = 0.5 * prefac * (take_at(arr, neighbor[(1, 0)]) - take_at(arr, neighbor[(-1, 0)]))
    d_dz = 0.5 * prefac * (take_at(arr, neighbor[(0, 1)]) - take_at(arr, neighbor[(0, -1)]))
    return d_dx, d_dz


def xz_distribution_stencils(
    values,
    neighbor,
    prefac_cd_xz,
    prefac_hyp_xz,
    prefac_buffer,
    *,
    with_hyp_xz: bool,
    with_buffer_diffusion: bool,
):

    f = values
    f_xm2 = take_at(f, neighbor[(-2, 0)])
    f_xm1 = take_at(f, neighbor[(-1, 0)])
    f_xp1 = take_at(f, neighbor[(1, 0)])
    f_xp2 = take_at(f, neighbor[(2, 0)])
    f_zm2 = take_at(f, neighbor[(0, -2)])
    f_zm1 = take_at(f, neighbor[(0, -1)])
    f_zp1 = take_at(f, neighbor[(0, 1)])
    f_zp2 = take_at(f, neighbor[(0, 2)])
    d_dx = prefac_cd_xz * (
        -f_xp2 / 12.0 + 2.0 * f_xp1 / 3.0 - 2.0 * f_xm1 / 3.0 + f_xm2 / 12.0
    )
    d_dz = prefac_cd_xz * (
        -f_zp2 / 12.0 + 2.0 * f_zp1 / 3.0 - 2.0 * f_zm1 / 3.0 + f_zm2 / 12.0
    )
    if with_hyp_xz:
        hyp_x = (
            f_xm2
            - 8.0 * f_xm1
            + 2.0 * take_at(f, neighbor[(-1, 1)])
            + 20.0 * f
            + 2.0 * take_at(f, neighbor[(1, -1)])
            - 8.0 * f_xp1
            + f_xp2
        )
        hyp_z = (
            f_zm2
            - 8.0 * f_zm1
            + 2.0 * take_at(f, neighbor[(-1, -1)])
            + 2.0 * take_at(f, neighbor[(1, 1)])
            - 8.0 * f_zp1
            + f_zp2
        )
        hyp_xz = -prefac_hyp_xz * (hyp_x + hyp_z)
    else:
        hyp_xz = jnp.zeros_like(f)
    if with_buffer_diffusion:
        dif_xz = prefac_buffer * (f_xm1 + f_xp1 + f_zm1 + f_zp1 - 4.0 * f)
    else:
        dif_xz = jnp.zeros_like(f)
    return d_dx, d_dz, hyp_xz, dif_xz


def xz_distribution_stencils_and_arakawa(
    zeta_base,
    values,
    neighbor,
    prefac_cd_xz,
    prefac_hyp_xz,
    prefac_buffer,
    *,
    with_hyp_xz: bool,
    with_buffer_diffusion: bool,
):

    f = values
    f_xm2 = take_at(f, neighbor[(-2, 0)])
    f_xm1 = take_at(f, neighbor[(-1, 0)])
    f_xp1 = take_at(f, neighbor[(1, 0)])
    f_xp2 = take_at(f, neighbor[(2, 0)])
    f_zm2 = take_at(f, neighbor[(0, -2)])
    f_zm1 = take_at(f, neighbor[(0, -1)])
    f_zp1 = take_at(f, neighbor[(0, 1)])
    f_zp2 = take_at(f, neighbor[(0, 2)])
    f_m1m1 = take_at(f, neighbor[(-1, -1)])
    f_m1p1 = take_at(f, neighbor[(-1, 1)])
    f_p1m1 = take_at(f, neighbor[(1, -1)])
    f_p1p1 = take_at(f, neighbor[(1, 1)])

    d_dx = prefac_cd_xz * (
        -f_xp2 / 12.0 + 2.0 * f_xp1 / 3.0 - 2.0 * f_xm1 / 3.0 + f_xm2 / 12.0
    )
    d_dz = prefac_cd_xz * (
        -f_zp2 / 12.0 + 2.0 * f_zp1 / 3.0 - 2.0 * f_zm1 / 3.0 + f_zm2 / 12.0
    )
    if with_hyp_xz:
        hyp_x = f_xm2 - 8.0 * f_xm1 + 2.0 * f_m1p1 + 20.0 * f + 2.0 * f_p1m1 - 8.0 * f_xp1 + f_xp2
        hyp_z = f_zm2 - 8.0 * f_zm1 + 2.0 * f_m1m1 + 2.0 * f_p1p1 - 8.0 * f_zp1 + f_zp2
        hyp_xz = -prefac_hyp_xz * (hyp_x + hyp_z)
    else:
        hyp_xz = jnp.zeros_like(f)
    if with_buffer_diffusion:
        dif_xz = prefac_buffer * (f_xm1 + f_xp1 + f_zm1 + f_zp1 - 4.0 * f)
    else:
        dif_xz = jnp.zeros_like(f)

    z_xm1 = take_at(zeta_base, neighbor[(-1, 0)])
    z_xp1 = take_at(zeta_base, neighbor[(1, 0)])
    z_zm1 = take_at(zeta_base, neighbor[(0, -1)])
    z_zp1 = take_at(zeta_base, neighbor[(0, 1)])
    z_m1m1 = take_at(zeta_base, neighbor[(-1, -1)])
    z_m1p1 = take_at(zeta_base, neighbor[(-1, 1)])
    z_p1m1 = take_at(zeta_base, neighbor[(1, -1)])
    z_p1p1 = take_at(zeta_base, neighbor[(1, 1)])
    jplusplus = (z_xp1 - z_xm1) * (f_zp1 - f_zm1) - (z_zp1 - z_zm1) * (f_xp1 - f_xm1)
    jpluscross = (
        z_xp1 * (f_p1p1 - f_p1m1)
        - z_xm1 * (f_m1p1 - f_m1m1)
        - z_zp1 * (f_p1p1 - f_m1p1)
        + z_zm1 * (f_p1m1 - f_m1m1)
    )
    jcrossplus = (
        z_p1p1 * (f_zp1 - f_xp1)
        - z_m1m1 * (f_xm1 - f_zm1)
        - z_m1p1 * (f_zp1 - f_xm1)
        + z_p1m1 * (f_xp1 - f_zm1)
    )
    return jplusplus + jpluscross + jcrossplus, d_dx, d_dz, hyp_xz, dif_xz


def vp_terms_all(distribution, prefac_cd_vp, prefac_hyp_vp, *, with_hyp_vp: bool, halos=None):

    from genejax.math_ops.stencils import vp_shift_with_halos
    if halos is None:
        zero = jnp.zeros_like(distribution[..., :2, :])
        halos = zero, zero
    right1, right2, left1, left2 = (vp_shift_with_halos(distribution, halos, offset)
                                  for offset in (1, 2, -1, -2))
    dfdvp = prefac_cd_vp * (
        -right2 / 12.0
        + 2.0 * right1 / 3.0
        - 2.0 * left1 / 3.0
        + left2 / 12.0
    )
    if with_hyp_vp:
        hyp_vp = -prefac_hyp_vp * (
            left2
            - 4.0 * left1
            + 6.0 * distribution
            - 4.0 * right1
            + right2
        )
    else:
        hyp_vp = jnp.zeros_like(distribution)
    return dfdvp, hyp_vp


def vp_terms_mu(distribution_mu, prefac_cd_vp, prefac_hyp_vp, *, with_hyp_vp: bool):

    zero1 = jnp.zeros_like(distribution_mu[..., :1])
    zero2 = jnp.zeros_like(distribution_mu[..., :2])
    right1 = jnp.concatenate((distribution_mu[..., 1:], zero1), axis=-1)
    right2 = jnp.concatenate((distribution_mu[..., 2:], zero2), axis=-1)
    left1 = jnp.concatenate((zero1, distribution_mu[..., :-1]), axis=-1)
    left2 = jnp.concatenate((zero2, distribution_mu[..., :-2]), axis=-1)
    dfdvp = prefac_cd_vp * (
        -right2 / 12.0
        + 2.0 * right1 / 3.0
        - 2.0 * left1 / 3.0
        + left2 / 12.0
    )
    if with_hyp_vp:
        hyp_vp = -prefac_hyp_vp * (
            left2
            - 4.0 * left1
            + 6.0 * distribution_mu
            - 4.0 * right1
            + right2
        )
    else:
        hyp_vp = jnp.zeros_like(distribution_mu)
    return dfdvp, hyp_vp


def arakawa(zeta_base, psi_base, neighbor):
    z = {(ox, oz): take_at(zeta_base, neighbor[(ox, oz)]) for oz in (-1, 0, 1) for ox in (-1, 0, 1)}
    p = {(ox, oz): take_at(psi_base, neighbor[(ox, oz)]) for oz in (-1, 0, 1) for ox in (-1, 0, 1)}
    jplusplus = (z[(1, 0)] - z[(-1, 0)]) * (p[(0, 1)] - p[(0, -1)]) - (
        z[(0, 1)] - z[(0, -1)]
    ) * (p[(1, 0)] - p[(-1, 0)])
    jpluscross = (
        z[(1, 0)] * (p[(1, 1)] - p[(1, -1)])
        - z[(-1, 0)] * (p[(-1, 1)] - p[(-1, -1)])
        - z[(0, 1)] * (p[(1, 1)] - p[(-1, 1)])
        + z[(0, -1)] * (p[(1, -1)] - p[(-1, -1)])
    )
    jcrossplus = (
        z[(1, 1)] * (p[(0, 1)] - p[(1, 0)])
        - z[(-1, -1)] * (p[(-1, 0)] - p[(0, -1)])
        - z[(-1, 1)] * (p[(0, 1)] - p[(-1, 0)])
        + z[(1, -1)] * (p[(1, 0)] - p[(0, -1)])
    )
    return jplusplus + jpluscross + jcrossplus


def y_stencils(values, maps):
    return {
        "mm": padded_map_apply(values, maps["mm"]),
        "m": padded_map_apply(values, maps["m"]),
        "p": padded_map_apply(values, maps["p"]),
        "pp": padded_map_apply(values, maps["pp"]),
    }


def y_stencils_toroidal(values, maps, phi_index):
    n_phi = values.shape[0]
    return {
        "mm": padded_map_apply(values[(phi_index - 2) % n_phi], maps["mm"]),
        "m": padded_map_apply(values[(phi_index - 1) % n_phi], maps["m"]),
        "p": padded_map_apply(values[(phi_index + 1) % n_phi], maps["p"]),
        "pp": padded_map_apply(values[(phi_index + 2) % n_phi], maps["pp"]),
    }


def padded_map_apply(values, padded_map):
    if _MAP_BACKEND == "csr" and values.ndim > 1 and "csr_data" in padded_map:
        return _csr_map_apply(values, padded_map["csr_data"],
                              padded_map["csr_indices"], padded_map["csr_indptr"])
    # Large distribution gathers expand by the interpolation stencil width.
    # Bound the expansion in mesh rows while retaining the same reduction.
    # Configurable at process startup for memory/launch-overhead tradeoffs.
    indices = padded_map["indices"]
    weights = padded_map["data"]
    if values.ndim > 1 and values.size * indices.shape[1] > 1_000_000:
        def apply_row(item):
            row_indices, row_weights = item
            gathered = values[row_indices]
            return jnp.sum(row_weights.reshape((-1,) + (1,) * (values.ndim - 1)) * gathered, axis=0)
        return jax.lax.map(apply_row, (indices, weights), batch_size=_MAP_BATCH_ROWS)
    gathered = values[padded_map["indices"]]
    weights = padded_map["data"]
    weight_shape = weights.shape + (1,) * (gathered.ndim - weights.ndim)
    return jnp.sum(weights.reshape(weight_shape) * gathered, axis=1)


@sequential_vmap
def _csr_map_apply(values, data, indices, indptr):
    """FP64 sparse map times batched velocity columns; no padded expansion.

    CSR has no native vmap rule in JAX 0.4.34. Preserve bounded independent
    batches with sequential_vmap; the production owned-tile path already
    sequences phi/species and keeps all local velocity columns together.
    """
    from jax.experimental.sparse import CSR, csr_matmat
    matrix = CSR((data, indices, indptr), shape=(values.shape[0], values.shape[0]))
    return csr_matmat(matrix, values.reshape(values.shape[0], -1)).reshape(values.shape)


def y_first_hyper(center, maps, prefac, *, with_hyp_y: bool):
    if _PARALLEL_STENCIL == "skew":
        raise NotImplementedError("the skew parallel stencil needs the toroidal stencil path")

    p = y_prefac_for(center, prefac)
    if center.ndim == 1:
        out_shape = center.shape
    else:
        out_shape = center.shape
    dfdy = p["cd_o"] * center
    hyp_y = p["hyp_o"] * center if with_hyp_y else jnp.zeros(out_shape, dtype=center.dtype)
    for name, cd_key, hyp_key in (
        ("mm", "cd_mm", "hyp_mm"),
        ("m", "cd_m", "hyp_m"),
        ("p", "cd_p", "hyp_p"),
        ("pp", "cd_pp", "hyp_pp"),
    ):
        mapped = padded_map_apply(center, maps[name])
        dfdy = dfdy + p[cd_key] * mapped
        if with_hyp_y:
            hyp_y = hyp_y + p[hyp_key] * mapped
    return dfdy, -hyp_y


def y_first_hyper_toroidal(center, values, maps, prefac, phi_index, *, with_hyp_y: bool):

    if _FUSE_Y_MAPS and _MAP_BACKEND == "tile" and center.ndim > 1 and not isinstance(values, tuple):
        if _PARALLEL_STENCIL == "skew":
            raise NotImplementedError("the skew parallel stencil is not available with GENEJAX_FUSE_Y_MAPS=1")
        return _tiled_y_first_hyper(center, values, maps, prefac, phi_index,
                                    with_hyp_y=with_hyp_y)
    p = y_prefac_for(center, prefac)
    n_phi = len(values) if isinstance(values, tuple) else values.shape[0]
    if _PARALLEL_STENCIL == "skew":
        dfdy, hyp_y = _y_first_hyper_toroidal_native(center, values, maps, p, phi_index, n_phi,
                                                     with_hyp_y=with_hyp_y)
        return _skew_parallel_derivative(center, values, maps, p, phi_index, n_phi, dfdy), hyp_y
    return _y_first_hyper_toroidal_native(center, values, maps, p, phi_index, n_phi,
                                          with_hyp_y=with_hyp_y)


def _plane(values, phi_index, n_phi, offset):
    return values[2 + offset] if isinstance(values, tuple) else values[(phi_index + offset) % n_phi]


def _skew_parallel_derivative(center, values, maps, p, phi_index, n_phi, dfdy):
    """D_s f = (D f - W^{-1} D^T W f)/2 for the field-line stencil D.

    The transpose of the block D_{q,q+o} = diag(c_o) M_o couples plane p to plane q = p - o
    through M_o^T diag(c_o W); the centre coefficient cancels.
    """
    transposed = jnp.zeros_like(center)
    for offset, name in ((-2, "mm"), (-1, "m"), (1, "p"), (2, "pp")):
        source = _plane(values, phi_index, n_phi, -offset) * p["skw_pre_" + name]
        transposed = transposed + padded_map_apply(source, maps[name + "T"])
    return 0.5 * (dfdy - p["cd_o"] * center - p["skw_post"] * transposed)


def skew_parallel_derivative(center, values, maps, prefac, phi_index, dfdy):
    """Skew-symmetrize a native field-line derivative ``dfdy`` of ``center`` (plane ``phi_index``)."""
    n_phi = len(values) if isinstance(values, tuple) else values.shape[0]
    return _skew_parallel_derivative(center, values, maps, y_prefac_for(center, prefac),
                                     phi_index, n_phi, dfdy)


def _y_first_hyper_toroidal_native(center, values, maps, p, phi_index, n_phi, *, with_hyp_y):
    dfdy = p["cd_o"] * center
    if not with_hyp_y:
        for offset, map_name, cd_key in (
            (-2, "mm", "cd_mm"),
            (-1, "m", "cd_m"),
            (1, "p", "cd_p"),
            (2, "pp", "cd_pp"),
        ):
            values_plane = values[2 + offset] if isinstance(values, tuple) else values[(phi_index + offset) % n_phi]
            mapped = padded_map_apply(values_plane, maps[map_name])
            dfdy = dfdy + p[cd_key] * mapped
        return dfdy, jnp.zeros_like(center)

    hyp_y = p["hyp_o"] * center
    for offset, map_name, cd_key, hyp_key in (
        (-2, "mm", "cd_mm", "hyp_mm"),
        (-1, "m", "cd_m", "hyp_m"),
        (1, "p", "cd_p", "hyp_p"),
        (2, "pp", "cd_pp", "hyp_pp"),
    ):
        values_plane = values[2 + offset] if isinstance(values, tuple) else values[(phi_index + offset) % n_phi]
        mapped = padded_map_apply(values_plane, maps[map_name])
        dfdy = dfdy + p[cd_key] * mapped
        hyp_y = hyp_y + p[hyp_key] * mapped
    return dfdy, -hyp_y


def _tiled_y_first_hyper(center, values, maps, prefac, phi_index, *, with_hyp_y):
    """Accumulate four mapped neighbours inside one bounded mesh-row tile.

    Keep the original neighbour and interpolation reduction order. Only the
    derivative and hyperdiffusion outputs survive the tile, not four full
    mapped distribution planes. The velocity axes remain batched.
    """
    names = ("mm", "m", "p", "pp")
    planes = tuple(values[(phi_index + offset) % values.shape[0]]
                   for offset in (-2, -1, 1, 2))
    row_maps = tuple((maps[name]["indices"], maps[name]["data"]) for name in names)
    def row(item):
        center_row, coefficients, entries = item
        derivative = coefficients["cd_o"] * center_row
        hyper = coefficients["hyp_o"] * center_row if with_hyp_y else jnp.zeros_like(center_row)
        for name, plane, (indices, weights) in zip(names, planes, entries, strict=True):
            mapped = jnp.sum(weights.reshape((-1,) + (1,) * (center.ndim - 1))
                             * plane[indices], axis=0)
            derivative = derivative + coefficients["cd_" + name] * mapped
            if with_hyp_y:
                hyper = hyper + coefficients["hyp_" + name] * mapped
        return derivative, -hyper
    return jax.lax.map(row, (center, prefac, row_maps), batch_size=_MAP_BATCH_ROWS)


def y_prefac_for(values, prefac):
    if values.ndim == 1:
        return prefac
    trailing_shape = (1,) * (values.ndim - 1)
    return {key: value.reshape(value.shape + trailing_shape) for key, value in prefac.items()}


def y_first(center, mapped, prefac):
    p = y_prefac_for(center, prefac)
    return (
        p["cd_mm"] * mapped["mm"]
        + p["cd_m"] * mapped["m"]
        + p["cd_o"] * center
        + p["cd_p"] * mapped["p"]
        + p["cd_pp"] * mapped["pp"]
    )


def y_hyper(center, mapped, prefac):
    p = y_prefac_for(center, prefac)
    return -(
        p["hyp_mm"] * mapped["mm"]
        + p["hyp_m"] * mapped["m"]
        + p["hyp_o"] * center
        + p["hyp_p"] * mapped["p"]
        + p["hyp_pp"] * mapped["pp"]
    )
