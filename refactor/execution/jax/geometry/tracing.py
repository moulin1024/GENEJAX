"""JAX-native numerical-equilibrium field tracing."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from refactor.geometry.parallax_bspline import ParallaxBSpline2D, _dbvalu_jax
from refactor.geometry.parallax_geometry import NumericalEquilibriumReference, TWO_PI


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class JaxNumericalEquilibrium:
    """JAX-side subset of a PARALLAX numerical equilibrium."""

    tx: Any
    ty: Any
    bcoef: Any
    order_x: int
    order_y: int
    nx: int
    ny: int
    r0: Any
    z0: Any
    axis_btor: Any
    psi_axis: Any
    psi_separatrix: Any
    psi_dump_norm_fac: Any
    poloidal_field_factor: Any
    spline_r_min: Any
    spline_r_max: Any
    spline_z_min: Any
    spline_z_max: Any

    def tree_flatten(self):
        children = (
            self.tx,
            self.ty,
            self.bcoef,
            self.r0,
            self.z0,
            self.axis_btor,
            self.psi_axis,
            self.psi_separatrix,
            self.psi_dump_norm_fac,
            self.poloidal_field_factor,
            self.spline_r_min,
            self.spline_r_max,
            self.spline_z_min,
            self.spline_z_max,
        )
        aux_data = (self.order_x, self.order_y, self.nx, self.ny)
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        order_x, order_y, nx, ny = aux_data
        (
            tx,
            ty,
            bcoef,
            r0,
            z0,
            axis_btor,
            psi_axis,
            psi_separatrix,
            psi_dump_norm_fac,
            poloidal_field_factor,
            spline_r_min,
            spline_r_max,
            spline_z_min,
            spline_z_max,
        ) = children
        return cls(
            tx=tx,
            ty=ty,
            bcoef=bcoef,
            order_x=order_x,
            order_y=order_y,
            nx=nx,
            ny=ny,
            r0=r0,
            z0=z0,
            axis_btor=axis_btor,
            psi_axis=psi_axis,
            psi_separatrix=psi_separatrix,
            psi_dump_norm_fac=psi_dump_norm_fac,
            poloidal_field_factor=poloidal_field_factor,
            spline_r_min=spline_r_min,
            spline_r_max=spline_r_max,
            spline_z_min=spline_z_min,
            spline_z_max=spline_z_max,
        )


def equilibrium_to_jax(reference: NumericalEquilibriumReference) -> JaxNumericalEquilibrium:
    """Move the spline-backed equilibrium fields needed for tracing to JAX."""

    if not isinstance(reference.psi_spline, ParallaxBSpline2D):
        raise TypeError("JAX geometry initialization requires spline_backend='parallax-jax'")
    spline = reference.psi_spline
    return JaxNumericalEquilibrium(
        tx=spline._tx_jax,
        ty=spline._ty_jax,
        bcoef=spline._bcoef_jax,
        order_x=int(spline.order_x),
        order_y=int(spline.order_y),
        nx=int(spline.x.size),
        ny=int(spline.y.size),
        r0=jnp.asarray(reference.r0, dtype=jnp.float64),
        z0=jnp.asarray(reference.z0, dtype=jnp.float64),
        axis_btor=jnp.asarray(reference.axis_btor, dtype=jnp.float64),
        psi_axis=jnp.asarray(reference.psi_axis, dtype=jnp.float64),
        psi_separatrix=jnp.asarray(reference.psi_separatrix, dtype=jnp.float64),
        psi_dump_norm_fac=jnp.asarray(reference.psi_dump_norm_fac, dtype=jnp.float64),
        poloidal_field_factor=jnp.asarray(reference.poloidal_field_factor, dtype=jnp.float64),
        spline_r_min=jnp.asarray(reference.spline_r_min, dtype=jnp.float64),
        spline_r_max=jnp.asarray(reference.spline_r_max, dtype=jnp.float64),
        spline_z_min=jnp.asarray(reference.spline_z_min, dtype=jnp.float64),
        spline_z_max=jnp.asarray(reference.spline_z_max, dtype=jnp.float64),
    )


def evaluate_components_jax(eq: JaxNumericalEquilibrium, r, z) -> dict[str, Any]:
    """Evaluate B-field components with PARALLAX normalization."""

    r = jnp.asarray(r, dtype=jnp.float64)
    z = jnp.asarray(z, dtype=jnp.float64)
    psi = _spline_eval_jax(eq, r, z, dx=0, dy=0)
    psi_r = _spline_eval_jax(eq, r, z, dx=1, dy=0)
    psi_z = _spline_eval_jax(eq, r, z, dx=0, dy=1)

    denom = TWO_PI * r * eq.r0 * eq.r0 * eq.axis_btor
    edge_dist = jnp.minimum(
        jnp.minimum(r - eq.spline_r_min, eq.spline_r_max - r),
        jnp.minimum(z - eq.spline_z_min, eq.spline_z_max - z),
    )
    edge_factor = 1.0 - _parallax_step_hermite_jax(edge_dist / 20.0)
    b_r = -eq.poloidal_field_factor * psi_z / denom * edge_factor
    b_z = eq.poloidal_field_factor * psi_r / denom * edge_factor
    b_tor = 1.0 / r
    abs_b = jnp.sqrt(b_r * b_r + b_z * b_z + b_tor * b_tor)
    return {"psi_raw": psi, "b_r": b_r, "b_z": b_z, "b_tor": b_tor, "absB": abs_b}


def evaluate_fields_jax(eq: JaxNumericalEquilibrium, r, z) -> dict[str, Any]:
    """Evaluate magnetic fields sampled on a mesh plane."""

    components = evaluate_components_jax(eq, r, z)
    psi = components["psi_raw"]
    b_r = components["b_r"]
    b_z = components["b_z"]
    b_tor = components["b_tor"]
    abs_b = components["absB"]
    rho_squared = (psi - eq.psi_axis) / (eq.psi_separatrix - eq.psi_axis)
    rho = jnp.sqrt(jnp.maximum(rho_squared, 0.0))
    return {
        "psi": psi / eq.psi_dump_norm_fac,
        "psi_raw": psi,
        "rho": rho,
        "theta": jnp.arctan2(z - eq.z0, r - 1.0),
        "absB": abs_b,
        "normb_R": b_r / abs_b,
        "normb_Z": b_z / abs_b,
        "normb_tor": b_tor / abs_b,
        "jacobian": r,
    }


@partial(jax.jit, static_argnames=("substeps",))
def rk4_trace_jax(eq: JaxNumericalEquilibrium, r0, z0, dphi, substeps: int):
    """Fixed-step field-line RK4 tracing over a batch of R/Z points."""

    r = jnp.asarray(r0, dtype=jnp.float64)
    z = jnp.asarray(z0, dtype=jnp.float64)
    h = jnp.asarray(dphi, dtype=jnp.float64) / jnp.asarray(substeps, dtype=jnp.float64)
    length = jnp.zeros_like(r)

    def rhs(r_eval, z_eval):
        fields = evaluate_components_jax(eq, r_eval, z_eval)
        b_r = fields["b_r"]
        b_z = fields["b_z"]
        b_tor = fields["b_tor"]
        jac = r_eval
        dr = b_r / b_tor * jac
        dz = b_z / b_tor * jac
        ds = jnp.sqrt((b_r / b_tor) ** 2 + (b_z / b_tor) ** 2 + 1.0) * jac
        return dr, dz, ds

    def body(carry, _):
        r_i, z_i, s_i = carry
        k1_r, k1_z, k1_s = rhs(r_i, z_i)
        k2_r, k2_z, k2_s = rhs(r_i + 0.5 * h * k1_r, z_i + 0.5 * h * k1_z)
        k3_r, k3_z, k3_s = rhs(r_i + 0.5 * h * k2_r, z_i + 0.5 * h * k2_z)
        k4_r, k4_z, k4_s = rhs(r_i + h * k3_r, z_i + h * k3_z)
        r_next = r_i + h / 6.0 * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
        z_next = z_i + h / 6.0 * (k1_z + 2.0 * k2_z + 2.0 * k3_z + k4_z)
        s_next = s_i + h / 6.0 * (k1_s + 2.0 * k2_s + 2.0 * k3_s + k4_s)
        return (r_next, z_next, s_next), None

    (r_out, z_out, s_out), _ = jax.lax.scan(body, (r, z, length), jnp.arange(int(substeps)))
    return {"r": r_out, "z": z_out, "phi": jnp.full_like(r_out, dphi), "arclength": jnp.abs(s_out)}


def evaluate_derived_geometry_jax(eq: JaxNumericalEquilibrium, r, z) -> dict[str, Any]:
    """Evaluate derived geometric factors, including y-derivatives by tracing."""

    h = jnp.asarray(1.0e-5, dtype=jnp.float64)
    delta_phi = jnp.asarray(TWO_PI * 1.0e-6, dtype=jnp.float64)
    r = jnp.asarray(r, dtype=jnp.float64)
    z = jnp.asarray(z, dtype=jnp.float64)

    normb_r, normb_tor, normb_z = _norm_b_cartesian_jax(eq, r, jnp.zeros_like(r), z)
    g = jnp.abs(normb_tor)

    _, _, b_plus = _norm_b_cartesian_jax(eq, r + h, jnp.zeros_like(r), z)
    _, _, b_minus = _norm_b_cartesian_jax(eq, r - h, jnp.zeros_like(r), z)
    dgyzdx = (b_plus - b_minus) / (2.0 * h)

    b_plus, _, _ = _norm_b_cartesian_jax(eq, r, jnp.zeros_like(r), z + h)
    b_minus, _, _ = _norm_b_cartesian_jax(eq, r, jnp.zeros_like(r), z - h)
    dgyxdz = (b_plus - b_minus) / (2.0 * h)

    dabs_bdx = (evaluate_components_jax(eq, r + h, z)["absB"] - evaluate_components_jax(eq, r - h, z)["absB"]) / (2.0 * h)
    dabs_bdz = (evaluate_components_jax(eq, r, z + h)["absB"] - evaluate_components_jax(eq, r, z - h)["absB"]) / (2.0 * h)

    plus = rk4_trace_jax(eq, r, z, delta_phi, 1)
    minus = rk4_trace_jax(eq, r, z, -delta_phi, 1)
    xc_plus = plus["r"] * jnp.cos(delta_phi)
    yc_plus = plus["r"] * jnp.sin(delta_phi)
    xc_minus = minus["r"] * jnp.cos(-delta_phi)
    yc_minus = minus["r"] * jnp.sin(-delta_phi)
    denom = plus["arclength"] + minus["arclength"]

    b_plus_x, _, b_plus_z = _norm_b_cartesian_jax(eq, xc_plus, yc_plus, plus["z"])
    b_minus_x, _, b_minus_z = _norm_b_cartesian_jax(eq, xc_minus, yc_minus, minus["z"])
    dgyzdy = (b_plus_z - b_minus_z) / denom
    dgyxdy = (b_plus_x - b_minus_x) / denom
    dabs_bdy = (evaluate_components_jax(eq, plus["r"], plus["z"])["absB"] - evaluate_components_jax(eq, minus["r"], minus["z"])["absB"]) / denom

    return {
        "inv_g": 1.0 / g,
        "dgyxdy_over_g": dgyxdy / g,
        "dgyzdy_over_g": dgyzdy / g,
        "dgyxdz_over_g": dgyxdz / g,
        "dgyzdx_over_g": dgyzdx / g,
        "dabsBdx": dabs_bdx,
        "dabsBdz": dabs_bdz,
        "dabsBdy": dabs_bdy,
        "curl_normb_y": (dgyzdy * normb_r - dgyxdy * normb_z + (dgyxdz - dgyzdx)) / g,
    }


def _spline_eval_jax(eq: JaxNumericalEquilibrium, x, y, *, dx: int, dy: int):
    x_b, y_b = jnp.broadcast_arrays(x, y)
    flat_x = jnp.ravel(x_b)
    flat_y = jnp.ravel(y_b)

    def point_eval(xp, yp):
        ny = eq.bcoef.shape[1]
        left0 = jnp.searchsorted(eq.ty[: ny + 1], yp, side="right") - 1
        left0 = jnp.clip(left0, eq.order_y - 1, ny - 1)
        first_col = left0 - eq.order_y + 1

        def col_body(offset):
            col = first_col + offset
            coeff_col = eq.bcoef[:, col]
            return _dbvalu_jax(eq.tx, coeff_col, eq.order_x, dx, xp)

        wx = jnp.stack([col_body(i) for i in range(eq.order_y)])
        local_ty = jax.lax.dynamic_slice(eq.ty, (first_col,), (2 * eq.order_y,))
        return _dbvalu_jax(local_ty, wx, eq.order_y, dy, yp)

    values = jax.vmap(point_eval)(flat_x, flat_y)
    return jnp.reshape(values, x_b.shape)


def _norm_b_cartesian_jax(eq: JaxNumericalEquilibrium, xc, yc, zc):
    r = jnp.sqrt(xc * xc + yc * yc)
    fields = evaluate_components_jax(eq, r, zc)
    abs_b = fields["absB"]
    bxc = (xc * fields["b_r"] - yc * fields["b_tor"]) / (r * abs_b)
    byc = (yc * fields["b_r"] + xc * fields["b_tor"]) / (r * abs_b)
    bzc = fields["b_z"] / abs_b
    return bxc, byc, bzc


def _parallax_step_hermite_jax(xn):
    return jnp.where(
        xn <= 0.0,
        0.0,
        jnp.where(xn >= 1.0, 1.0, xn**3 * (10.0 - 15.0 * xn + 6.0 * xn * xn)),
    )


def to_numpy_dict(values: dict[str, Any]) -> dict[str, np.ndarray]:
    """Synchronize a JAX dictionary to NumPy arrays at the initialization boundary."""

    return {name: np.asarray(value, dtype=np.float64) for name, value in values.items()}
