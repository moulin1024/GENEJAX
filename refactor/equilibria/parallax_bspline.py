"""JAX evaluator compatible with PARALLAX bspline-fortran 2D splines.

PARALLAX initializes numerical-equilibrium splines with Jacob Williams'
``bspline-fortran`` package.  The important audit details are:

* ``spline_order`` is B-spline order, not polynomial degree.
* auto knots use ``dbknot`` not-a-knot placement.
* evaluation follows ``db2val``/``dbvalu`` and returns zero outside range.

The coefficient solve is performed once with NumPy.  Point evaluation is the
part that is mirrored in JAX so the audit path can share JAX vectorization and
precision settings while avoiding SciPy's different spline conventions.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np


def parallax_auto_knots(x: np.ndarray, order: int) -> np.ndarray:
    """Return the ``dbknot`` knot vector used by bspline-fortran."""

    values = np.asarray(x, dtype=np.float64)
    n = values.size
    k = int(order)
    if k < 1 or n < k:
        raise ValueError(f"invalid spline order/data size: order={k}, n={n}")

    knots = np.empty(n + k, dtype=np.float64)
    right = values[-1] + 0.1 * (values[-1] - values[-2])
    knots[:k] = values[0]
    knots[n : n + k] = right

    if k % 2 == 1:
        offset = (k - 1) // 2 - k
        for j_1based in range(k + 1, n + 1):
            ipj_1based = offset + j_1based
            knots[j_1based - 1] = 0.5 * (
                values[ipj_1based - 1] + values[ipj_1based]
            )
    else:
        offset = k // 2 - k
        for j_1based in range(k + 1, n + 1):
            ipj_1based = offset + j_1based
            knots[j_1based - 1] = values[ipj_1based - 1]

    return knots


def _left_index_1based(knots: np.ndarray, n: int, x: float) -> int:
    """Find bspline-fortran's interval index for a value inside support."""

    left0 = int(np.searchsorted(knots[: n + 1], x, side="right") - 1)
    left1 = left0 + 1
    return max(1, min(n, left1))


def _basis_nonzero_np(knots: np.ndarray, order: int, x: float, left1: int) -> np.ndarray:
    """Return the non-zero order-``k`` basis values from ``dbspvn``."""

    k = int(order)
    v = np.zeros(k, dtype=np.float64)
    work = np.zeros(2 * k, dtype=np.float64)
    iwork = 1
    v[0] = 1.0
    while iwork < k:
        ipj = left1 + iwork
        work[iwork - 1] = knots[ipj - 1] - x
        imjp1 = left1 - iwork + 1
        work[k + iwork - 1] = x - knots[imjp1 - 1]
        vmprev = 0.0
        jp1 = iwork + 1
        for l_1based in range(1, iwork + 1):
            jp1ml = jp1 - l_1based
            denom = work[l_1based - 1] + work[k + jp1ml - 1]
            vm = v[l_1based - 1] / denom
            v[l_1based - 1] = vm * work[l_1based - 1] + vmprev
            vmprev = vm * work[k + jp1ml - 1]
        v[jp1 - 1] = vmprev
        iwork = jp1
    return v


def _collocation_matrix(x: np.ndarray, knots: np.ndarray, order: int) -> np.ndarray:
    values = np.asarray(x, dtype=np.float64)
    n = values.size
    k = int(order)
    matrix = np.zeros((n, n), dtype=np.float64)
    for row, xval in enumerate(values):
        left1 = _left_index_1based(knots, n, float(xval))
        basis = _basis_nonzero_np(knots, k, float(xval), left1)
        first_col = left1 - k
        for j in range(k):
            col = first_col + j
            if 0 <= col < n:
                matrix[row, col] = basis[j]
    return matrix


def _spline_coefficients_2d(
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    *,
    order_x: int,
    order_y: int,
    tx: np.ndarray,
    ty: np.ndarray,
) -> np.ndarray:
    ax = _collocation_matrix(x, tx, order_x)
    ay = _collocation_matrix(y, ty, order_y)
    temp = np.linalg.solve(ax, np.asarray(values, dtype=np.float64))
    return np.linalg.solve(ay, temp.T).T


@partial(jax.jit, static_argnames=("order", "deriv"))
def _dbvalu_jax(
    knots: jnp.ndarray,
    coeffs: jnp.ndarray,
    order: int,
    deriv: int,
    x: jnp.ndarray,
) -> jnp.ndarray:
    n = coeffs.shape[0]
    k = int(order)
    ideriv = int(deriv)

    left0 = jnp.searchsorted(knots[: n + 1], x, side="right") - 1
    left0 = jnp.clip(left0, k - 1, n - 1)
    start = left0 - k + 1
    work = jnp.zeros((3 * k,), dtype=jnp.float64)
    work = work.at[:k].set(jax.lax.dynamic_slice(coeffs, (start,), (k,)))

    for j in range(1, ideriv + 1):
        kmj = k - j
        for jj in range(1, kmj + 1):
            ihi_1based = (left0 + 1) + jj
            ihmkmj_1based = ihi_1based - kmj
            denom = knots[ihi_1based - 1] - knots[ihmkmj_1based - 1]
            value = (work[jj] - work[jj - 1]) / denom * float(kmj)
            work = work.at[jj - 1].set(value)

    kmider = k - ideriv
    km1 = k - 1

    def interp_block(work_in):
        ip1_1based = (left0 + 1) + 1
        kpk = k + k
        work2 = work_in

        for j_1based in range(1, kmider + 1):
            ipj_1based = (left0 + 1) + j_1based
            ip1mj_1based = ip1_1based - j_1based
            work2 = work2.at[k + j_1based - 1].set(knots[ipj_1based - 1] - x)
            work2 = work2.at[kpk + j_1based - 1].set(x - knots[ip1mj_1based - 1])

        for j_1based in range(ideriv + 1, km1 + 1):
            kmj = k - j_1based
            ilo = kmj
            for jj_1based in range(1, kmj + 1):
                numerator = (
                    work2[jj_1based] * work2[kpk + ilo - 1]
                    + work2[jj_1based - 1] * work2[k + jj_1based - 1]
                )
                denominator = work2[kpk + ilo - 1] + work2[k + jj_1based - 1]
                work2 = work2.at[jj_1based - 1].set(numerator / denominator)
                ilo -= 1
        return work2

    work = jax.lax.cond(ideriv != km1, interp_block, lambda w: w, work)
    in_range = (x >= knots[k - 1]) & (x <= knots[n])
    return jnp.where(in_range, work[0], 0.0)


@dataclass(frozen=True)
class ParallaxBSpline2D:
    x: np.ndarray
    y: np.ndarray
    values: np.ndarray
    order_x: int = 4
    order_y: int = 4

    def __post_init__(self) -> None:
        x = np.asarray(self.x, dtype=np.float64)
        y = np.asarray(self.y, dtype=np.float64)
        values = np.asarray(self.values, dtype=np.float64)
        if values.shape != (x.size, y.size):
            raise ValueError(
                f"values shape {values.shape} does not match {(x.size, y.size)}"
            )
        tx = parallax_auto_knots(x, self.order_x)
        ty = parallax_auto_knots(y, self.order_y)
        bcoef = _spline_coefficients_2d(
            x,
            y,
            values,
            order_x=self.order_x,
            order_y=self.order_y,
            tx=tx,
            ty=ty,
        )
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "tx", tx)
        object.__setattr__(self, "ty", ty)
        object.__setattr__(self, "bcoef", bcoef)
        object.__setattr__(self, "_tx_jax", jnp.asarray(tx, dtype=jnp.float64))
        object.__setattr__(self, "_ty_jax", jnp.asarray(ty, dtype=jnp.float64))
        object.__setattr__(self, "_bcoef_jax", jnp.asarray(bcoef, dtype=jnp.float64))

    def ev(self, xval: np.ndarray, yval: np.ndarray, dx: int = 0, dy: int = 0) -> np.ndarray:
        """Evaluate like ``bspline_2d%evaluate(x, y, dx, dy, value, status)``."""

        x_arr = jnp.asarray(xval, dtype=jnp.float64)
        y_arr = jnp.asarray(yval, dtype=jnp.float64)
        x_b, y_b = jnp.broadcast_arrays(x_arr, y_arr)
        flat_x = jnp.ravel(x_b)
        flat_y = jnp.ravel(y_b)

        def point_eval(xp: jnp.ndarray, yp: jnp.ndarray) -> jnp.ndarray:
            left0 = jnp.searchsorted(self._ty_jax[: self.y.size + 1], yp, side="right") - 1
            left0 = jnp.clip(left0, self.order_y - 1, self.y.size - 1)
            first_col = left0 - self.order_y + 1

            def col_body(offset: int) -> jnp.ndarray:
                col = first_col + offset
                coeff_col = self._bcoef_jax[:, col]
                return _dbvalu_jax(self._tx_jax, coeff_col, self.order_x, dx, xp)

            wx = jnp.stack([col_body(i) for i in range(self.order_y)])
            # db2val passes ty(kcol:) and n=ky.  JAX requires static slice
            # sizes, so build the local knot vector with dynamic_slice instead.
            local_ty = jax.lax.dynamic_slice(
                self._ty_jax, (first_col,), (2 * self.order_y,)
            )
            return _dbvalu_jax(local_ty, wx, self.order_y, dy, yp)

        values = jax.vmap(point_eval)(flat_x, flat_y)
        return np.asarray(jnp.reshape(values, x_b.shape))
