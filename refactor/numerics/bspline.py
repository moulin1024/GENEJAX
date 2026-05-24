"""PARALLAX-compatible bspline-fortran 2D spline evaluators."""

from __future__ import annotations

from dataclasses import dataclass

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
    left0 = int(np.searchsorted(knots[: n + 1], x, side="right") - 1)
    left1 = left0 + 1
    return max(1, min(n, left1))


def _basis_nonzero_np(knots: np.ndarray, order: int, x: float, left1: int) -> np.ndarray:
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


def dbvalu(
    knots: np.ndarray,
    coeffs: np.ndarray,
    order: int,
    deriv: int,
    x: float,
) -> float:
    """Evaluate one cubic bspline-fortran ``dbvalu`` point with NumPy scalars."""

    knots = np.asarray(knots, dtype=np.float64)
    coeffs = np.asarray(coeffs, dtype=np.float64)
    n = coeffs.shape[0]
    if int(order) != 4:
        raise ValueError(f"only cubic/order=4 splines are supported, got order={order}")
    ideriv = int(deriv)
    if ideriv < 0 or ideriv >= 4:
        raise ValueError(f"invalid spline derivative {ideriv} for order 4")

    xp = float(x)
    left0 = int(np.searchsorted(knots[: n + 1], xp, side="right") - 1)
    left0 = max(3, min(n - 1, left0))
    start = left0 - 3
    local_knots = knots[start : start + 8][None, :]
    local_coeffs = coeffs[start : start + 4][None, :]
    return float(_dbvalu_local_np(local_knots, local_coeffs, 4, ideriv, np.asarray([xp]))[0])


@dataclass(frozen=True)
class ParallaxBSpline2D:
    """NumPy evaluator with PARALLAX/bspline-fortran semantics."""

    x: np.ndarray
    y: np.ndarray
    values: np.ndarray
    order_x: int = 4
    order_y: int = 4

    def __post_init__(self) -> None:
        if int(self.order_x) != 4 or int(self.order_y) != 4:
            raise ValueError("only cubic/order=4 splines are supported")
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

    def ev(self, xval: np.ndarray, yval: np.ndarray, dx: int = 0, dy: int = 0) -> np.ndarray:
        """Evaluate like ``bspline_2d%evaluate(x, y, dx, dy, value, status)``."""

        return self.ev_many(xval, yval, ((int(dx), int(dy)),))[0]

    def ev_many(
        self,
        xval: np.ndarray,
        yval: np.ndarray,
        derivatives: tuple[tuple[int, int], ...],
    ) -> tuple[np.ndarray, ...]:
        """Evaluate several derivative pairs while reusing local indexing."""

        x_arr = np.asarray(xval, dtype=np.float64)
        y_arr = np.asarray(yval, dtype=np.float64)
        x_b, y_b = np.broadcast_arrays(x_arr, y_arr)
        flat_x = np.ravel(x_b)
        flat_y = np.ravel(y_b)
        n_points = int(flat_x.size)
        if n_points == 0:
            empty = np.reshape(np.empty(0, dtype=np.float64), x_b.shape)
            return tuple(empty.copy() for _ in derivatives)

        kx = 4
        ky = 4

        start_x = _local_start_np(self.tx, self.x.size, kx, flat_x)
        start_y = _local_start_np(self.ty, self.y.size, ky, flat_y)
        local_tx = _local_knots_np(self.tx, start_x, 2 * kx)
        local_ty = _local_knots_np(self.ty, start_y, 2 * ky)
        x_offsets = np.arange(kx, dtype=np.int64)[None, :]
        y_offsets = np.arange(ky, dtype=np.int64)[None, None, :]

        grouped: dict[int, list[tuple[int, int]]] = {}
        for output_index, (dx, dy) in enumerate(derivatives):
            grouped.setdefault(int(dx), []).append((output_index, int(dy)))

        outputs: list[np.ndarray | None] = [None] * len(derivatives)
        for dx, dy_entries in grouped.items():
            coeffs = self.bcoef[
                start_x[:, None, None] + x_offsets[:, :, None],
                start_y[:, None, None] + y_offsets,
            ]
            wx = _dbvalu_local_np(
                np.repeat(local_tx, ky, axis=0),
                np.transpose(coeffs, (0, 2, 1)).reshape(n_points * ky, kx),
                kx,
                dx,
                np.repeat(flat_x, ky),
            ).reshape(n_points, ky)
            for output_index, dy in dy_entries:
                values = _dbvalu_local_np(local_ty, wx, ky, dy, flat_y)
                outputs[output_index] = np.reshape(values, x_b.shape)

        return tuple(value for value in outputs if value is not None)


@dataclass(frozen=True)
class ParallaxBSpline2DCuPy:
    """CuPy evaluator with PARALLAX/bspline-fortran semantics."""

    x: np.ndarray
    y: np.ndarray
    values: np.ndarray
    order_x: int = 4
    order_y: int = 4

    def __post_init__(self) -> None:
        if int(self.order_x) != 4 or int(self.order_y) != 4:
            raise ValueError("only cubic/order=4 splines are supported")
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
        object.__setattr__(self, "_cupy_cache", None)

    def ev(self, xval: np.ndarray, yval: np.ndarray, dx: int = 0, dy: int = 0) -> np.ndarray:
        """Evaluate like ``bspline_2d%evaluate`` on a CuPy device."""

        return self.ev_many(xval, yval, ((int(dx), int(dy)),))[0]

    def ev_many(
        self,
        xval: np.ndarray,
        yval: np.ndarray,
        derivatives: tuple[tuple[int, int], ...],
        *,
        return_cupy: bool = False,
    ):
        """Evaluate several derivative pairs, reusing GPU-resident spline data."""

        import cupy as cp

        x_arr = cp.asarray(xval, dtype=cp.float64)
        y_arr = cp.asarray(yval, dtype=cp.float64)
        x_b, y_b = cp.broadcast_arrays(x_arr, y_arr)
        flat_x = cp.ravel(x_b)
        flat_y = cp.ravel(y_b)
        n_points = int(flat_x.size)

        tx, ty, bcoef = self._cupy_arrays()
        kx = 4
        ky = 4

        start_x = _local_start_cupy(tx, self.x.size, kx, flat_x)
        start_y = _local_start_cupy(ty, self.y.size, ky, flat_y)
        local_tx = _local_knots_cupy(tx, start_x, 2 * kx)
        local_ty = _local_knots_cupy(ty, start_y, 2 * ky)
        x_offsets = cp.arange(kx, dtype=cp.int64)[None, :]
        y_offsets = cp.arange(ky, dtype=cp.int64)[None, None, :]

        grouped: dict[int, list[tuple[int, int]]] = {}
        for output_index, (dx, dy) in enumerate(derivatives):
            grouped.setdefault(int(dx), []).append((output_index, int(dy)))

        outputs = [None] * len(derivatives)
        for dx, dy_entries in grouped.items():
            coeffs = bcoef[
                start_x[:, None, None] + x_offsets[:, :, None],
                start_y[:, None, None] + y_offsets,
            ]
            wx = _dbvalu_local_cupy(
                cp.repeat(local_tx, ky, axis=0),
                cp.transpose(coeffs, (0, 2, 1)).reshape(n_points * ky, kx),
                kx,
                dx,
                cp.repeat(flat_x, ky),
            ).reshape(n_points, ky)
            for output_index, dy in dy_entries:
                values = _dbvalu_local_cupy(local_ty, wx, ky, dy, flat_y)
                reshaped = cp.reshape(values, x_b.shape)
                outputs[output_index] = reshaped if return_cupy else cp.asnumpy(reshaped)

        return tuple(value for value in outputs if value is not None)

    def _cupy_arrays(self):
        import cupy as cp

        cached = self._cupy_cache
        if cached is None:
            cached = (
                cp.asarray(self.tx, dtype=cp.float64),
                cp.asarray(self.ty, dtype=cp.float64),
                cp.asarray(self.bcoef, dtype=cp.float64),
            )
            object.__setattr__(self, "_cupy_cache", cached)
        return cached


def _local_start_cupy(knots, n: int, order: int, x):
    import cupy as cp

    k = int(order)
    left0 = cp.searchsorted(knots[: n + 1], x, side="right") - 1
    left0 = cp.clip(left0, k - 1, n - 1)
    return (left0 - k + 1).astype(cp.int64)


def _local_start_np(knots: np.ndarray, n: int, order: int, x: np.ndarray) -> np.ndarray:
    k = int(order)
    left0 = np.searchsorted(knots[: n + 1], x, side="right") - 1
    left0 = np.clip(left0, k - 1, n - 1)
    return (left0 - k + 1).astype(np.int64)


def _local_knots_cupy(knots, start, width: int):
    import cupy as cp

    offsets = cp.arange(int(width), dtype=cp.int64)[None, :]
    return knots[start[:, None] + offsets]


def _local_knots_np(knots: np.ndarray, start: np.ndarray, width: int) -> np.ndarray:
    offsets = np.arange(int(width), dtype=np.int64)[None, :]
    return knots[start[:, None] + offsets]


def _dbvalu_local_np(
    local_knots: np.ndarray,
    local_coeffs: np.ndarray,
    order: int,
    deriv: int,
    x: np.ndarray,
) -> np.ndarray:
    if int(order) != 4:
        raise ValueError(f"only cubic/order=4 splines are supported, got order={order}")
    ideriv = int(deriv)
    if ideriv < 0 or ideriv >= 4:
        raise ValueError(f"invalid spline derivative {ideriv} for order 4")

    x = np.asarray(x, dtype=np.float64)
    work = np.zeros((int(x.size), 12), dtype=np.float64)
    work[:, :4] = np.asarray(local_coeffs, dtype=np.float64)
    _apply_cubic_derivative_np(work, local_knots, ideriv)
    _apply_cubic_interpolation_np(work, local_knots, x, ideriv)
    in_range = (x >= local_knots[:, 3]) & (x <= local_knots[:, 4])
    return np.where(in_range, work[:, 0], 0.0)


def _apply_cubic_derivative_np(
    work: np.ndarray,
    local_knots: np.ndarray,
    deriv: int,
) -> None:
    if deriv >= 1:
        work[:, 0], work[:, 1], work[:, 2] = (
            3.0 * (work[:, 1] - work[:, 0]) / (local_knots[:, 4] - local_knots[:, 1]),
            3.0 * (work[:, 2] - work[:, 1]) / (local_knots[:, 5] - local_knots[:, 2]),
            3.0 * (work[:, 3] - work[:, 2]) / (local_knots[:, 6] - local_knots[:, 3]),
        )

    if deriv >= 2:
        work[:, 0], work[:, 1] = (
            2.0 * (work[:, 1] - work[:, 0]) / (local_knots[:, 4] - local_knots[:, 2]),
            2.0 * (work[:, 2] - work[:, 1]) / (local_knots[:, 5] - local_knots[:, 3]),
        )

    if deriv >= 3:
        work[:, 0] = (work[:, 1] - work[:, 0]) / (local_knots[:, 4] - local_knots[:, 3])


def _apply_cubic_interpolation_np(
    work: np.ndarray,
    local_knots: np.ndarray,
    x: np.ndarray,
    deriv: int,
) -> None:
    if deriv == 3:
        return

    work[:, 4] = local_knots[:, 4] - x
    work[:, 8] = x - local_knots[:, 3]
    if deriv <= 1:
        work[:, 5] = local_knots[:, 5] - x
        work[:, 9] = x - local_knots[:, 2]
    if deriv == 0:
        work[:, 6] = local_knots[:, 6] - x
        work[:, 10] = x - local_knots[:, 1]
        work[:, 0], work[:, 1], work[:, 2] = (
            (work[:, 1] * work[:, 10] + work[:, 0] * work[:, 4])
            / (work[:, 10] + work[:, 4]),
            (work[:, 2] * work[:, 9] + work[:, 1] * work[:, 5])
            / (work[:, 9] + work[:, 5]),
            (work[:, 3] * work[:, 8] + work[:, 2] * work[:, 6])
            / (work[:, 8] + work[:, 6]),
        )

    if deriv <= 1:
        work[:, 0], work[:, 1] = (
            (work[:, 1] * work[:, 9] + work[:, 0] * work[:, 4])
            / (work[:, 9] + work[:, 4]),
            (work[:, 2] * work[:, 8] + work[:, 1] * work[:, 5])
            / (work[:, 8] + work[:, 5]),
        )

    work[:, 0] = (work[:, 1] * work[:, 8] + work[:, 0] * work[:, 4]) / (
        work[:, 8] + work[:, 4]
    )


def _dbvalu_local_cupy(local_knots, local_coeffs, order: int, deriv: int, x):
    import cupy as cp

    if int(order) != 4:
        raise ValueError(f"only cubic/order=4 splines are supported, got order={order}")
    ideriv = int(deriv)
    if ideriv < 0 or ideriv >= 4:
        raise ValueError(f"invalid spline derivative {ideriv} for order 4")

    work = cp.zeros((int(x.size), 12), dtype=cp.float64)
    work[:, :4] = local_coeffs
    _apply_cubic_derivative_cupy(work, local_knots, ideriv)
    _apply_cubic_interpolation_cupy(work, local_knots, x, ideriv)
    in_range = (x >= local_knots[:, 3]) & (x <= local_knots[:, 4])
    return cp.where(in_range, work[:, 0], 0.0)


def _apply_cubic_derivative_cupy(work, local_knots, deriv: int) -> None:
    if deriv >= 1:
        work[:, 0], work[:, 1], work[:, 2] = (
            3.0 * (work[:, 1] - work[:, 0]) / (local_knots[:, 4] - local_knots[:, 1]),
            3.0 * (work[:, 2] - work[:, 1]) / (local_knots[:, 5] - local_knots[:, 2]),
            3.0 * (work[:, 3] - work[:, 2]) / (local_knots[:, 6] - local_knots[:, 3]),
        )

    if deriv >= 2:
        work[:, 0], work[:, 1] = (
            2.0 * (work[:, 1] - work[:, 0]) / (local_knots[:, 4] - local_knots[:, 2]),
            2.0 * (work[:, 2] - work[:, 1]) / (local_knots[:, 5] - local_knots[:, 3]),
        )

    if deriv >= 3:
        work[:, 0] = (work[:, 1] - work[:, 0]) / (local_knots[:, 4] - local_knots[:, 3])


def _apply_cubic_interpolation_cupy(work, local_knots, x, deriv: int) -> None:
    if deriv == 3:
        return

    work[:, 4] = local_knots[:, 4] - x
    work[:, 8] = x - local_knots[:, 3]
    if deriv <= 1:
        work[:, 5] = local_knots[:, 5] - x
        work[:, 9] = x - local_knots[:, 2]
    if deriv == 0:
        work[:, 6] = local_knots[:, 6] - x
        work[:, 10] = x - local_knots[:, 1]
        work[:, 0], work[:, 1], work[:, 2] = (
            (work[:, 1] * work[:, 10] + work[:, 0] * work[:, 4])
            / (work[:, 10] + work[:, 4]),
            (work[:, 2] * work[:, 9] + work[:, 1] * work[:, 5])
            / (work[:, 9] + work[:, 5]),
            (work[:, 3] * work[:, 8] + work[:, 2] * work[:, 6])
            / (work[:, 8] + work[:, 6]),
        )

    if deriv <= 1:
        work[:, 0], work[:, 1] = (
            (work[:, 1] * work[:, 9] + work[:, 0] * work[:, 4])
            / (work[:, 9] + work[:, 4]),
            (work[:, 2] * work[:, 8] + work[:, 1] * work[:, 5])
            / (work[:, 8] + work[:, 5]),
        )

    work[:, 0] = (work[:, 1] * work[:, 8] + work[:, 0] * work[:, 4]) / (
        work[:, 8] + work[:, 4]
    )


__all__ = [
    "ParallaxBSpline2D",
    "ParallaxBSpline2DCuPy",
    "dbvalu",
    "parallax_auto_knots",
]
