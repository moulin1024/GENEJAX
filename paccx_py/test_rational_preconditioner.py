#!/usr/bin/env python3
"""AAA-rational and polynomial preconditioners on a paccx-style CSR system.

The linear system is assembled with paccx-style boundary handling:
  * inner rows  : 5-point cross stencil
  * boundary rows: 2-3 entry discrete-normal stencil (Dirichlet or Neumann)
  * ghost rows  : identity

The manufactured problem matches ``paccx_py/test_paccx_assembly_mms.py``:

  * ``-xi(x,y) div(co(x,y) grad u) + lambda u = f``
  * smooth positive variable ``co`` and ``xi``

The rational coarse space is built the same way as
``schrodinger/test_rational_preconditioner.py``:

  1. AAA on the Schwarz function ``z -> conj(z)`` along the boundary samples,
     filtering poles to lie OUTSIDE the computational annulus.
  2. ``pylars.VAorthog/VAeval`` evaluated at the inner mesh points.
  3. Real/imag split + rank-revealing QR on ``A`` columns -> coarse basis ``Q``.
  4. Preconditioner ``M(r) = D^{-1} r + Q (Q^T A Q)^{-1} Q^T (r - A D^{-1} r)``
     with ``D^{-1}`` a weighted-Jacobi smoother.

Compare against pure Jacobi BiCGSTAB, a Chebyshev polynomial preconditioner,
and PyAMG.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyamg

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "LARS"))

from matplotlib.path import Path as MplPath
from scipy import linalg, sparse
from scipy.interpolate import AAA
from scipy.sparse.linalg import LinearOperator, eigsh

from pylars import VAeval, VAorthog

from paccx_py.field_eq import (
    BND_TYPE_DIRICHLET_ZERO,
    BND_TYPE_NEUMANN,
    PaccxSystem,
    build_paccx_system,
)
from paccx_py.test_paccx_assembly_mms import (
    LAM,
    boundary_neumann_values,
    co_exact,
    f_exact,
    u_exact,
    xi_exact,
)
from schrodinger.generate_mms import SplineAnnulusParams, build_boundaries
from schrodinger.geometry import build_boundary, periodic_samples
from schrodinger.linear import (
    build_amg_hierarchy,
    compute_relative_residual,
    left_scale_system_by_diagonal,
)
from schrodinger.mesh import build_finest_mesh, point_coordinates


GEOMETRY_PRESETS = ("circular", "deformed_ellipse", "d_shape")


def _build_geometry(geometry: str, *, n_boundary_samples: int) -> dict:
    """Build inner/outer SplineBoundary objects for one of the named presets."""
    if geometry == "circular":
        params = SplineAnnulusParams(
            n_boundary_samples=n_boundary_samples,
            outer_a=0.42, outer_b=0.42, outer_eps_c=0.0, outer_eps_s=0.0,
            inner_a=0.18, inner_b=0.18, inner_eps_c=0.0, inner_eps_s=0.0,
        )
        return build_boundaries(params)

    if geometry == "deformed_ellipse":
        # schrodinger's default deformed-ellipse parameters
        params = SplineAnnulusParams(n_boundary_samples=n_boundary_samples)
        return build_boundaries(params)

    if geometry == "d_shape":
        # Miller D-shape (centred at origin to keep boundary star-shaped):
        #   x = a cos(theta + delta sin theta);   y = kappa a sin theta
        a_o, kappa_o, delta_o = 0.42, 1.55, 0.30
        a_i, kappa_i, delta_i = 0.14, 1.30, 0.15
        theta = periodic_samples(n_boundary_samples)
        x_o = a_o * np.cos(theta + delta_o * np.sin(theta))
        y_o = kappa_o * a_o * np.sin(theta)
        x_i = a_i * np.cos(theta + delta_i * np.sin(theta))
        y_i = kappa_i * a_i * np.sin(theta)
        return {
            "outer": build_boundary(theta, x_o, y_o, name="outer"),
            "inner": build_boundary(theta, x_i, y_i, name="inner"),
        }

    raise ValueError(f"Unknown geometry preset {geometry!r}")


@dataclass(frozen=True)
class ProblemData:
    A: sparse.csr_matrix
    b: np.ndarray
    mesh: object
    system: PaccxSystem
    x_all: np.ndarray
    y_all: np.ndarray
    boundary_complex_outer: np.ndarray
    boundary_complex_inner: np.ndarray
    inner_complex: np.ndarray
    boundary_polygon: np.ndarray  # outer polygon (closed)
    inner_polygon: np.ndarray     # inner polygon (closed)


@dataclass(frozen=True)
class KrylovResult:
    label: str
    info: int
    iterations: int
    final_relative_residual: float
    residual_drop: float
    geometric_contraction: float
    setup_time_s: float
    solve_time_s: float


@dataclass(frozen=True)
class RationalCoarseData:
    operator: LinearOperator
    n_raw_columns: int
    n_rank: int
    n_poles: int
    setup_time_s: float


@dataclass(frozen=True)
class PolynomialPreconditionerData:
    operator: LinearOperator
    degree: int
    interval_min: float
    interval_max: float
    bound_method: str
    setup_time_s: float


def build_problem(
    *,
    spacing: float,
    geometry: str,
    boundary_samples: int,
    boundary_condition: str,
) -> ProblemData:
    boundaries = _build_geometry(geometry, n_boundary_samples=int(boundary_samples))
    mesh = build_finest_mesh(boundaries, float(spacing), 2, 2)
    n_points = mesh.cart_i.size
    n_inner = mesh.n_points_inner
    n_bnd = mesh.n_points_boundary

    x_all, y_all = point_coordinates(
        mesh.cart_i, mesh.cart_j, mesh.xmin, mesh.ymin, mesh.spacing_f
    )
    inner_idx = mesh.inner_indices - 1
    bnd_idx = mesh.boundary_indices - 1

    co = co_exact(x_all, y_all)
    xi = xi_exact(x_all[inner_idx], y_all[inner_idx])
    lam_arr = np.full(n_inner, LAM, dtype=np.float64)
    source = np.zeros(n_points, dtype=np.float64)
    source[inner_idx] = f_exact(x_all[inner_idx], y_all[inner_idx])

    if boundary_condition == "dirichlet":
        bnd_type = np.full(n_bnd, BND_TYPE_DIRICHLET_ZERO, dtype=np.int32)
        bnd_values = u_exact(x_all[bnd_idx], y_all[bnd_idx])
    elif boundary_condition == "neumann":
        bnd_type = np.full(n_bnd, BND_TYPE_NEUMANN, dtype=np.int32)
        bnd_values = np.zeros(n_bnd, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported BC {boundary_condition!r}")

    system = build_paccx_system(
        mesh, co=co, xi=xi, lambda_=lam_arr,
        source=source,
        bnd_type_per_row=bnd_type,
        bnd_value_per_row=bnd_values,
    )

    if boundary_condition == "neumann":
        bnd_values = boundary_neumann_values(system, mesh)
        system = build_paccx_system(
            mesh, co=co, xi=xi, lambda_=lam_arr,
            source=source,
            bnd_type_per_row=bnd_type,
            bnd_value_per_row=bnd_values,
        )

    outer = boundaries["outer"]
    inner = boundaries["inner"]
    z_outer = (outer.sample_x[:-1] + 1j * outer.sample_y[:-1]).astype(complex)
    z_inner = (inner.sample_x[:-1] + 1j * inner.sample_y[:-1]).astype(complex)
    boundary_polygon = np.column_stack([outer.dense_x, outer.dense_y])
    inner_polygon = np.column_stack([inner.dense_x, inner.dense_y])

    inner_complex = (x_all[inner_idx] + 1j * y_all[inner_idx]).astype(complex)

    return ProblemData(
        A=system.A,
        b=system.b,
        mesh=mesh,
        system=system,
        x_all=x_all, y_all=y_all,
        boundary_complex_outer=z_outer,
        boundary_complex_inner=z_inner,
        inner_complex=inner_complex,
        boundary_polygon=boundary_polygon,
        inner_polygon=inner_polygon,
    )


def _domain_mask(z: np.ndarray, outer_poly: np.ndarray, inner_poly: np.ndarray) -> np.ndarray:
    pts = np.column_stack([np.asarray(z).ravel().real, np.asarray(z).ravel().imag])
    inside_outer = MplPath(outer_poly, closed=True).contains_points(pts)
    inside_inner = MplPath(inner_poly, closed=True).contains_points(pts)
    return (inside_outer & ~inside_inner).reshape(np.asarray(z).shape)


def _aaa_poles_for_boundary(
    z_b: np.ndarray, outer_poly: np.ndarray, inner_poly: np.ndarray,
    *, max_poles: int, rtol: float,
) -> np.ndarray:
    aaa = AAA(z_b, z_b.conj(), rtol=float(rtol))
    poles = np.asarray(aaa.poles(), dtype=complex)
    poles = poles[np.isfinite(poles.real) & np.isfinite(poles.imag)]
    if poles.size == 0:
        return poles
    # Discard poles that fall INSIDE the computational annulus.
    poles = poles[~_domain_mask(poles, outer_poly, inner_poly)]
    if poles.size <= max_poles:
        return poles
    dist = np.min(np.abs(poles[:, None] - z_b[None, :]), axis=1)
    keep = np.argsort(dist)[: int(max_poles)]
    return poles[keep]


def build_rational_coarse_preconditioner(
    problem: ProblemData,
    *,
    poly_degree: int,
    laurent_degree: int,
    max_poles_per_boundary: int,
    aaa_rtol: float,
    jacobi_omega: float,
    rank_tol: float,
) -> RationalCoarseData:
    start = time.perf_counter()
    A = problem.A
    z_b = np.concatenate(
        [problem.boundary_complex_outer, problem.boundary_complex_inner]
    )
    outer_poles = _aaa_poles_for_boundary(
        problem.boundary_complex_outer,
        problem.boundary_polygon, problem.inner_polygon,
        max_poles=max_poles_per_boundary, rtol=aaa_rtol,
    )
    inner_poles = _aaa_poles_for_boundary(
        problem.boundary_complex_inner,
        problem.boundary_polygon, problem.inner_polygon,
        max_poles=max_poles_per_boundary, rtol=aaa_rtol,
    )
    pole_groups = [p for p in (outer_poles, inner_poles) if p.size > 0]

    ctrs = [0.0 + 0.0j] if laurent_degree > 0 else []
    nls = [int(laurent_degree)] if laurent_degree > 0 else []

    hes = VAorthog(z_b, int(poly_degree), Pol=pole_groups, ctrs=ctrs, nls=nls)
    r0, _ = VAeval(problem.inner_complex, hes, Pol=pole_groups, ctrs=ctrs)
    raw_basis = np.column_stack([r0.real, r0.imag])
    raw_basis = raw_basis[:, np.linalg.norm(raw_basis, axis=0) > 1.0e-13]
    raw_columns = int(raw_basis.shape[1])

    # Embed coarse basis on full mesh (ghost+boundary rows -> 0)
    n_full = A.shape[0]
    inner_idx = problem.mesh.inner_indices - 1
    Q_full = np.zeros((n_full, raw_basis.shape[1]), dtype=np.float64)
    Q_full[inner_idx] = raw_basis

    # Rank-revealing QR on full embedded basis
    q, r, _ = linalg.qr(Q_full, mode="economic", pivoting=True, check_finite=False)
    diag = np.abs(np.diag(r))
    if diag.size == 0:
        raise RuntimeError("Rational coarse basis is empty.")
    rank = int(np.count_nonzero(diag > float(rank_tol) * diag[0]))
    q = q[:, :rank]

    coarse_matrix = q.T @ (A @ q)
    lu, lu_piv = linalg.lu_factor(coarse_matrix, check_finite=False)

    diag_a = np.asarray(A.diagonal(), dtype=np.float64)
    if np.any(np.abs(diag_a) <= 1.0e-14):
        raise RuntimeError("Matrix diagonal is too small for Jacobi smoothing.")
    d_inv = float(jacobi_omega) / diag_a

    def apply(vec):
        vec = np.asarray(vec, dtype=np.float64)
        z = d_inv * vec
        residual = vec - A @ z
        coarse_rhs = q.T @ residual
        return z + q @ linalg.lu_solve((lu, lu_piv), coarse_rhs, check_finite=False)

    setup_time = time.perf_counter() - start
    return RationalCoarseData(
        operator=LinearOperator(A.shape, matvec=apply, dtype=np.float64),
        n_raw_columns=raw_columns,
        n_rank=rank,
        n_poles=int(sum(p.size for p in pole_groups)),
        setup_time_s=setup_time,
    )


def build_jacobi_preconditioner(A, omega: float) -> LinearOperator:
    diag = np.asarray(A.diagonal(), dtype=np.float64)
    d_inv = float(omega) / diag
    return LinearOperator(A.shape, matvec=lambda r: d_inv * np.asarray(r), dtype=np.float64)


def _estimate_polynomial_interval(
    A_scaled: sparse.csr_matrix,
    *,
    lambda_floor: float,
    upper_bound_method: str,
    power_iters: int,
    lanczos_steps: int,
) -> tuple[float, float]:
    sym = ((A_scaled + A_scaled.transpose()) * 0.5).tocsr()
    a = float(lambda_floor)

    if upper_bound_method == "eigsh":
        lam_max = float(eigsh(sym, k=1, which="LA", return_eigenvectors=False)[0])
    elif upper_bound_method == "gershgorin":
        diag = np.asarray(sym.diagonal(), dtype=np.float64)
        row_abs_sum = np.asarray(np.abs(sym).sum(axis=1)).ravel()
        lam_max = float(np.max(row_abs_sum + diag - np.abs(diag)))
    elif upper_bound_method == "power":
        rng = np.random.default_rng(0)
        v = rng.standard_normal(sym.shape[0])
        v /= max(np.linalg.norm(v), 1.0e-30)
        lam_max = 0.0
        for _ in range(max(int(power_iters), 1)):
            w = sym @ v
            w_norm = float(np.linalg.norm(w))
            if w_norm <= 1.0e-30:
                break
            v = w / w_norm
            lam_max = float(v @ (sym @ v))
        lam_max *= 1.05
    elif upper_bound_method == "lanczos":
        rng = np.random.default_rng(0)
        v = rng.standard_normal(sym.shape[0])
        v /= max(np.linalg.norm(v), 1.0e-30)
        v_prev = np.zeros_like(v)
        beta_prev = 0.0
        alphas: list[float] = []
        betas: list[float] = []
        for _ in range(max(int(lanczos_steps), 1)):
            w = sym @ v - beta_prev * v_prev
            alpha = float(v @ w)
            w = w - alpha * v
            beta = float(np.linalg.norm(w))
            alphas.append(alpha)
            if beta <= 1.0e-30:
                break
            betas.append(beta)
            v_prev, v = v, (w / beta)
            beta_prev = beta
        T = np.diag(alphas)
        if betas:
            off = np.asarray(betas[: max(len(alphas) - 1, 0)], dtype=np.float64)
            T = T + np.diag(off, 1) + np.diag(off, -1)
        lam_max = float(np.linalg.eigvalsh(T).max()) * 1.05
    else:
        raise ValueError(f"Unknown polynomial upper bound method {upper_bound_method!r}")

    if not np.isfinite(lam_max):
        raise RuntimeError("Failed to estimate a finite polynomial spectral upper bound.")
    b = max(a * 1.05, lam_max)
    return a, b


def _fit_inverse_chebyshev(
    degree: int,
    interval_min: float,
    interval_max: float,
) -> np.ndarray:
    if degree < 0:
        raise ValueError("Polynomial degree must be non-negative.")
    nfit = max(4 * degree + 8, 64)
    theta = np.pi * (np.arange(nfit, dtype=np.float64) + 0.5) / float(nfit)
    nodes = np.cos(theta)
    center = 0.5 * (interval_max + interval_min)
    radius = 0.5 * (interval_max - interval_min)
    values = 1.0 / (center + radius * nodes)
    return np.polynomial.chebyshev.chebfit(nodes, values, deg=int(degree))


def _apply_chebyshev_series(
    A_scaled: sparse.csr_matrix,
    vec: np.ndarray,
    coeffs: np.ndarray,
    *,
    interval_min: float,
    interval_max: float,
) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float64)
    if coeffs.size == 0:
        return np.zeros_like(vec)

    center = 0.5 * (interval_max + interval_min)
    radius = 0.5 * (interval_max - interval_min)
    if radius <= 0.0:
        raise ValueError("Polynomial interval radius must be positive.")

    def apply_x(v: np.ndarray) -> np.ndarray:
        return ((A_scaled @ v) - center * v) / radius

    t0 = vec.copy()
    result = coeffs[0] * t0
    if coeffs.size == 1:
        return result

    t1 = apply_x(vec)
    result = result + coeffs[1] * t1
    for k in range(2, coeffs.size):
        t2 = 2.0 * apply_x(t1) - t0
        result = result + coeffs[k] * t2
        t0, t1 = t1, t2
    return result


def build_polynomial_preconditioner(
    A: sparse.csr_matrix,
    *,
    degree: int,
    lambda_floor: float,
    upper_bound_method: str,
    power_iters: int,
    lanczos_steps: int,
) -> PolynomialPreconditionerData:
    start = time.perf_counter()
    zeros = np.zeros(A.shape[0], dtype=np.float64)
    A_scaled, _, inv_diag = left_scale_system_by_diagonal(A, zeros)
    interval_min, interval_max = _estimate_polynomial_interval(
        A_scaled,
        lambda_floor=lambda_floor,
        upper_bound_method=upper_bound_method,
        power_iters=power_iters,
        lanczos_steps=lanczos_steps,
    )
    coeffs = _fit_inverse_chebyshev(degree, interval_min, interval_max)

    def apply(vec):
        rhs_scaled = inv_diag * np.asarray(vec, dtype=np.float64)
        return _apply_chebyshev_series(
            A_scaled,
            rhs_scaled,
            coeffs,
            interval_min=interval_min,
            interval_max=interval_max,
        )

    setup_time = time.perf_counter() - start
    return PolynomialPreconditionerData(
        operator=LinearOperator(A.shape, matvec=apply, dtype=np.float64),
        degree=int(degree),
        interval_min=float(interval_min),
        interval_max=float(interval_max),
        bound_method=str(upper_bound_method),
        setup_time_s=setup_time,
    )


def run_fgmres(
    label: str, A, b, M: LinearOperator, *,
    setup_time_s: float, rtol: float, maxiter: int, restart: int,
    residual_A=None, residual_b=None,
) -> KrylovResult:
    residuals: list[float] = []

    start = time.perf_counter()
    x, info = pyamg.krylov.fgmres(
        A,
        b,
        M=M,
        tol=float(rtol),
        maxiter=int(maxiter),
        restart=int(restart),
        residuals=residuals,
    )
    solve_time = time.perf_counter() - start
    rel_A = A if residual_A is None else residual_A
    rel_b = b if residual_b is None else residual_b
    history = [float(r) for r in residuals if np.isfinite(r)]
    if len(history) >= 2:
        iterations = max(len(history) - 1, 1)
        residual_drop = float(history[-1] / max(history[0], 1.0e-30))
        geometric_contraction = float(
            residual_drop ** (1.0 / iterations)
        )
    else:
        iterations = 0
        residual_drop = float("nan")
        geometric_contraction = float("nan")
    return KrylovResult(
        label=label, info=int(info), iterations=iterations,
        final_relative_residual=compute_relative_residual(rel_A, x, rel_b),
        residual_drop=residual_drop,
        geometric_contraction=geometric_contraction,
        setup_time_s=float(setup_time_s), solve_time_s=solve_time,
    )


def _print_result(r: KrylovResult) -> None:
    print(
        f"{r.label:30s} "
        f"setup={r.setup_time_s:8.3f}s "
        f"solve={r.solve_time_s:8.3f}s "
        f"iters={r.iterations:5d} "
        f"info={r.info:4d} "
        f"relres={r.final_relative_residual:10.3e} "
        f"rho={r.geometric_contraction:8.3e}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--geometry", choices=GEOMETRY_PRESETS, default="circular",
        help="Domain geometry preset (default: circular).",
    )
    parser.add_argument("--spacing", type=float, default=1.6e-2)
    parser.add_argument("--boundary-samples", type=int, default=512)
    parser.add_argument("--boundary-condition", choices=("dirichlet", "neumann"), default="dirichlet")
    parser.add_argument("--poly-degree", type=int, default=24)
    parser.add_argument("--poly-prec-degree", type=int, default=24)
    parser.add_argument("--poly-lambda-floor", type=float, default=1.25e-1)
    parser.add_argument(
        "--poly-upper-bound-method",
        choices=("power", "lanczos", "gershgorin", "eigsh"),
        default="lanczos",
    )
    parser.add_argument("--poly-power-iters", type=int, default=12)
    parser.add_argument("--poly-lanczos-steps", type=int, default=12)
    parser.add_argument("--laurent-degree", type=int, default=16)
    parser.add_argument("--max-poles-per-boundary", type=int, default=24)
    parser.add_argument("--aaa-rtol", type=float, default=1.0e-8)
    parser.add_argument("--jacobi-omega", type=float, default=0.8)
    parser.add_argument("--rank-tol", type=float, default=1.0e-10)
    parser.add_argument("--rtol", type=float, default=1.0e-8)
    parser.add_argument("--maxiter", type=int, default=400)
    parser.add_argument("--restart", type=int, default=100)
    parser.add_argument("--skip-amg", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.perf_counter()
    problem = build_problem(
        spacing=args.spacing, geometry=args.geometry,
        boundary_samples=args.boundary_samples,
        boundary_condition=args.boundary_condition,
    )
    setup_geom = time.perf_counter() - t0
    nz_inner = (problem.system.bnd_nz == 2).sum()
    nz3 = (problem.system.bnd_nz == 3).sum()
    print(
        f"Geometry: {args.geometry}; "
        f"bc={args.boundary_condition}, geom_setup={setup_geom:.3f}s"
    )
    print(
        f"paccx system: n={problem.A.shape[0]}, nnz={problem.A.nnz}, "
        f"inner={problem.mesh.n_points_inner}, "
        f"bnd={problem.mesh.n_points_boundary} (2-pt={nz_inner}, 3-pt={nz3}), "
        f"ghost={problem.mesh.n_points_ghost}"
    )

    jac = build_jacobi_preconditioner(problem.A, args.jacobi_omega)
    _print_result(run_fgmres(
        "FGMRES + Jacobi", problem.A, problem.b, jac,
        setup_time_s=0.0, rtol=args.rtol, maxiter=args.maxiter,
        restart=args.restart,
    ))

    poly = build_polynomial_preconditioner(
        problem.A,
        degree=args.poly_prec_degree,
        lambda_floor=args.poly_lambda_floor,
        upper_bound_method=args.poly_upper_bound_method,
        power_iters=args.poly_power_iters,
        lanczos_steps=args.poly_lanczos_steps,
    )
    print(
        f"Polynomial preconditioner: degree={poly.degree}, "
        f"method={poly.bound_method}, "
        f"interval=[{poly.interval_min:.3e}, {poly.interval_max:.3e}]"
    )
    _print_result(run_fgmres(
        "FGMRES + poly(cheb)", problem.A, problem.b, poly.operator,
        setup_time_s=poly.setup_time_s, rtol=args.rtol, maxiter=args.maxiter,
        restart=args.restart,
    ))

    rational = build_rational_coarse_preconditioner(
        problem,
        poly_degree=args.poly_degree, laurent_degree=args.laurent_degree,
        max_poles_per_boundary=args.max_poles_per_boundary,
        aaa_rtol=args.aaa_rtol,
        jacobi_omega=args.jacobi_omega, rank_tol=args.rank_tol,
    )
    print(
        f"Rational coarse space: raw_cols={rational.n_raw_columns}, "
        f"rank={rational.n_rank}, aaa_poles={rational.n_poles}"
    )
    _print_result(run_fgmres(
        "FGMRES + Jacobi+rational", problem.A, problem.b, rational.operator,
        setup_time_s=rational.setup_time_s, rtol=args.rtol, maxiter=args.maxiter,
        restart=args.restart,
    ))

    if not args.skip_amg:
        A_scaled, b_scaled, _ = left_scale_system_by_diagonal(problem.A, problem.b)
        ml, amg_stats = build_amg_hierarchy(problem.A)
        amg_prec = ml.aspreconditioner(cycle=getattr(ml, "_codex_cycle", "V"))
        _print_result(run_fgmres(
            "FGMRES + PyAMG", A_scaled, b_scaled, amg_prec,
            setup_time_s=amg_stats.setup_time_s, rtol=args.rtol, maxiter=args.maxiter,
            restart=args.restart, residual_A=problem.A, residual_b=problem.b,
        ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
