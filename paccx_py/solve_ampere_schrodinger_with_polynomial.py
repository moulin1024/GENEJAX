#!/usr/bin/env python3
"""Benchmark polynomial preconditioners on the transformed Ampere problem."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pyamg
from scipy import sparse
from scipy.sparse.linalg import LinearOperator

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent / "LARS"))
    sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "LARS"))

from paccx_py.solve_from_nc import build_shifted_polynomial_preconditioner
from paccx_py.test_rational_preconditioner import (
    _estimate_polynomial_interval,
    _fit_inverse_chebyshev,
    build_polynomial_preconditioner,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--transform-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "ampere_like_schrodinger_step1",
        help="Directory containing H_schrodinger.npz and transform_data.npz.",
    )
    parser.add_argument(
        "--degrees",
        type=int,
        nargs="+",
        default=[8, 16, 24],
        help="Polynomial degrees to benchmark.",
    )
    parser.add_argument("--rtol", type=float, default=1.0e-8)
    parser.add_argument("--maxiter", type=int, default=100)
    parser.add_argument("--restart", type=int, default=40)
    parser.add_argument(
        "--poly-lambda-floor",
        type=float,
        default=1.0e-12,
        help="Positive floor used by the unshifted polynomial interval estimator.",
    )
    parser.add_argument(
        "--poly-upper-bound-method",
        choices=("power", "lanczos", "gershgorin", "eigsh"),
        default="lanczos",
    )
    parser.add_argument("--poly-power-iters", type=int, default=12)
    parser.add_argument("--poly-lanczos-steps", type=int, default=12)
    parser.add_argument("--poly-shift-margin", type=float, default=5.0e-2)
    parser.add_argument("--poly-eigsh-k", type=int, default=6)
    parser.add_argument(
        "--shifted-lower-bound-method",
        choices=("eigsh", "gershgorin"),
        default="gershgorin",
        help="How to estimate the lower spectral bound for shifted polynomial preconditioning.",
    )
    parser.add_argument(
        "--skip-rs",
        action="store_true",
        help="Skip the RS-AMG baseline.",
    )
    return parser.parse_args()


def load_problem(transform_dir: Path) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    H = sparse.load_npz(transform_dir / "H_schrodinger.npz").tocsr()
    data = np.load(transform_dir / "transform_data.npz")
    rhs = np.asarray(data["schrodinger_rhs"], dtype=np.float64)
    psi_ref = np.asarray(data["psi_ref"], dtype=np.float64)
    return H, rhs, psi_ref


def build_jacobi_preconditioner(A: sparse.csr_matrix) -> LinearOperator:
    diag = np.asarray(A.diagonal(), dtype=np.float64)
    inv = 1.0 / diag
    return LinearOperator(A.shape, matvec=lambda r: inv * np.asarray(r, dtype=np.float64), dtype=np.float64)


def build_shifted_polynomial_preconditioner_gershgorin(
    A: sparse.csr_matrix,
    *,
    degree: int,
    shift_margin: float,
    upper_bound_method: str,
    power_iters: int,
    lanczos_steps: int,
):
    from paccx_py.solve_from_nc import ShiftedPolyData
    from schrodinger.linear import left_scale_system_by_diagonal

    t0 = time.perf_counter()
    zeros = np.zeros(A.shape[0], dtype=np.float64)
    A_scaled, _, inv_diag = left_scale_system_by_diagonal(A, zeros)

    abs_rows = np.asarray(np.abs(A_scaled).sum(axis=1)).ravel()
    diag = np.asarray(A_scaled.diagonal(), dtype=np.float64)
    lmin = float(np.min(diag - (abs_rows - np.abs(diag))))
    _, lmax = _estimate_polynomial_interval(
        A_scaled,
        lambda_floor=1.0e-12,
        upper_bound_method=upper_bound_method,
        power_iters=power_iters,
        lanczos_steps=lanczos_steps,
    )
    span = max(lmax - lmin, 1.0e-12)
    shift = max(0.0, -lmin) + float(shift_margin) * span
    interval_min = lmin + shift
    interval_max = lmax + shift
    if interval_min <= 0.0:
        raise RuntimeError(
            f"Shift {shift:.3e} did not lift spectrum positive "
            f"(lmin+shift={interval_min:.3e})."
        )

    coeffs = _fit_inverse_chebyshev(degree, interval_min, interval_max)
    center = 0.5 * (interval_max + interval_min)
    radius = 0.5 * (interval_max - interval_min)
    center_minus_shift = center - shift

    def apply(vec):
        rhs = inv_diag * np.asarray(vec, dtype=np.float64)

        def apply_x(v):
            return ((A_scaled @ v) - center_minus_shift * v) / radius

        t0_v = rhs
        result = coeffs[0] * t0_v
        if coeffs.size == 1:
            return result
        t1_v = apply_x(rhs)
        result = result + coeffs[1] * t1_v
        for k in range(2, coeffs.size):
            t2_v = 2.0 * apply_x(t1_v) - t0_v
            result = result + coeffs[k] * t2_v
            t0_v, t1_v = t1_v, t2_v
        return result

    return ShiftedPolyData(
        operator=LinearOperator(A.shape, matvec=apply, dtype=np.float64),
        degree=int(degree),
        shift=float(shift),
        lmin=float(lmin),
        lmax=float(lmax),
        interval_min=float(interval_min),
        interval_max=float(interval_max),
        setup_s=float(time.perf_counter() - t0),
    )


def run_fgmres(
    label: str,
    A: sparse.csr_matrix,
    rhs: np.ndarray,
    psi_ref: np.ndarray,
    M: LinearOperator,
    *,
    setup_time_s: float,
    rtol: float,
    maxiter: int,
    restart: int,
) -> dict[str, float]:
    residuals: list[float] = []
    t0 = time.perf_counter()
    psi, info = pyamg.krylov.fgmres(
        A,
        rhs,
        M=M,
        tol=float(rtol),
        maxiter=int(maxiter),
        restart=int(restart),
        residuals=residuals,
    )
    solve_time_s = time.perf_counter() - t0
    rel_res = float(np.linalg.norm(rhs - A @ psi) / max(np.linalg.norm(rhs), 1.0e-30))
    rel_err = float(np.linalg.norm(psi - psi_ref) / max(np.linalg.norm(psi_ref), 1.0e-30))
    iters = max(len(residuals) - 1, 0)
    print(
        f"{label:24s} setup={setup_time_s:7.3f}s solve={solve_time_s:7.3f}s "
        f"iters={iters:3d} info={int(info):3d} relres={rel_res:.3e} relerr={rel_err:.3e}"
    )
    return {
        "setup_time_s": setup_time_s,
        "solve_time_s": solve_time_s,
        "iterations": float(iters),
        "info": float(info),
        "relative_residual": rel_res,
        "relative_error": rel_err,
    }


def main() -> int:
    args = parse_args()
    H, rhs, psi_ref = load_problem(args.transform_dir.resolve())
    diag = np.asarray(H.diagonal(), dtype=np.float64)
    print(
        f"Loaded transformed system: n={H.shape[0]}, nnz={H.nnz}, "
        f"diag in [{diag.min():.3e}, {diag.max():.3e}]"
    )

    jac = build_jacobi_preconditioner(H)
    run_fgmres(
        "Jacobi",
        H,
        rhs,
        psi_ref,
        jac,
        setup_time_s=0.0,
        rtol=args.rtol,
        maxiter=args.maxiter,
        restart=args.restart,
    )

    for degree in args.degrees:
        try:
            poly = build_polynomial_preconditioner(
                H,
                degree=int(degree),
                lambda_floor=float(args.poly_lambda_floor),
                upper_bound_method=args.poly_upper_bound_method,
                power_iters=int(args.poly_power_iters),
                lanczos_steps=int(args.poly_lanczos_steps),
            )
            print(
                f"  poly deg={degree}: interval=[{poly.interval_min:.3e}, {poly.interval_max:.3e}], "
                f"bound={poly.bound_method}"
            )
            run_fgmres(
                f"poly(cheb) d={degree}",
                H,
                rhs,
                psi_ref,
                poly.operator,
                setup_time_s=poly.setup_time_s,
                rtol=args.rtol,
                maxiter=args.maxiter,
                restart=args.restart,
            )
        except Exception as exc:
            print(f"poly(cheb) d={degree:2d} failed: {exc}")

        try:
            if args.shifted_lower_bound_method == "eigsh":
                spoly = build_shifted_polynomial_preconditioner(
                    H,
                    degree=int(degree),
                    shift_margin=float(args.poly_shift_margin),
                    eigsh_k=int(args.poly_eigsh_k),
                    upper_bound_method=args.poly_upper_bound_method,
                    power_iters=int(args.poly_power_iters),
                    lanczos_steps=int(args.poly_lanczos_steps),
                )
            else:
                spoly = build_shifted_polynomial_preconditioner_gershgorin(
                    H,
                    degree=int(degree),
                    shift_margin=float(args.poly_shift_margin),
                    upper_bound_method=args.poly_upper_bound_method,
                    power_iters=int(args.poly_power_iters),
                    lanczos_steps=int(args.poly_lanczos_steps),
                )
            print(
                f"  shifted({args.shifted_lower_bound_method}) deg={degree}: "
                f"lmin={spoly.lmin:.3e}, lmax={spoly.lmax:.3e}, "
                f"shift={spoly.shift:.3e}, interval=[{spoly.interval_min:.3e}, {spoly.interval_max:.3e}]"
            )
            run_fgmres(
                f"poly(shift) d={degree}",
                H,
                rhs,
                psi_ref,
                spoly.operator,
                setup_time_s=spoly.setup_s,
                rtol=args.rtol,
                maxiter=args.maxiter,
                restart=args.restart,
            )
        except Exception as exc:
            print(f"poly(shift) d={degree:2d} failed: {exc}")

    if not args.skip_rs:
        t0 = time.perf_counter()
        ml = pyamg.ruge_stuben_solver(H)
        setup_time_s = time.perf_counter() - t0
        run_fgmres(
            "RS-AMG",
            H,
            rhs,
            psi_ref,
            ml.aspreconditioner(cycle="V"),
            setup_time_s=setup_time_s,
            rtol=args.rtol,
            maxiter=args.maxiter,
            restart=args.restart,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
