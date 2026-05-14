#!/usr/bin/env python3
"""Sanity-check the paccx-style assembler against a manufactured solution
on a deformed-ellipse annulus.

Equation: ``-xi(x,y) div(co(x,y) grad u) + lam * u = f`` with smooth positive
``co`` and ``xi``.  Manufactured solution and right-hand side are evaluated at
every grid point.  Boundary values (Dirichlet or Neumann normal-derivative)
are also evaluated at the boundary grid points using the manufactured
solution.

Convergence expectations
------------------------
With paccx-style boundary handling the boundary equation is first-order in
``h`` (one upstream point) so the global error is O(h) for a coarse mesh,
gradually approaching O(h^2) only deep in the interior.  This test simply
verifies the assembler is consistent: the residual ``||A u_exact - b||`` at
INNER rows should be O(h^2), and the linear system should solve back to a
relative error that decreases with h.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "LARS"))

from paccx_py.field_eq import (
    BND_TYPE_DIRICHLET_ZERO,
    BND_TYPE_NEUMANN,
    build_paccx_system,
)
from schrodinger.generate_mms import SplineAnnulusParams, build_boundaries
from schrodinger.linear import solve_with_amg_bicgstab
from schrodinger.mesh import build_finest_mesh, point_coordinates


# Pick a manufactured solution that has rich derivatives but no symmetry that
# would mask bugs in the boundary handling.
ALPHA = 4.3
BETA = 3.7
GAMMA = 0.41
LAM = 5.0
CO_BASE = 1.35
CO_AX = 1.7
CO_BY = 2.1
CO_AMP = 0.18
XI_BASE = 0.95
XI_AX = 1.3
XI_BY = 1.9
XI_AMP1 = 0.10
XI_AMP2 = 0.06


def u_exact(x, y):
    return 1.0 + np.cos(ALPHA * x + GAMMA) * np.cos(BETA * y - GAMMA)


def grad_u_exact(x, y):
    ux = -ALPHA * np.sin(ALPHA * x + GAMMA) * np.cos(BETA * y - GAMMA)
    uy = -BETA * np.cos(ALPHA * x + GAMMA) * np.sin(BETA * y - GAMMA)
    return ux, uy


def lap_u_exact(x, y):
    return -(ALPHA**2 + BETA**2) * np.cos(ALPHA * x + GAMMA) * np.cos(BETA * y - GAMMA)


def co_exact(x, y):
    return CO_BASE + CO_AMP * np.cos(CO_AX * x - 0.4) * np.sin(CO_BY * y + 0.2)


def grad_co_exact(x, y):
    cx = -CO_AMP * CO_AX * np.sin(CO_AX * x - 0.4) * np.sin(CO_BY * y + 0.2)
    cy = CO_AMP * CO_BY * np.cos(CO_AX * x - 0.4) * np.cos(CO_BY * y + 0.2)
    return cx, cy


def xi_exact(x, y):
    return (
        XI_BASE
        + XI_AMP1 * np.sin(XI_AX * x + 0.1)
        + XI_AMP2 * np.cos(XI_BY * y - 0.3)
    )


def f_exact(x, y, lam=LAM):
    ux, uy = grad_u_exact(x, y)
    lap = lap_u_exact(x, y)
    co = co_exact(x, y)
    cx, cy = grad_co_exact(x, y)
    xi = xi_exact(x, y)
    diffusion = cx * ux + cy * uy + co * lap
    return -xi * diffusion + lam * u_exact(x, y)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="Show stage plots after the MMS runs.")
    parser.add_argument(
        "--save-plots",
        action="store_true",
        help="Save stage plots for each (bc, h) run.",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=Path("paccx_py/figures"),
        help="Directory used when --save-plots is set.",
    )
    return parser.parse_args()


def build_mesh(spacing: float):
    params = SplineAnnulusParams(
        spacing_f=float(spacing),
        size_neighbor=2,
        size_ghost_layer=2,
        n_boundary_samples=512,
        outer_a=0.42,
        outer_b=0.34,
        outer_eps_c=0.06,
        outer_eps_s=0.03,
        inner_a=0.18,
        inner_b=0.14,
        inner_eps_c=0.05,
        inner_eps_s=-0.025,
    )
    boundaries = build_boundaries(params)
    return build_finest_mesh(
        boundaries,
        params.spacing_f,
        params.size_neighbor,
        params.size_ghost_layer,
    )


def scatter_field(mesh, values, *, fill_value=np.nan):
    field = np.full((int(mesh.ny_f), int(mesh.nx_f)), fill_value, dtype=np.float64)
    ii = np.asarray(mesh.cart_i, dtype=np.int64) - 1
    jj = np.asarray(mesh.cart_j, dtype=np.int64) - 1
    field[jj, ii] = np.asarray(values, dtype=np.float64)
    return field


def boundary_neumann_values(system, mesh):
    """Sample inward-normal derivative of u_exact along the DISCRETE normal at
    each boundary grid point: ``(u_upstream - u_p)/d``.

    The discrete normal direction for paccx is ``-(nbx, nby)/||.||`` (inward
    is OPPOSITE to ``(nbx, nby)`` since ``(nbx, nby)`` points TOWARDS the
    inner side from the boundary location).  Wait — re-check:

    ``nbx = disc(+1,0) - disc(-1,0)``.  If +x has inner (disc=2) and -x has
    ghost (disc=0), then nbx = +2: there are inner points to the +x side.
    The discrete "upstream" walk in find_points_upstream_normal then steps
    to ``(nbx/2, ...)`` = ``(+1, ...)``, i.e. it walks INTO the domain along
    the +x direction.  So ``(nbx, nby)`` is the INWARD normal direction.

    The Neumann row equation is
        (u_upstream - u_p) / d = bval
    so ``bval`` is the directional derivative in the inward normal direction
    (i.e., ``+grad u . n_inward``).  We evaluate this analytically using the
    boundary-grid coordinates and the discrete inward normal.
    """
    bnd_idx = mesh.boundary_indices - 1
    x_b, y_b = point_coordinates(
        mesh.cart_i[bnd_idx], mesh.cart_j[bnd_idx],
        mesh.xmin, mesh.ymin, mesh.spacing_f,
    )
    ux, uy = grad_u_exact(x_b, y_b)
    nbx = system.bnd_nbx.astype(np.float64)
    nby = system.bnd_nby.astype(np.float64)
    nrm = np.hypot(nbx, nby)
    nrm = np.where(nrm > 0.0, nrm, 1.0)
    nx = nbx / nrm
    ny = nby / nrm
    return ux * nx + uy * ny


def assemble_for_bc(mesh, bc: str):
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

    if bc == "dirichlet":
        bnd_type = np.full(n_bnd, BND_TYPE_DIRICHLET_ZERO, dtype=np.int32)
        bnd_values = u_exact(x_all[bnd_idx], y_all[bnd_idx])
    elif bc == "neumann":
        bnd_type = np.full(n_bnd, BND_TYPE_NEUMANN, dtype=np.int32)
        # populate after we have the discrete normal — built inside build_paccx_system
        bnd_values = np.zeros(n_bnd, dtype=np.float64)
    else:
        raise ValueError(bc)

    system = build_paccx_system(
        mesh,
        co=co, xi=xi, lambda_=lam_arr,
        source=source,
        bnd_type_per_row=bnd_type,
        bnd_value_per_row=bnd_values,
    )

    # For Neumann: reassemble RHS with the discrete normal we just learned.
    if bc == "neumann":
        bnd_values = boundary_neumann_values(system, mesh)
        system = build_paccx_system(
            mesh,
            co=co, xi=xi, lambda_=lam_arr,
            source=source,
            bnd_type_per_row=bnd_type,
            bnd_value_per_row=bnd_values,
        )
    return system, x_all, y_all, co, xi, source, bnd_values


def run_one(spacing: float, bc: str) -> dict:
    mesh = build_mesh(spacing)
    system, x_all, y_all, co, xi, source, bnd_values = assemble_for_bc(mesh, bc)
    A, b = system.A, system.b

    u_ex = u_exact(x_all, y_all)
    inner_idx = mesh.inner_indices - 1

    # Inner-row consistency residual: should be O(h^2)
    Au = A @ u_ex
    res_inner = np.max(np.abs(Au[inner_idx] - b[inner_idx]))

    # Solve A u = b with the same BiCGSTAB + PyAMG strategy used elsewhere
    sol, _, solve_stats = solve_with_amg_bicgstab(A, b, tol=1e-10, maxiter=2000)

    err_inner = np.max(np.abs(sol[inner_idx] - u_ex[inner_idx]))
    residual_full = A @ sol - b
    xi_full = np.full(mesh.cart_i.size, np.nan, dtype=np.float64)
    xi_full[inner_idx] = xi
    return {
        "spacing": spacing,
        "n": A.shape[0],
        "n_inner": inner_idx.size,
        "n_bnd": mesh.n_points_boundary,
        "n_ghost": mesh.n_points_ghost,
        "res_inner_consistency": res_inner,
        "solve_info": solve_stats.info,
        "solve_iterations": solve_stats.iterations,
        "solve_relres": solve_stats.final_relative_residual,
        "solve_setup_time_s": solve_stats.setup_time_s,
        "solve_time_s": solve_stats.solve_time_s,
        "err_inner_solution": err_inner,
        "bc": bc,
        "mesh": mesh,
        "system": system,
        "x_all": x_all,
        "y_all": y_all,
        "co": co,
        "xi_full": xi_full,
        "source": source,
        "bnd_values": bnd_values,
        "rhs": b,
        "u_exact": u_ex,
        "solution": sol,
        "error": sol - u_ex,
        "residual_full": residual_full,
    }


def _imshow(ax, mesh, values, title: str, *, cmap="viridis", vmin=None, vmax=None):
    field = scatter_field(mesh, values)
    extent = (
        float(mesh.xmin),
        float(mesh.xmin + (mesh.nx_f - 1) * mesh.spacing_f),
        float(mesh.ymin),
        float(mesh.ymin + (mesh.ny_f - 1) * mesh.spacing_f),
    )
    im = ax.imshow(
        field,
        origin="lower",
        extent=extent,
        cmap=cmap,
        aspect="equal",
        interpolation="nearest",
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_title(title)
    return im


def make_stage_figure(result: dict, *, output_path: Path | None = None, show: bool = False) -> None:
    mesh = result["mesh"]
    system = result["system"]
    pinfo_field = np.asarray(mesh.pinfo, dtype=np.float64)
    bnd_mask = np.zeros(mesh.cart_i.size, dtype=np.float64)
    bnd_mask[np.asarray(mesh.boundary_indices, dtype=np.int32) - 1] = 1.0

    fig, axes = plt.subplots(3, 3, figsize=(16, 14), constrained_layout=True)
    fig.suptitle(
        f"paccx MMS stages | bc={result['bc']} | h={result['spacing']:.2e} | "
        f"info={result['solve_info']} | iters={result['solve_iterations']} | "
        f"relres={result['solve_relres']:.2e} | inner error={result['err_inner_solution']:.3e}"
    )

    im = _imshow(axes[0, 0], mesh, pinfo_field, "Point Classification", cmap="viridis", vmin=1.0, vmax=3.0)
    fig.colorbar(im, ax=axes[0, 0], shrink=0.85)
    xb = result["x_all"][mesh.boundary_indices - 1]
    yb = result["y_all"][mesh.boundary_indices - 1]
    nbx = np.asarray(system.bnd_nbx, dtype=np.float64)
    nby = np.asarray(system.bnd_nby, dtype=np.float64)
    nrm = np.hypot(nbx, nby)
    nrm = np.where(nrm > 0.0, nrm, 1.0)
    axes[0, 0].quiver(xb, yb, nbx / nrm, nby / nrm, color="white", scale=20.0, width=0.004)

    im = _imshow(axes[0, 1], mesh, result["co"], "Coefficient co")
    fig.colorbar(im, ax=axes[0, 1], shrink=0.85)
    im = _imshow(axes[0, 2], mesh, result["xi_full"], "Coefficient xi (inner rows)")
    fig.colorbar(im, ax=axes[0, 2], shrink=0.85)

    im = _imshow(axes[1, 0], mesh, result["source"], "Source f")
    fig.colorbar(im, ax=axes[1, 0], shrink=0.85)
    im = _imshow(axes[1, 1], mesh, result["u_exact"], "Exact Solution")
    fig.colorbar(im, ax=axes[1, 1], shrink=0.85)
    im = _imshow(axes[1, 2], mesh, result["solution"], "Numerical Solution")
    fig.colorbar(im, ax=axes[1, 2], shrink=0.85)

    err = result["error"]
    res = result["residual_full"]
    im = _imshow(
        axes[2, 0],
        mesh,
        err,
        "Pointwise Error",
        cmap="coolwarm",
        vmin=-np.nanmax(np.abs(err)),
        vmax=np.nanmax(np.abs(err)),
    )
    fig.colorbar(im, ax=axes[2, 0], shrink=0.85)
    im = _imshow(
        axes[2, 1],
        mesh,
        res,
        "Algebraic Residual A u - b",
        cmap="coolwarm",
        vmin=-np.nanmax(np.abs(res)),
        vmax=np.nanmax(np.abs(res)),
    )
    fig.colorbar(im, ax=axes[2, 1], shrink=0.85)
    im = _imshow(axes[2, 2], mesh, bnd_mask, "Boundary Point Mask", cmap="magma", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=axes[2, 2], shrink=0.85)

    for ax in axes[-1, :]:
        ax.set_xlabel("R / x")
    for ax in axes[:, 0]:
        ax.set_ylabel("Z / y")

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180)
    if show:
        plt.show()
    plt.close(fig)


def main() -> int:
    args = parse_args()
    print("paccx-style assembler MMS check (deformed-ellipse annulus, -xi div(co grad u) + lambda u = f)")
    print(
        f"manufactured: u = 1 + cos({ALPHA}x+{GAMMA}) cos({BETA}y-{GAMMA}); "
        f"lambda = {LAM}"
    )
    print(
        "coefficients: "
        f"co = {CO_BASE} + {CO_AMP} cos({CO_AX}x-0.4) sin({CO_BY}y+0.2), "
        f"xi = {XI_BASE} + {XI_AMP1} sin({XI_AX}x+0.1) + {XI_AMP2} cos({XI_BY}y-0.3)"
    )
    print()
    for bc in ("dirichlet", "neumann"):
        print(f"--- {bc} ---")
        last_err = None
        for h in (3.2e-2, 1.6e-2, 8e-3, 4e-3, 2e-3, 1e-3):
            r = run_one(h, bc)
            ratio = (
                f"  ratio={last_err / r['err_inner_solution']:.2f}"
                if last_err is not None else ""
            )
            print(
                f"h={h:.2e}  n={r['n']:5d} "
                f"(inner={r['n_inner']:4d}, bnd={r['n_bnd']:4d}, "
                f"ghost={r['n_ghost']:4d})  "
                f"|Au_ex - b|_inn = {r['res_inner_consistency']:.3e}  "
                f"|u - u_ex|_inn = {r['err_inner_solution']:.3e}  "
                f"info={r['solve_info']:4d}  iters={r['solve_iterations']:4d}  "
                f"relres={r['solve_relres']:.3e}"
                f"{ratio}"
            )
            last_err = r["err_inner_solution"]
            if args.plot or args.save_plots:
                output_path = None
                if args.save_plots:
                    output_path = args.save_dir / f"paccx_mms_{bc}_h_{h:.0e}.png"
                make_stage_figure(r, output_path=output_path, show=args.plot)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
