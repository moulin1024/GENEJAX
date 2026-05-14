#!/usr/bin/env python3
"""Clean AAA-Lightning solve of Laplace on the paccx geometry.

Independent of the paccx Helmholtz operator, this script asks the
question: how well does the AAA + Vandermonde-Arnoldi rational basis
represent harmonic functions on the tokamak SOL/divertor domain stored
in ``paccx_py/data/multigrid.nc``? That is the quantity that decides
whether such a basis is useful as a coarse space inside a two-level
preconditioner for the full operator.

Method (Gopal-Trefethen 2019 / Costa-Trefethen 2023, multiply-connected
case):

  1. Reconstruct ``(x,y)`` from ``cart_i, cart_j, xmin, ymin, spacing_f``.
  2. For each boundary district run ``AAA(z, conj(z))``; concatenate the
     resulting poles. (Per-district AAA places dense poles near each
     piecewise-analytic segment's corners, exactly the geometric feature
     the lightning recipe is designed for.)
  3. Build the VA basis at boundary samples with polynomial degree ``p``,
     a Laurent expansion of degree ``L`` centred at the inner-hole
     centroid ``z0``, and one pole group per district.
  4. Solve the least-squares system

         u(z) = Re(f(z)) + alpha * log|z - z0|,
         f(z) ∈ span{phi_k}, phi_k = (poly + Laurent + poles)

     against a manufactured harmonic Dirichlet datum ``g(z)``.
  5. Evaluate ``u`` at every interior mesh point; compare against ``g``
     (which is harmonic on the domain, so the interior error is the
     true representation error of the basis).

Test data ``g(z)``:

  * ``log``    : ``g(z) = log|z - z0|`` — z0 the inner-hole centroid;
                 exercises the multiply-connected log term; should fit
                 to ~machine precision. Sanity check.
  * ``corner`` : ``g(z) = log|z - z_X|`` with z_X placed just outside the
                 V-notch tip (district 818). Single-valued on the
                 domain; *near*-singular near the boundary, so the basis
                 has to lean on AAA's corner-clustered poles to resolve
                 the rapid variation. This is the corner-singularity
                 stress test.

Outputs:

  * Console: pole counts per district, boundary L_inf/L_2 residual per
    district, interior representation error.
  * ``figures/aaa_lightning_diagnostic_<test>.png``: pole map, boundary
    residual, interior ``u_h``, interior error (4 panels).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import netCDF4 as nc
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import AAA

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent / "LARS"))
    sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "LARS"))

from pylars import VAevalR0, VAorthog


DISTRICT_COLORS = {
    813: "tab:red",
    817: "tab:blue",
    818: "tab:green",
    819: "tab:orange",
}


def load_geometry(data_dir: Path) -> dict:
    ds = nc.Dataset(data_dir / "multigrid.nc", "r")
    g = ds.groups["mesh_lvl_001"]
    cart_i = np.asarray(g.variables["cart_i"][:], dtype=np.int64)
    cart_j = np.asarray(g.variables["cart_j"][:], dtype=np.int64)
    district = np.asarray(g.variables["district"][:], dtype=np.int64)
    inner_idx = np.asarray(g.variables["inner_indices"][:], dtype=np.int64) - 1
    bnd_idx = np.asarray(g.variables["boundary_indices"][:], dtype=np.int64) - 1
    xmin = float(g.getncattr("xmin"))
    ymin = float(g.getncattr("ymin"))
    h = float(g.getncattr("spacing_f"))
    ds.close()
    x_all = xmin + cart_i.astype(np.float64) * h
    y_all = ymin + cart_j.astype(np.float64) * h
    return {
        "z_all": x_all + 1j * y_all,
        "district": district,
        "inner_idx": inner_idx,
        "bnd_idx": bnd_idx,
        "xmin": xmin,
        "ymin": ymin,
        "h": h,
    }


def aaa_poles_for_district(
    z_b: np.ndarray,
    *,
    rtol: float,
    max_poles: int,
    domain_centroid: complex,
    domain_radius: float,
) -> np.ndarray:
    """Run AAA on the Schwarz function ``conj(z)`` over a district.

    Filters poles by (a) finite-ness and (b) a generous magnitude bound
    around the domain — anything beyond ``100 * domain_radius`` of the
    centroid is numerical garbage, not a useful corner-singularity
    pole.
    """
    aaa = AAA(z_b, z_b.conj(), rtol=float(rtol))
    poles = np.asarray(aaa.poles(), dtype=complex)
    poles = poles[np.isfinite(poles.real) & np.isfinite(poles.imag)]
    if poles.size == 0:
        return poles
    sane = np.abs(poles - domain_centroid) < 100.0 * domain_radius
    poles = poles[sane]
    if poles.size > max_poles:
        d = np.min(np.abs(poles[:, None] - z_b[None, :]), axis=1)
        poles = poles[np.argsort(d)[:max_poles]]
    return poles


def build_real_ls_matrix(
    R0_complex: np.ndarray, log_term: np.ndarray
) -> np.ndarray:
    """Real basis for ``u = Re(f) + alpha * log|z - z0|``.

    Columns: [Re(R0) | Im(R0) | log_term]. The corresponding real
    coefficient vector then folds the imag-block sign into ``b``.
    """
    return np.column_stack([R0_complex.real, R0_complex.imag, log_term])


def manufactured_g(test: str, z: np.ndarray, *, z0: complex,
                   z_corner: complex) -> np.ndarray:
    """Pick a harmonic-on-domain Dirichlet datum to fit."""
    if test == "log":
        return np.log(np.abs(z - z0))
    if test == "corner":
        return np.log(np.abs(z - z_corner))
    raise ValueError(f"Unknown test {test!r}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data-dir", type=Path,
        default=Path(__file__).resolve().parent / "data",
    )
    p.add_argument(
        "--out-dir", type=Path,
        default=Path(__file__).resolve().parent / "figures",
    )
    p.add_argument("--test", choices=("log", "corner"), default="log")
    p.add_argument(
        "--corner-offset", type=float, default=5.0e-3,
        help="Distance (in mesh units) from the V-notch tip at which to "
             "place the external log singularity for the corner test.",
    )
    p.add_argument("--poly-degree", type=int, default=24)
    p.add_argument("--laurent-degree", type=int, default=16)
    p.add_argument("--aaa-rtol", type=float, default=1.0e-8)
    p.add_argument("--max-poles-per-district", type=int, default=24)
    p.add_argument(
        "--inner-district", type=int, default=813,
        help="District index of the inner-hole boundary.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    geom = load_geometry(args.data_dir)
    z_all = geom["z_all"]
    district = geom["district"]
    bnd_idx = geom["bnd_idx"]
    inner_idx = geom["inner_idx"]

    z_b = z_all[bnd_idx]
    d_b = district[bnd_idx]
    distinct = sorted(np.unique(d_b).tolist())
    print(f"Boundary districts: {distinct}")

    # Inner-hole centroid (for the Laurent expansion + log term).
    z_inner_b = z_b[d_b == args.inner_district]
    if z_inner_b.size == 0:
        raise RuntimeError(
            f"District {args.inner_district} not present on boundary."
        )
    z0 = complex(np.mean(z_inner_b.real), np.mean(z_inner_b.imag))
    print(f"Inner-hole centroid z0 = ({z0.real:.4f}, {z0.imag:.4f})")

    # Place an external log singularity just outside the V-notch tip
    # (district 818) for the 'corner' test. The V opens upward, so the
    # outward direction from the dome's lowest sample points DOWN into
    # the dome's interior — pick the lowest 818 sample, then push
    # ``corner_offset`` further along the local outward normal (which
    # we approximate by the displacement from the centroid of 818).
    if (d_b == 818).any():
        z_dome = z_b[d_b == 818]
        z_dome_tip = z_dome[np.argmin(z_dome.imag)]
        z_dome_centroid = complex(np.mean(z_dome.real), np.mean(z_dome.imag))
        outward = z_dome_tip - z_dome_centroid
        outward /= max(abs(outward), 1.0e-30)
        z_corner = z_dome_tip + float(args.corner_offset) * outward
    else:
        z_corner = z0
    print(
        f"External log singularity for 'corner' test: "
        f"z_X = ({z_corner.real:.4f}, {z_corner.imag:.4f}), "
        f"offset = {args.corner_offset:.3e}"
    )

    # Per-district AAA.
    centroid = complex(np.mean(z_b.real), np.mean(z_b.imag))
    rmax = float(np.max(np.abs(z_b - centroid)))
    pole_groups: list[np.ndarray] = []
    pole_owners: list[int] = []
    for v in distinct:
        zv = z_b[d_b == v]
        if zv.size < 8:
            print(f"  district {v}: too few samples ({zv.size}); skipping")
            continue
        poles = aaa_poles_for_district(
            zv,
            rtol=args.aaa_rtol,
            max_poles=args.max_poles_per_district,
            domain_centroid=centroid,
            domain_radius=rmax,
        )
        print(
            f"  district {v}: {zv.size:5d} samples → "
            f"{poles.size:3d} poles kept"
        )
        if poles.size > 0:
            pole_groups.append(poles)
            pole_owners.append(int(v))
    n_poles = sum(p.size for p in pole_groups)
    print(f"Total AAA poles: {n_poles}")

    # Build VA basis at boundary samples.
    ctrs = [z0]
    nls = [int(args.laurent_degree)]
    t0 = time.perf_counter()
    Hes = VAorthog(z_b, int(args.poly_degree),
                   Pol=pole_groups, ctrs=ctrs, nls=nls)
    R0_b = VAevalR0(z_b, Hes, Pol=pole_groups, ctrs=ctrs)
    setup_va_s = time.perf_counter() - t0
    K = int(R0_b.shape[1])
    print(
        f"VA basis: poly_deg={args.poly_degree}, laurent_deg={args.laurent_degree}, "
        f"K={K} (complex columns), setup={setup_va_s:.2f}s"
    )

    # Real LS matrix: [Re(R0) | Im(R0) | log|z - z0|].
    log_b = np.log(np.abs(z_b - z0)).reshape(-1, 1)
    A_b = build_real_ls_matrix(R0_b, log_b)
    col_norms = np.linalg.norm(A_b, axis=0)
    keep = col_norms > 1.0e-14 * col_norms.max()
    A_b_keep = A_b[:, keep]
    print(
        f"LS matrix: {A_b.shape} → kept {int(keep.sum())} columns "
        f"(dropped {int((~keep).sum())} as numerically zero)"
    )

    # Manufactured Dirichlet datum.
    g_b = manufactured_g(args.test, z_b, z0=z0, z_corner=z_corner)

    # Solve LS.
    t0 = time.perf_counter()
    c, _resid, rank, sv = np.linalg.lstsq(A_b_keep, g_b, rcond=None)
    solve_s = time.perf_counter() - t0
    cond = float(sv[0] / sv[-1]) if sv.size > 0 else float("nan")
    g_fit_b = A_b_keep @ c
    err_b = g_fit_b - g_b
    print(
        f"LS solve: {solve_s:.2f}s, rank={rank}, "
        f"sv[0]/sv[-1]={cond:.3e}"
    )
    print(
        f"Boundary residual: ||r||_inf={np.max(np.abs(err_b)):.3e}, "
        f"||r||_2/||g||_2={np.linalg.norm(err_b)/max(np.linalg.norm(g_b), 1e-30):.3e}"
    )
    for v in distinct:
        m = d_b == v
        if not m.any():
            continue
        e = err_b[m]
        print(
            f"  district {v}: n={int(m.sum()):4d}, "
            f"||r||_inf={np.max(np.abs(e)):.3e}, "
            f"rms={np.sqrt(np.mean(e**2)):.3e}"
        )

    # Evaluate at interior mesh points.
    z_int = z_all[inner_idx]
    R0_int = VAevalR0(z_int, Hes, Pol=pole_groups, ctrs=ctrs)
    log_int = np.log(np.abs(z_int - z0)).reshape(-1, 1)
    A_int = build_real_ls_matrix(R0_int, log_int)[:, keep]
    u_int = A_int @ c

    g_int = manufactured_g(args.test, z_int, z0=z0, z_corner=z_corner)
    int_err = u_int - g_int
    print(
        f"Interior representation error vs g: "
        f"||e||_inf={np.max(np.abs(int_err)):.3e}, "
        f"||e||_2/||g||_2={np.linalg.norm(int_err)/max(np.linalg.norm(g_int), 1e-30):.3e}"
    )

    # Plots.
    fig, axes = plt.subplots(1, 4, figsize=(22, 7))

    ax = axes[0]
    ax.scatter(z_int.real, z_int.imag, s=0.2, c="#dddddd", rasterized=True)
    for v in distinct:
        m = d_b == v
        if m.any():
            ax.scatter(z_b[m].real, z_b[m].imag, s=4,
                       c=DISTRICT_COLORS.get(int(v), "k"),
                       label=f"district {v} ({int(m.sum())})")
    for poles, owner in zip(pole_groups, pole_owners):
        ax.scatter(poles.real, poles.imag, s=24,
                   c=DISTRICT_COLORS.get(owner, "k"),
                   marker="x", linewidths=1.2)
    ax.plot(z0.real, z0.imag, "k*", markersize=12)
    ax.annotate("z0", (z0.real, z0.imag), textcoords="offset points",
                xytext=(6, 6), fontsize=8)
    ax.set_aspect("equal")
    ax.legend(loc="best", fontsize=8)
    ax.set_title(f"Geometry + AAA poles ({n_poles} total)")
    ax.set_xlabel("x"); ax.set_ylabel("y")

    ax = axes[1]
    vmax = max(np.max(np.abs(err_b)), 1e-30)
    sc = ax.scatter(z_b.real, z_b.imag, c=err_b, s=8,
                    vmin=-vmax, vmax=vmax, cmap="RdBu_r")
    plt.colorbar(sc, ax=ax)
    ax.set_aspect("equal")
    ax.set_title(f"Boundary residual ‖·‖∞={vmax:.2e}")
    ax.set_xlabel("x"); ax.set_ylabel("y")

    ax = axes[2]
    sc = ax.scatter(z_int.real, z_int.imag, c=u_int, s=0.4,
                    cmap="viridis", rasterized=True)
    plt.colorbar(sc, ax=ax)
    ax.set_aspect("equal")
    ax.set_title(f"Interior u_h (test={args.test})")
    ax.set_xlabel("x"); ax.set_ylabel("y")

    ax = axes[3]
    ie_max = max(np.max(np.abs(int_err)), 1e-30)
    sc = ax.scatter(z_int.real, z_int.imag, c=int_err, s=0.4,
                    vmin=-ie_max, vmax=ie_max, cmap="RdBu_r",
                    rasterized=True)
    plt.colorbar(sc, ax=ax)
    ax.set_aspect("equal")
    ax.set_title(f"Interior u_h - g ‖·‖∞={ie_max:.2e}")
    ax.set_xlabel("x"); ax.set_ylabel("y")

    plt.tight_layout()
    out_path = args.out_dir / f"aaa_lightning_diagnostic_{args.test}.png"
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
