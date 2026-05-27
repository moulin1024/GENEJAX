#!/usr/bin/env python3
"""CLI wrapper for the refactored GENEX/PARALLAX equilibrium mesh audit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from refactor.geometry.audit import parallax_mesh_audit, write_parallax_mesh_audit  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, default=Path("refactor/audit_ref/default/mesh.nc"))
    parser.add_argument("--equilibrium", type=Path, default=Path("refactor/audit_ref/default/TCV-X21.nc"))
    parser.add_argument("--params", type=Path, default=Path("refactor/audit_ref/default/params_in.txt"))
    parser.add_argument("--output", type=Path, default=Path("refactor/audit_ref/reports/parallax_audit.json"))
    parser.add_argument("--phi-index", type=int, default=0)
    parser.add_argument("--flip-z", action="store_true", default=True)
    parser.add_argument("--no-flip-z", dest="flip_z", action="store_false")
    parser.add_argument("--poloidal-field-factor", type=float, default=1.0)
    parser.add_argument("--l-ref", type=float, default=None)
    parser.add_argument("--b-ref", type=float, default=None)
    parser.add_argument("--equilibrium-l-ref-fallback", type=float, default=1.0)
    parser.add_argument("--equilibrium-b-ref-fallback", type=float, default=1.0)
    parser.add_argument(
        "--spline-degree",
        type=int,
        default=3,
        help="SciPy spline degree. PARALLAX spline_order=4 corresponds to cubic degree 3.",
    )
    parser.add_argument(
        "--spline-backend",
        choices=("scipy", "parallax-numpy"),
        default="parallax-numpy",
        help="Use SciPy RectBivariateSpline or a NumPy evaluator matching bspline-fortran.",
    )
    parser.add_argument("--rk4-substeps", type=int, default=1)
    parser.add_argument("--atol", type=float, default=1.0e-9)
    parser.add_argument("--rtol", type=float, default=0.0)
    parser.add_argument("--trace-atol", type=float, default=1.0e-9)
    parser.add_argument("--trace-rtol", type=float, default=0.0)
    parser.add_argument("--derived-atol", type=float, default=1.0e-9)
    parser.add_argument("--derived-rtol", type=float, default=0.0)
    parser.add_argument("--map-atol", type=float, default=1.0e-9)
    parser.add_argument("--map-rtol", type=float, default=0.0)
    parser.add_argument(
        "--audit-maps",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Rebuild and compare map_matrices CSR groups.",
    )
    parser.add_argument(
        "--zero-unmapped-fll",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mirror GENEX/PARALLAX zero-filled field-line lengths at unmapped points.",
    )
    return parser.parse_args()


def _print_summary(payload: dict) -> None:
    print("field comparisons:")
    for name, stats in payload["field_comparisons"].items():
        print(
            f"  {name:12s} allclose={stats['allclose']} "
            f"max_abs={stats['max_abs']:.3e} max_rel={stats['max_rel']:.3e}"
        )
    print("trace comparisons:")
    for name, stats in payload["trace_comparisons"].items():
        all_points = stats["all_points"]
        active = stats["fortran_nonzero"]
        print(
            f"  {name:12s} allclose={all_points['allclose']} "
            f"max_abs={all_points['max_abs']:.3e} max_rel={all_points['max_rel']:.3e}"
        )
        print(
            f"  {name:12s} active_allclose={active['allclose']} "
            f"active_count={active['mask_count']} "
            f"max_abs={active['max_abs']:.3e} max_rel={active['max_rel']:.3e}"
        )
    print("derived geometry comparisons:")
    for name, stats in payload["derived_comparisons"].items():
        print(
            f"  {name:16s} allclose={stats['allclose']} "
            f"max_abs={stats['max_abs']:.3e} max_rel={stats['max_rel']:.3e}"
        )
    print("map matrix comparisons:")
    for name, stats in payload["map_comparisons"].items():
        val = stats["val"]
        print(
            f"  {name:24s} allclose={stats['allclose']} "
            f"i={stats['i_exact']} j={stats['j_exact']} "
            f"nnz={stats['nnz_actual']}/{stats['nnz_expected']} "
            f"val_max_abs={val['max_abs']:.3e}"
        )
    print("parcon comparisons:")
    for name, stats in payload["parcon_comparisons"].items():
        if "exact" in stats:
            detail = f"mismatch_count={stats['mismatch_count']}"
        else:
            detail = f"max_abs={stats['max_abs']:.3e} max_rel={stats['max_rel']:.3e}"
        print(f"  {name:18s} allclose={stats['allclose']} {detail}")


def main() -> int:
    args = parse_args()
    payload = parallax_mesh_audit(
        mesh_path=args.mesh,
        equilibrium_path=args.equilibrium,
        params_path=args.params,
        phi_index=args.phi_index,
        flip_z=args.flip_z,
        poloidal_field_factor=args.poloidal_field_factor,
        l_ref=args.l_ref,
        b_ref=args.b_ref,
        equilibrium_l_ref_fallback=args.equilibrium_l_ref_fallback,
        equilibrium_b_ref_fallback=args.equilibrium_b_ref_fallback,
        spline_degree=args.spline_degree,
        spline_backend=args.spline_backend,
        rk4_substeps=args.rk4_substeps,
        atol=args.atol,
        rtol=args.rtol,
        trace_atol=args.trace_atol,
        trace_rtol=args.trace_rtol,
        derived_atol=args.derived_atol,
        derived_rtol=args.derived_rtol,
        map_atol=args.map_atol,
        map_rtol=args.map_rtol,
        audit_maps=args.audit_maps,
        zero_unmapped_fll=args.zero_unmapped_fll,
    )
    output = write_parallax_mesh_audit(payload, args.output)
    print(f"wrote {output}")
    print(f"passed={payload['passed']}")
    _print_summary(payload)
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
