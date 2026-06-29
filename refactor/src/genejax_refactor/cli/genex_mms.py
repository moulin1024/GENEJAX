"""Run the GENEX slab MMS physics sanity check in GeneJAX."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from genejax_refactor.validation.genex_mms import (
    GenexSlabFieldMMSConfig,
    GenexSlabFullWorkflowMMSConfig,
    GenexSlabMMSConfig,
    run_genex_slab_full_workflow_mms,
    run_genex_slab_field_mms,
    run_genex_slab_mms,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formula-root", type=Path, default=Path("audit/genex/src/mms"))
    parser.add_argument(
        "--field-solver-mms",
        action="store_true",
        help="Run the real field-solver MMS instead of the RK source-injection sanity check.",
    )
    parser.add_argument(
        "--full-workflow-mms",
        action="store_true",
        help="Run the RK4 discrete full-workflow MMS source path.",
    )
    parser.add_argument("--n-r", type=int, default=6)
    parser.add_argument("--n-z", type=int, default=6)
    parser.add_argument("--n-phi", type=int, default=8)
    parser.add_argument(
        "--phi-shift-fraction",
        type=float,
        default=0.25,
        help="Shift the periodic toroidal MMS grid by this fraction of one cell.",
    )
    parser.add_argument("--n-vp", type=int, default=8)
    parser.add_argument("--n-mu", type=int, default=4)
    parser.add_argument("--final-time", type=float, default=0.625)
    parser.add_argument("--steps", type=int, nargs="+", default=[10, 20, 40])
    parser.add_argument(
        "--time-schemes",
        choices=("rk4", "rk4_galerkin"),
        nargs="+",
        default=["rk4"],
        help="Full-workflow MMS time schemes to run.",
    )
    parser.add_argument("--galerkin-rank", type=int, default=4)
    parser.add_argument("--galerkin-order", type=int, default=3)
    parser.add_argument("--galerkin-accept-tol", type=float, default=1.0e-2)
    parser.add_argument("--galerkin-error-scale-floor", type=float, default=1.0)
    parser.add_argument("--min-observed-order", type=float, default=3.65)
    parser.add_argument("--final-error-tol", type=float, default=5.0e-7)
    parser.add_argument("--field-n-values", type=int, nargs="+", default=[12, 24, 48])
    parser.add_argument("--field-levels", type=int, default=1)
    parser.add_argument("--field-time", type=float, default=0.1375)
    parser.add_argument("--field-solver", choices=("direct", "gmg"), default="direct")
    parser.add_argument("--field-tol", type=float, default=1.0e-10)
    parser.add_argument("--field-atol", type=float, default=1.0e-12)
    parser.add_argument("--field-maxiter", type=int, default=120)
    parser.add_argument("--field-error-tol", type=float, default=2.5e-2)
    parser.add_argument("--field-min-observed-order", type=float, default=1.5)
    parser.add_argument("--report", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.full_workflow_mms and args.field_solver_mms:
        raise ValueError("--full-workflow-mms and --field-solver-mms are mutually exclusive")
    if args.full_workflow_mms:
        report = run_genex_slab_full_workflow_mms(
            GenexSlabFullWorkflowMMSConfig(
                formula_root=args.formula_root,
                n_r=args.n_r,
                n_z=args.n_z,
                n_phi=args.n_phi,
                phi_shift_fraction=args.phi_shift_fraction,
                n_vp=args.n_vp,
                n_mu=args.n_mu,
                final_time=args.final_time,
                step_counts=tuple(args.steps),
                field_solver=args.field_solver,
                field_levels=args.field_levels,
                field_tol=args.field_tol,
                field_atol=args.field_atol,
                field_maxiter=args.field_maxiter,
                time_schemes=tuple(args.time_schemes),
                galerkin_rank=args.galerkin_rank,
                galerkin_order=args.galerkin_order,
                galerkin_accept_tol=args.galerkin_accept_tol,
                galerkin_error_scale_floor=args.galerkin_error_scale_floor,
                min_observed_order=args.min_observed_order,
                final_error_tol=args.final_error_tol,
            )
        )
    elif args.field_solver_mms:
        report = run_genex_slab_field_mms(
            GenexSlabFieldMMSConfig(
                formula_root=args.formula_root,
                n_values=tuple(args.field_n_values),
                n_phi=args.n_phi,
                phi_shift_fraction=args.phi_shift_fraction,
                levels=args.field_levels,
                t=args.field_time,
                solver=args.field_solver,
                tol=args.field_tol,
                atol=args.field_atol,
                maxiter=args.field_maxiter,
                solution_error_tol=args.field_error_tol,
                min_observed_order=args.field_min_observed_order,
            )
        )
    else:
        report = run_genex_slab_mms(
            GenexSlabMMSConfig(
                formula_root=args.formula_root,
                n_r=args.n_r,
                n_z=args.n_z,
                n_phi=args.n_phi,
                phi_shift_fraction=args.phi_shift_fraction,
                n_vp=args.n_vp,
                n_mu=args.n_mu,
                final_time=args.final_time,
                step_counts=tuple(args.steps),
                galerkin_rank=args.galerkin_rank,
                galerkin_order=args.galerkin_order,
                galerkin_accept_tol=args.galerkin_accept_tol,
                galerkin_error_scale_floor=args.galerkin_error_scale_floor,
                min_observed_order=args.min_observed_order,
                final_error_tol=args.final_error_tol,
            )
        )
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0 if bool(report["ok"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
