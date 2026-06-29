#!/usr/bin/env python3
"""Run and plot strict GENEX slab full-workflow MMS convergence."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from genejax_refactor.validation.genex_mms import (
    GenexSlabFullWorkflowMMSConfig,
    run_genex_slab_full_workflow_mms,
)


_START_TIME = time.perf_counter()


def _progress(message: str) -> None:
    elapsed = time.perf_counter() - _START_TIME
    print(f"[{elapsed:8.1f}s] {message}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formula-root", type=Path, default=Path("audit/genex/src/mms"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("audit/output/genejax-genex-slab-full-workflow-convergence"),
    )
    parser.add_argument("--n-r", type=int, default=3)
    parser.add_argument("--n-z", type=int, default=3)
    parser.add_argument("--n-phi", type=int, default=4)
    parser.add_argument("--phi-shift-fraction", type=float, default=0.25)
    parser.add_argument("--n-vp", type=int, default=5)
    parser.add_argument("--n-mu", type=int, default=2)
    parser.add_argument("--final-time", type=float, default=0.625)
    parser.add_argument("--steps", type=int, nargs="+", default=[4, 8, 16, 32])
    parser.add_argument("--field-solver", choices=("direct", "gmg"), default="direct")
    parser.add_argument("--field-levels", type=int, default=1)
    parser.add_argument("--field-tol", type=float, default=1.0e-10)
    parser.add_argument("--field-atol", type=float, default=1.0e-12)
    parser.add_argument("--field-maxiter", type=int, default=120)
    parser.add_argument("--galerkin-rank", type=int, default=4)
    parser.add_argument("--galerkin-order", type=int, default=3)
    parser.add_argument("--galerkin-accept-tol", type=float, default=1.0e-2)
    parser.add_argument("--min-observed-order", type=float, default=3.0)
    parser.add_argument("--final-error-tol", type=float, default=1.0e-4)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _progress(
        "running full-workflow MMS "
        f"n=({args.n_r},{args.n_z},{args.n_phi}) steps={args.steps} "
        f"phi_shift={args.phi_shift_fraction} tol={args.galerkin_accept_tol}"
    )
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
            step_counts=tuple(int(step) for step in args.steps),
            field_solver=args.field_solver,
            field_levels=args.field_levels,
            field_tol=args.field_tol,
            field_atol=args.field_atol,
            field_maxiter=args.field_maxiter,
            time_schemes=("rk4", "rk4_galerkin"),
            galerkin_rank=args.galerkin_rank,
            galerkin_order=args.galerkin_order,
            galerkin_accept_tol=args.galerkin_accept_tol,
            min_observed_order=args.min_observed_order,
            final_error_tol=args.final_error_tol,
        )
    )
    _progress("full-workflow MMS complete; plotting")
    figure_path = args.output_dir / "genex_slab_full_workflow_convergence.png"
    plot_full_workflow_convergence(report, figure_path)
    report_path = args.output_dir / "full_workflow_convergence_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary_path = args.output_dir / "summary.json"
    summary = build_summary(report, figure_path, report_path)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _progress(f"wrote {figure_path}")
    _progress(f"wrote {report_path}")
    _progress(f"wrote {summary_path}")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0 if bool(report["ok"]) else 1


def plot_full_workflow_convergence(report: dict[str, Any], output: Path) -> None:
    schemes = {item["scheme"]: item for item in report["schemes"]}
    rk4 = schemes["rk4"]
    galerkin = schemes["rk4_galerkin"]
    rk4_dt = _array(rk4["dts"])
    gal_dt = _array(galerkin["dts"])
    rk4_distribution = _array(rk4["errors"])
    gal_distribution = _array(galerkin["errors"])
    rk4_field = _field_errors(rk4)
    gal_field = _field_errors(galerkin)
    fallback = _galerkin_fallback_rates(galerkin)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), constrained_layout=True)

    ax = axes[0, 0]
    _plot_convergence(ax, rk4_dt, rk4_distribution, "RK4", marker="o")
    _plot_convergence(ax, gal_dt, gal_distribution, "RK4-Galerkin", marker="s", linestyle="--")
    _plot_reference_order(ax, gal_dt, gal_distribution, order=4)
    ax.set_title("Distribution convergence")
    ax.set_xlabel(r"$\Delta t$")
    ax.set_ylabel("relative L2 error")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()

    ax = axes[0, 1]
    _plot_convergence(ax, rk4_dt, rk4_field, "RK4", marker="o")
    _plot_convergence(ax, gal_dt, gal_field, "RK4-Galerkin", marker="s", linestyle="--")
    _plot_reference_order(ax, gal_dt, gal_field, order=4)
    ax.set_title(r"Field error vs exact workflow fields")
    ax.set_xlabel(r"$\Delta t$")
    ax.set_ylabel(r"max relative L2 for $\phi,A_\parallel$")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()

    ax = axes[1, 0]
    order = np.argsort(gal_dt)
    ax.plot(gal_dt[order], fallback["overall"][order], marker="o", label="overall fallback / total")
    ax.plot(gal_dt[order], fallback["qn"][order], marker="s", label="QN fallback / attempts")
    ax.plot(gal_dt[order], fallback["ampere"][order], marker="^", label="Ampere fallback / attempts")
    ax.invert_xaxis()
    ax.set_title("RK4-Galerkin fallback rate")
    ax.set_xlabel(r"$\Delta t$")
    ax.set_ylabel("rate")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.axis("off")
    lines = [
        f"workflow: {report['workflow']}",
        f"field solver: {report['field_solver']}",
        f"phi shift fraction: {report['grid']['phi_shift_fraction']}",
        f"gate tolerance: {galerkin['reports'][-1]['field_galerkin']['accept_tol']:.2e}",
        f"RK4 observed order: {rk4['observed_order']:.3f}",
        f"RK4-Galerkin observed order: {galerkin['observed_order']:.3f}",
        f"RK4 final error: {rk4['final_error']:.3e}",
        f"RK4-Galerkin final error: {galerkin['final_error']:.3e}",
        f"ok: {report['ok']}",
    ]
    ax.text(0.0, 1.0, "\n".join(lines), va="top", family="monospace", fontsize=10)
    ax.set_title("Run summary")

    fig.suptitle("GENEX slab full-workflow MMS convergence", fontsize=14)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def build_summary(report: dict[str, Any], figure_path: Path, report_path: Path) -> dict[str, Any]:
    schemes = {item["scheme"]: item for item in report["schemes"]}
    galerkin = schemes["rk4_galerkin"]
    fallback = _galerkin_fallback_rates(galerkin)
    return {
        "schema": "genejax_refactor.validation.genex_slab_full_workflow_convergence_plot.v1",
        "ok": bool(report["ok"]),
        "figure": str(figure_path),
        "report": str(report_path),
        "step_counts": [int(value) for value in report["step_counts"]],
        "dt": [float(value) for value in galerkin["dts"]],
        "rk4_final_error": float(schemes["rk4"]["final_error"]),
        "rk4_galerkin_final_error": float(galerkin["final_error"]),
        "rk4_observed_order": float(schemes["rk4"]["observed_order"]),
        "rk4_galerkin_observed_order": float(galerkin["observed_order"]),
        "fallback_rate_overall": [float(value) for value in fallback["overall"]],
        "fallback_rate_qn": [float(value) for value in fallback["qn"]],
        "fallback_rate_ampere": [float(value) for value in fallback["ampere"]],
    }


def _field_errors(scheme: dict[str, Any]) -> np.ndarray:
    return np.asarray(
        [
            float(item["fields_vs_exact_workflow"]["max_phi_apar_relative_l2"])
            for item in scheme["reports"]
        ],
        dtype=np.float64,
    )


def _galerkin_fallback_rates(scheme: dict[str, Any]) -> dict[str, np.ndarray]:
    overall = []
    qn = []
    ampere = []
    for item in scheme["reports"]:
        stats = item["field_galerkin"]
        overall.append(float(stats["quasineutrality"]["fallback"] + stats["ampere"]["fallback"]) / float(stats["total"]))
        qn_attempts = int(stats["quasineutrality"]["approx_accepted"]) + int(stats["quasineutrality"]["fallback"])
        amp_attempts = int(stats["ampere"]["approx_accepted"]) + int(stats["ampere"]["fallback"])
        qn.append(0.0 if qn_attempts == 0 else float(stats["quasineutrality"]["fallback"]) / float(qn_attempts))
        ampere.append(0.0 if amp_attempts == 0 else float(stats["ampere"]["fallback"]) / float(amp_attempts))
    return {
        "overall": np.asarray(overall, dtype=np.float64),
        "qn": np.asarray(qn, dtype=np.float64),
        "ampere": np.asarray(ampere, dtype=np.float64),
    }


def _plot_convergence(ax, dt, error, label, *, marker, linestyle="-") -> None:
    order = np.argsort(dt)
    ax.loglog(
        np.asarray(dt, dtype=np.float64)[order],
        np.maximum(np.asarray(error, dtype=np.float64)[order], 1.0e-18),
        marker=marker,
        linestyle=linestyle,
        label=label,
    )
    ax.invert_xaxis()


def _plot_reference_order(ax, dt, error, *, order: int) -> None:
    dt = np.asarray(dt, dtype=np.float64)
    error = np.asarray(error, dtype=np.float64)
    finite = np.isfinite(dt) & np.isfinite(error) & (dt > 0.0) & (error > 0.0)
    if np.count_nonzero(finite) < 2:
        return
    dt = dt[finite]
    error = error[finite]
    ref = error[-1] * (dt / dt[-1]) ** int(order)
    ax.loglog(dt, ref, color="0.35", linestyle=":", label=rf"$O(\Delta t^{order})$")


def _array(values) -> np.ndarray:
    return np.asarray([float(value) for value in values], dtype=np.float64)


if __name__ == "__main__":
    raise SystemExit(main())
