#!/usr/bin/env python3
"""Plot strict full-workflow GENEX slab MMS trajectory diagnostics."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from genejax_refactor.numerics.time_integration import RK4_3_8
from genejax_refactor.runtime import RuntimePlan
from genejax_refactor.state import DynamicState
from genejax_refactor.timestep import ExternalStageSources
from genejax_refactor.timestep.direct_runner import step_direct_case
from genejax_refactor.timestep.sectioned_runner import SectionedRk4Runner
from genejax_refactor.validation.genex_mms import (
    GenexSlabFullWorkflowMMSConfig,
    _GenexSlabFullWorkflowMMSDriver,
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
        default=Path("audit/output/genejax-genex-slab-full-workflow-trajectory"),
    )
    parser.add_argument("--n-r", type=int, default=3)
    parser.add_argument("--n-z", type=int, default=3)
    parser.add_argument("--n-phi", type=int, default=4)
    parser.add_argument("--phi-shift-fraction", type=float, default=0.25)
    parser.add_argument("--n-vp", type=int, default=5)
    parser.add_argument("--n-mu", type=int, default=2)
    parser.add_argument("--final-time", type=float, default=0.625)
    parser.add_argument("--trajectory-steps", type=int, default=32)
    parser.add_argument("--convergence-steps", type=int, nargs="+", default=[4, 8, 16, 32])
    parser.add_argument("--field-solver", choices=("direct", "gmg"), default="direct")
    parser.add_argument("--field-levels", type=int, default=1)
    parser.add_argument("--field-tol", type=float, default=1.0e-10)
    parser.add_argument("--field-atol", type=float, default=1.0e-12)
    parser.add_argument("--field-maxiter", type=int, default=120)
    parser.add_argument("--galerkin-rank", type=int, default=4)
    parser.add_argument("--galerkin-order", type=int, default=3)
    parser.add_argument("--galerkin-accept-tol", type=float, default=1.0e-1)
    parser.add_argument("--min-observed-order", type=float, default=3.0)
    parser.add_argument("--final-error-tol", type=float, default=1.0e-4)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = GenexSlabFullWorkflowMMSConfig(
        formula_root=args.formula_root,
        n_r=args.n_r,
        n_z=args.n_z,
        n_phi=args.n_phi,
        phi_shift_fraction=args.phi_shift_fraction,
        n_vp=args.n_vp,
        n_mu=args.n_mu,
        final_time=args.final_time,
        step_counts=tuple(int(step) for step in args.convergence_steps),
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
    _progress(
        "running full-workflow trajectories "
        f"steps={args.trajectory_steps} convergence={args.convergence_steps} "
        f"tol={args.galerkin_accept_tol}"
    )
    driver = _GenexSlabFullWorkflowMMSDriver(config)
    rk4 = run_full_workflow_trajectory(driver, config, scheme="rk4", step_count=int(args.trajectory_steps))
    galerkin = run_full_workflow_trajectory(
        driver,
        config,
        scheme="rk4_galerkin",
        step_count=int(args.trajectory_steps),
    )

    _progress("running full-workflow time convergence")
    convergence = run_genex_slab_full_workflow_mms(config)
    figure_path = args.output_dir / "genex_slab_full_workflow_trajectory.png"
    plot_full_workflow_trajectory(rk4, galerkin, convergence, figure_path)
    npz_path = args.output_dir / "genex_slab_full_workflow_trajectory.npz"
    save_npz(npz_path, rk4, galerkin, convergence)
    summary = build_summary(config, rk4, galerkin, convergence, figure_path, npz_path)
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _progress(f"wrote {figure_path}")
    _progress(f"wrote {npz_path}")
    _progress(f"wrote {summary_path}")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0 if bool(summary["ok"]) else 1


def run_full_workflow_trajectory(
    driver: _GenexSlabFullWorkflowMMSDriver,
    config: GenexSlabFullWorkflowMMSConfig,
    *,
    scheme: str,
    step_count: int,
) -> dict[str, Any]:
    if scheme not in {"rk4", "rk4_galerkin"}:
        raise ValueError(f"unsupported scheme: {scheme}")
    _progress(f"trajectory {scheme}: starting {step_count} steps")
    state = _initial_state(driver)
    dt = float(config.final_time) / float(step_count)
    plan = RuntimePlan(
        static_model=driver.static_model,
        dt=dt,
        stage_source_provider=_source_provider(driver),
    )
    stepper = None
    if scheme == "rk4_galerkin":
        stepper = SectionedRk4Runner(driver.static_model, tableau=RK4_3_8)
        stepper.experimental_qn_galerkin = True
        stepper.experimental_ampere_cheb = True
        stepper.qn_galerkin_rank = int(config.galerkin_rank)
        stepper.qn_galerkin_order = int(config.galerkin_order)
        stepper.qn_galerkin_accept_tol = float(config.galerkin_accept_tol)
        stepper.ampere_cheb_rank = int(config.galerkin_rank)
        stepper.ampere_galerkin_order = int(config.galerkin_order)
        stepper.ampere_cheb_accept_tol = float(config.galerkin_accept_tol)

    phi_index, mesh_index = _select_representative_phi_probe(driver)
    _progress(f"trajectory {scheme}: representative phi probe phi_index={phi_index} mesh_index={mesh_index}")
    history = _empty_history()
    _record_endpoint(history, driver, state, phi_index=phi_index, mesh_index=mesh_index)
    progress_stride = max(1, step_count // 8)
    for step in range(step_count):
        result = step_direct_case(plan, state) if stepper is None else stepper.step(plan, state)
        state = replace(result.state, time=float((step + 1) * dt), step=step + 1)
        _record_endpoint(history, driver, state, phi_index=phi_index, mesh_index=mesh_index)
        if (step + 1) % progress_stride == 0 or step + 1 == step_count:
            _progress(f"trajectory {scheme}: {step + 1}/{step_count}")
    out = {name: np.asarray(values) for name, values in history.items()}
    out["scheme"] = scheme
    out["phi_index"] = int(phi_index)
    out["mesh_index"] = int(mesh_index)
    if stepper is not None:
        out["galerkin_events"] = list(stepper.galerkin_events)
        out["galerkin_stats"] = {
            "quasineutrality": dict(stepper.qn_galerkin_stats),
            "ampere": dict(stepper.ampere_cheb_stats),
        }
    else:
        out["galerkin_events"] = []
        out["galerkin_stats"] = None
    return out


def _initial_state(driver: _GenexSlabFullWorkflowMMSDriver) -> DynamicState:
    initial_distribution = driver.exact_distribution_full(0.0)
    initial_field_source, _initial_ohm_source, _initial_kinetic_source = driver.sources(0.0)
    initial_fields = driver.solve_fields(0.0, initial_distribution, field_source=initial_field_source)
    initial_fields = replace(initial_fields, epar=driver._exact_fields_on_field_mesh(0.0).epar)
    return DynamicState(
        time=0.0,
        step=0,
        distribution=initial_distribution,
        fields=initial_fields,
    )


def _source_provider(driver: _GenexSlabFullWorkflowMMSDriver):
    def provider(context):
        field_source, ohm_source, kinetic_source = driver.sources(float(context.stage_time))
        return ExternalStageSources(
            maxwell=field_source,
            ohm=ohm_source,
            kinetic=None if context.is_endpoint else kinetic_source,
        )

    return provider


def _select_representative_phi_probe(driver: _GenexSlabFullWorkflowMMSDriver) -> tuple[int, int]:
    field_source, _ohm_source, _kinetic_source = driver.sources(0.0)
    exact_fields = driver.solve_fields(
        0.0,
        driver.exact_distribution_full(0.0),
        field_source=field_source,
    )
    phi = np.asarray(exact_fields.phi, dtype=np.float64)[:, driver.inner0]
    flat_index = int(np.argmax(np.abs(phi)))
    phi_index, inner_position = np.unravel_index(flat_index, phi.shape)
    return int(phi_index), int(driver.inner0[int(inner_position)])


def _empty_history() -> dict[str, list[float]]:
    return {
        "time": [],
        "phi": [],
        "exact_phi": [],
        "phi_abs_error": [],
        "phi_relative_error": [],
        "distribution_relative_error": [],
        "field_relative_error": [],
    }


def _record_endpoint(
    history: dict[str, list[float]],
    driver: _GenexSlabFullWorkflowMMSDriver,
    state: DynamicState,
    *,
    phi_index: int,
    mesh_index: int,
) -> None:
    t = float(state.time)
    field_source, _ohm_source, _kinetic_source = driver.sources(t)
    exact_distribution = driver.exact_distribution_full(t)
    exact_fields = driver.solve_fields(t, exact_distribution, field_source=field_source)
    exact_phi = float(np.asarray(exact_fields.phi)[phi_index, mesh_index])
    phi = float(np.asarray(state.fields.phi)[phi_index, mesh_index])
    field_error = _relative_l2_pair(state.fields.phi, exact_fields.phi)
    distribution_error = _relative_l2_pair(
        driver.compact_distribution(np.asarray(state.distribution)),
        driver.mms.exact_distribution(t),
    )
    history["time"].append(t)
    history["phi"].append(phi)
    history["exact_phi"].append(exact_phi)
    history["phi_abs_error"].append(abs(phi - exact_phi))
    history["phi_relative_error"].append(abs(phi - exact_phi) / max(abs(exact_phi), 1.0))
    history["distribution_relative_error"].append(distribution_error)
    history["field_relative_error"].append(field_error)


def plot_full_workflow_trajectory(
    rk4: dict[str, Any],
    galerkin: dict[str, Any],
    convergence: dict[str, Any],
    output: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.5), constrained_layout=True)

    ax = axes[0, 0]
    ax.plot(rk4["time"], rk4["exact_phi"], color="black", linewidth=1.0, label="exact workflow")
    ax.plot(rk4["time"], rk4["phi"], label="RK4", alpha=0.8)
    ax.plot(galerkin["time"], galerkin["phi"], linestyle="--", label="RK4-Galerkin")
    ax.set_title(r"Representative $\phi$")
    ax.set_xlabel("t")
    ax.set_ylabel(r"$\phi$")
    ax.grid(True, alpha=0.25)
    ax.legend()

    ax = axes[0, 1]
    ax.semilogy(rk4["time"], np.maximum(rk4["phi_abs_error"], 1.0e-18), label="RK4")
    ax.semilogy(
        galerkin["time"],
        np.maximum(galerkin["phi_abs_error"], 1.0e-18),
        linestyle="--",
        label="RK4-Galerkin",
    )
    ax.set_title(r"Representative $\phi$ MMS error")
    ax.set_xlabel("t")
    ax.set_ylabel(r"$|\phi-\phi_{\mathrm{workflow}}|$")
    ax.grid(True, alpha=0.25)
    ax.legend()

    ax = axes[1, 0]
    _plot_events(ax, galerkin["galerkin_events"])
    ax.set_title("Actual Galerkin field decision by RK stage")
    ax.set_xlabel("stage t")
    ax.set_ylabel("gate relative residual")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    schemes = {item["scheme"]: item for item in convergence["schemes"]}
    _plot_convergence(ax, schemes["rk4"], marker="o", label="RK4")
    _plot_convergence(ax, schemes["rk4_galerkin"], marker="s", label="RK4-Galerkin", linestyle="--")
    _plot_reference(ax, schemes["rk4_galerkin"])
    ax.set_title("Full-workflow time convergence")
    ax.set_xlabel(r"$\Delta t$")
    ax.set_ylabel("distribution relative L2 error")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)

    fig.suptitle("GENEX slab MMS full-workflow trajectory", fontsize=14)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_events(ax, events: list[dict[str, Any]]) -> None:
    if not events:
        ax.text(0.5, 0.5, "No Galerkin events recorded", ha="center", va="center")
        return
    styles = {
        "exact": ("tab:blue", ".", "exact refresh"),
        "accepted": ("tab:green", ".", "accepted"),
        "fallback": ("tab:red", "x", "fallback"),
        "gmg_initial_guess": ("tab:purple", "^", "GMG initial guess"),
    }
    equations = {"quasineutrality": 0.96, "ampere": 1.04}
    for decision, (color, marker, label) in styles.items():
        xs = []
        ys = []
        for event in events:
            if event["decision"] != decision:
                continue
            xs.append(float(event["time"]) * equations.get(str(event["equation"]), 1.0))
            ys.append(max(float(event["relative"]), 1.0e-18))
        if xs:
            ax.semilogy(xs, ys, linestyle="none", marker=marker, color=color, label=label, markersize=5)


def _plot_convergence(ax, scheme: dict[str, Any], *, marker: str, label: str, linestyle: str = "-") -> None:
    dt = np.asarray(scheme["dts"], dtype=np.float64)
    error = np.maximum(np.asarray(scheme["errors"], dtype=np.float64), 1.0e-18)
    order = np.argsort(dt)
    ax.loglog(dt[order], error[order], marker=marker, linestyle=linestyle, label=label)
    ax.invert_xaxis()


def _plot_reference(ax, scheme: dict[str, Any]) -> None:
    dt = np.asarray(scheme["dts"], dtype=np.float64)
    error = np.asarray(scheme["errors"], dtype=np.float64)
    if dt.size < 2:
        return
    ref = error[-1] * (dt / dt[-1]) ** 4
    ax.loglog(dt, ref, color="0.35", linestyle=":", label=r"$O(\Delta t^4)$")


def save_npz(path: Path, rk4: dict[str, Any], galerkin: dict[str, Any], convergence: dict[str, Any]) -> None:
    schemes = {item["scheme"]: item for item in convergence["schemes"]}
    np.savez(
        path,
        rk4_time=rk4["time"],
        rk4_phi=rk4["phi"],
        rk4_exact_phi=rk4["exact_phi"],
        rk4_phi_abs_error=rk4["phi_abs_error"],
        galerkin_time=galerkin["time"],
        galerkin_phi=galerkin["phi"],
        galerkin_exact_phi=galerkin["exact_phi"],
        galerkin_phi_abs_error=galerkin["phi_abs_error"],
        convergence_dt=np.asarray(schemes["rk4_galerkin"]["dts"], dtype=np.float64),
        convergence_rk4_error=np.asarray(schemes["rk4"]["errors"], dtype=np.float64),
        convergence_galerkin_error=np.asarray(schemes["rk4_galerkin"]["errors"], dtype=np.float64),
    )


def build_summary(
    config: GenexSlabFullWorkflowMMSConfig,
    rk4: dict[str, Any],
    galerkin: dict[str, Any],
    convergence: dict[str, Any],
    figure_path: Path,
    npz_path: Path,
) -> dict[str, Any]:
    events = galerkin["galerkin_events"]
    fallback_count = sum(1 for event in events if event["decision"] == "fallback")
    accepted_count = sum(1 for event in events if event["decision"] == "accepted")
    exact_count = sum(1 for event in events if event["decision"] == "exact")
    return {
        "schema": "genejax_refactor.validation.genex_slab_full_workflow_trajectory_plot.v1",
        "ok": bool(convergence["ok"]),
        "figure": str(figure_path),
        "npz": str(npz_path),
        "final_time": float(config.final_time),
        "trajectory_steps": int(rk4["time"].size - 1),
        "representative_phi_probe": {
            "phi_index": int(rk4["phi_index"]),
            "mesh_index": int(rk4["mesh_index"]),
        },
        "grid": {
            "n_r": int(config.n_r),
            "n_z": int(config.n_z),
            "n_phi": int(config.n_phi),
            "phi_shift_fraction": float(config.phi_shift_fraction),
            "n_vp": int(config.n_vp),
            "n_mu": int(config.n_mu),
        },
        "galerkin_accept_tol": float(config.galerkin_accept_tol),
        "rk4_final_distribution_relative_error": float(rk4["distribution_relative_error"][-1]),
        "rk4_galerkin_final_distribution_relative_error": float(galerkin["distribution_relative_error"][-1]),
        "rk4_final_phi_abs_error": float(rk4["phi_abs_error"][-1]),
        "rk4_galerkin_final_phi_abs_error": float(galerkin["phi_abs_error"][-1]),
        "galerkin_events": {
            "total": int(len(events)),
            "exact": int(exact_count),
            "accepted": int(accepted_count),
            "fallback": int(fallback_count),
            "fallback_rate": 0.0 if not events else float(fallback_count) / float(len(events)),
        },
        "convergence": {
            "rk4_final_error": float(convergence["schemes"][0]["final_error"]),
            "rk4_galerkin_final_error": float(convergence["schemes"][1]["final_error"]),
            "rk4_observed_order": float(convergence["schemes"][0]["observed_order"]),
            "rk4_galerkin_observed_order": float(convergence["schemes"][1]["observed_order"]),
        },
    }


def _relative_l2_pair(candidate, reference) -> float:
    candidate = np.asarray(candidate, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    return float(np.linalg.norm((candidate - reference).ravel()) / max(np.linalg.norm(reference.ravel()), 1.0e-300))


if __name__ == "__main__":
    raise SystemExit(main())
