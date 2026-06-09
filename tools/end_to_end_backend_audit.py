#!/usr/bin/env python
"""Run end-to-end NumPy/CPU and CuPy/GPU audit lanes.

The harness compares two GENEJAX preprocessing/runtime lanes against the same
GENEX reference directory:

* NumPy mesh + NumPy initial restart + JAX CPU timestep
* CuPy mesh + CuPy initial restart + JAX GPU timestep

It writes per-step audit/profile products plus a compact JSON/Markdown summary.
Run it from an environment that has the requested CPU/GPU dependencies loaded.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class AuditLane:
    name: str
    mesh_backend: str
    restart_implementation: str
    jax_platform: str
    mesh_spline_backend: str
    audit_spline_backend: str


LANES = (
    AuditLane(
        name="numpy_cpu",
        mesh_backend="numpy",
        restart_implementation="numpy",
        jax_platform="cpu",
        mesh_spline_backend="parallax-numpy",
        audit_spline_backend="parallax-numpy",
    ),
    AuditLane(
        name="cupy_gpu",
        mesh_backend="cupy",
        restart_implementation="cupy",
        jax_platform="cuda",
        mesh_spline_backend="parallax-cupy",
        audit_spline_backend="parallax-numpy",
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("run_genex"))
    parser.add_argument("--params", type=Path, default=None)
    parser.add_argument("--equilibrium", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--markdown-output", type=Path, default=None)
    parser.add_argument("--prefix", default="e2e")
    parser.add_argument("--rk4-substeps", type=int, default=1)
    parser.add_argument("--n-levels", type=int, default=5)
    parser.add_argument(
        "--field-solver",
        choices=("direct", "multigrid"),
        default="multigrid",
    )
    parser.add_argument(
        "--ohms-law-backend",
        choices=("direct", "multigrid"),
        default="multigrid",
    )
    parser.add_argument("--iterative-tol", type=float, default=1.0e-10)
    parser.add_argument("--iterative-atol", type=float, default=1.0e-12)
    parser.add_argument("--iterative-maxiter", type=int, default=15)
    parser.add_argument("--refresh-genex", action="store_true")
    parser.add_argument("--genex-run-script", type=Path, default=None)
    parser.add_argument("--refresh-stage-dumps", action="store_true")
    parser.add_argument("--genex-bin", type=Path, default=Path("audit/build/genex/bin/genex"))
    parser.add_argument("--genex-mpi-ranks", type=int, default=1)
    parser.add_argument(
        "--runtime-audit",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run the existing one-step GENEX audit. This path is currently direct-solver based.",
    )
    parser.add_argument("--field-solver-audit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--stage-audit", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stage-atol", type=float, default=1.0e-9)
    parser.add_argument("--stage-rtol", type=float, default=0.0)
    parser.add_argument("--profile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--profile-warmup-steps", type=int, default=1)
    parser.add_argument("--profile-steps", type=int, default=3)
    parser.add_argument("--no-compile-cache", action="store_true")
    parser.add_argument(
        "--stop-after",
        choices=("mesh", "restart", "field-solver", "runtime", "stage", "profile"),
        default=None,
        help="Diagnostic escape hatch for partial runs.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = args.run_dir
    params = args.params or run_dir / "params_in.txt"
    equilibrium = args.equilibrium or run_dir / "TCV-X21.nc"
    output = args.output or run_dir / f"{args.prefix}_backend_audit_summary.json"
    markdown_output = args.markdown_output or run_dir / f"{args.prefix}_backend_audit_summary.md"

    _require_file(params, "params")
    _require_file(equilibrium, "equilibrium")
    run_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "schema": "genejax.audit.end_to_end_backend_comparison.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "root": str(ROOT),
        "run_dir": str(run_dir),
        "params": str(params),
        "equilibrium": str(equilibrium),
        "rk4_substeps": int(args.rk4_substeps),
        "mesh_layout": "legacy",
        "field_solver": args.field_solver,
        "ohms_law_backend": args.ohms_law_backend,
        "n_levels": int(args.n_levels),
        "reference": {},
        "lanes": {},
        "comparison": {},
    }

    if args.refresh_genex:
        report["reference"]["genex_run"] = _refresh_genex_reference(args, run_dir)

    if args.refresh_stage_dumps:
        report["reference"]["genex_stage_dumps"] = _refresh_genex_stage_dumps(args, run_dir, params)

    for lane in LANES:
        print(f"\n=== {lane.name} ===", flush=True)
        lane_report = _run_lane(args, lane, run_dir, params, equilibrium)
        report["lanes"][lane.name] = lane_report

    report["comparison"] = _comparison(report["lanes"])
    _write_json(output, report)
    markdown_output.write_text(_markdown_summary(report), encoding="utf-8")
    print(f"\nwrote {output}")
    print(f"wrote {markdown_output}")
    return 0 if _all_passed(report) else 1


def _run_lane(
    args: argparse.Namespace,
    lane: AuditLane,
    run_dir: Path,
    params: Path,
    equilibrium: Path,
) -> dict[str, Any]:
    prefix = f"{args.prefix}_{lane.name}"
    mesh = run_dir / f"{prefix}_mesh.nc"
    mesh_audit = run_dir / f"{prefix}_mesh_audit.json"
    restart = run_dir / f"{prefix}_initial_restart.h5"
    runtime_audit = run_dir / f"{prefix}_runtime_audit.json"
    stage_audit = run_dir / f"{prefix}_stage_audit.json"
    qn_gmg_audit = run_dir / f"{prefix}_field_solver_gmg_quasineutrality.json"
    amp_gmg_audit = run_dir / f"{prefix}_field_solver_gmg_ampere.json"
    profile_output = run_dir / f"{prefix}_jax_profile.json"

    report: dict[str, Any] = {
        "mesh_backend": lane.mesh_backend,
        "restart_implementation": lane.restart_implementation,
        "jax_platform": lane.jax_platform,
        "field_solver": args.field_solver,
        "ohms_law_backend": args.ohms_law_backend,
        "n_levels": int(args.n_levels),
        "products": {
            "mesh": str(mesh),
            "mesh_audit": str(mesh_audit),
            "restart": str(restart),
            "runtime_audit": str(runtime_audit),
            "stage_audit": str(stage_audit),
            "field_solver_gmg_quasineutrality": str(qn_gmg_audit),
            "field_solver_gmg_ampere": str(amp_gmg_audit),
            "profile": str(profile_output),
        },
        "steps": {},
        "correctness": {},
        "speed": {},
    }

    report["steps"]["mesh"] = _run(
        [
            sys.executable,
            "-m",
            "genejax.workflows",
            "--backend",
            lane.mesh_backend,
            "--params",
            str(params),
            "--equilibrium",
            str(equilibrium),
            "--output-mesh",
            str(mesh),
            "--report",
            str(mesh_audit),
            "--spline-backend",
            lane.mesh_spline_backend,
            "--audit-spline-backend",
            lane.audit_spline_backend,
            "--rk4-substeps",
            str(args.rk4_substeps),
            "--audit",
            "--no-zero-unmapped-fll",
        ],
        cwd=ROOT,
        env=_env_for_platform(lane.jax_platform),
    )
    mesh_report = _read_json(mesh_audit)
    report["correctness"]["mesh"] = _mesh_correctness(mesh_report)
    report["speed"]["mesh_generation_wall_s"] = report["steps"]["mesh"]["elapsed_s"]
    if args.stop_after == "mesh":
        return report

    report["steps"]["restart"] = _run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from pathlib import Path; "
                "from time import perf_counter; "
                "from genejax.workflows.context import build_static_context_from_ref; "
                "from genejax.workflows.build_restart.initial_state import generate_initial_restart; "
                "t0=perf_counter(); "
                "ctx=build_static_context_from_ref(params_path=Path(sys.argv[1]), mesh_path=Path(sys.argv[2]), "
                "equilibrium_path=Path(sys.argv[3]), spline_backend='parallax-numpy'); "
                "generate_initial_restart(ctx, Path(sys.argv[4]), solve_initial_fields=True, "
                "distribution_backend=sys.argv[5], initial_field_solver=sys.argv[6], n_levels=int(sys.argv[7]), "
                "iterative_tol=float(sys.argv[8]), iterative_atol=float(sys.argv[9]), iterative_maxiter=int(sys.argv[10])); "
                "print(f'initial restart generation done in {perf_counter() - t0:.3f}s', flush=True)"
            ),
            str(params),
            str(mesh),
            str(equilibrium),
            str(restart),
            lane.restart_implementation,
            args.field_solver,
            str(args.n_levels),
            str(args.iterative_tol),
            str(args.iterative_atol),
            str(args.iterative_maxiter),
        ],
        cwd=ROOT,
        env=_env_for_platform(lane.jax_platform),
    )
    report["speed"]["restart_generation_wall_s"] = report["steps"]["restart"]["elapsed_s"]
    if args.stop_after == "restart":
        return report

    if args.field_solver_audit:
        report["steps"]["field_solver_gmg_quasineutrality"] = _run_field_solver_gmg_audit(
            args,
            lane,
            params=params,
            mesh=mesh,
            equilibrium=equilibrium,
            equation="quasineutrality",
            output=qn_gmg_audit,
        )
        report["steps"]["field_solver_gmg_ampere"] = _run_field_solver_gmg_audit(
            args,
            lane,
            params=params,
            mesh=mesh,
            equilibrium=equilibrium,
            equation="ampere",
            output=amp_gmg_audit,
        )
        qn_report = _read_json(qn_gmg_audit)
        amp_report = _read_json(amp_gmg_audit)
        report["correctness"]["field_solver_gmg"] = _field_solver_gmg_correctness(qn_report, amp_report)
        report["speed"]["field_solver_gmg_audit_wall_s"] = (
            report["steps"]["field_solver_gmg_quasineutrality"]["elapsed_s"]
            + report["steps"]["field_solver_gmg_ampere"]["elapsed_s"]
        )
    if args.stop_after == "field-solver":
        return report

    if args.runtime_audit:
        report["steps"]["runtime"] = _run(
            [
                sys.executable,
                "-m",
                "genejax.workflows",
                "--params",
                str(params),
                "--mesh",
                str(mesh),
                "--equilibrium",
                str(equilibrium),
                "--checkpoint",
                str(run_dir / "part_1" / "checkpoint_1.nc"),
                "--next-checkpoint",
                str(run_dir / "part_2" / "checkpoint_1.nc"),
                "--mom-2d",
                str(run_dir / "part_1" / "mom_2d.nc"),
                "--em-fields",
                str(run_dir / "part_1" / "em_fields.nc"),
                "--output",
                str(runtime_audit),
                "--spline-backend",
                "parallax-numpy",
                "--rk4-substeps",
                str(args.rk4_substeps),
            ],
            cwd=ROOT,
            env=_env_for_platform(lane.jax_platform),
        )
        runtime_report = _read_json(runtime_audit)
        report["correctness"]["runtime"] = _runtime_correctness(runtime_report)
        report["speed"]["runtime_audit_wall_s"] = report["steps"]["runtime"]["elapsed_s"]
    if args.stop_after == "runtime":
        return report

    if args.stage_audit:
        if _has_stage_dumps(run_dir):
            report["steps"]["stage"] = _run(
                [
                    sys.executable,
                    "tools/runtime_stage_audit.py",
                    "--dump-dir",
                    str(run_dir),
                    "--params",
                    str(params),
                    "--mesh",
                    str(mesh),
                    "--equilibrium",
                    str(equilibrium),
                    "--restart",
                    str(restart),
                    "--output",
                    str(stage_audit),
                    "--spline-backend",
                    "parallax-numpy",
                    "--rk4-substeps",
                    str(args.rk4_substeps),
                    "--atol",
                    str(args.stage_atol),
                    "--rtol",
                    str(args.stage_rtol),
                ],
                cwd=ROOT,
                env=_env_for_platform("cpu"),
            )
            stage_report = _read_json(stage_audit)
            report["correctness"]["stage"] = _stage_correctness(stage_report)
            report["speed"]["stage_audit_wall_s"] = report["steps"]["stage"]["elapsed_s"]
        else:
            report["correctness"]["stage"] = {
                "enabled": False,
                "passed": None,
                "reason": "no stage_audit_*.bin dumps found",
            }
    if args.stop_after == "stage":
        return report

    if args.profile:
        profile_cmd = [
            sys.executable,
            "tools/profile_jax_backend_runtime.py",
            "--params",
            str(params),
            "--mesh",
            str(mesh),
            "--equilibrium",
            str(equilibrium),
            "--restart",
            str(restart),
            "--warmup-steps",
            str(args.profile_warmup_steps),
            "--steps",
            str(args.profile_steps),
            "--execution-mode",
            "compiled",
            "--field-solver",
            args.field_solver,
            "--ohms-law-backend",
            args.ohms_law_backend,
            "--n-levels",
            str(args.n_levels),
            "--iterative-tol",
            str(args.iterative_tol),
            "--iterative-atol",
            str(args.iterative_atol),
            "--iterative-maxiter",
            str(args.iterative_maxiter),
            "--no-full-profile",
            "--static-repeats",
            "1",
            "--static-sample-planes",
            "1",
            "--compile-cache-dir",
            str(run_dir / f".jax_compile_cache_{lane.name}"),
            "--output",
            str(profile_output),
        ]
        if args.no_compile_cache:
            profile_cmd.append("--no-compile-cache")
        report["steps"]["profile"] = _run(
            profile_cmd,
            cwd=ROOT,
            env=_env_for_platform(lane.jax_platform),
        )
        profile_report = _read_json(profile_output)
        report["speed"].update(_profile_speed(profile_report))

    return report


def _run_field_solver_gmg_audit(
    args: argparse.Namespace,
    lane: AuditLane,
    *,
    params: Path,
    mesh: Path,
    equilibrium: Path,
    equation: str,
    output: Path,
) -> dict[str, Any]:
    return _run(
        [
            sys.executable,
            "tools/field_solver_gmg_audit.py",
            "--params",
            str(params),
            "--mesh",
            str(mesh),
            "--equilibrium",
            str(equilibrium),
            "--equation",
            equation,
            "--n-levels",
            str(args.n_levels),
            "--maxiter",
            str(args.iterative_maxiter),
            "--solver-tol",
            str(args.iterative_tol),
            "--solver-atol",
            str(args.iterative_atol),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        env=_env_for_platform(lane.jax_platform),
    )


def _refresh_genex_reference(args: argparse.Namespace, run_dir: Path) -> dict[str, Any]:
    run_script = args.genex_run_script or run_dir / "run.sh"
    _require_file(run_script, "GENEX run script")
    return _run(
        ["bash", str(run_script.resolve())],
        cwd=run_dir,
        env=_genex_trace_env(),
    )


def _refresh_genex_stage_dumps(args: argparse.Namespace, run_dir: Path, params: Path) -> dict[str, Any]:
    genex_bin = args.genex_bin
    if not genex_bin.is_absolute():
        genex_bin = ROOT / genex_bin
    _require_file(genex_bin, "GENEX executable")
    for path in run_dir.glob("stage_audit_*.bin"):
        path.unlink()
    env = _genex_trace_env()
    env["GENEX_STAGE_AUDIT"] = "1"
    return _run(
        [
            "mpirun",
            "-np",
            str(args.genex_mpi_ranks),
            str(genex_bin),
            "-o",
            "./",
            str(params.resolve()),
        ],
        cwd=run_dir,
        env=env,
    )


def _run(cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> dict[str, Any]:
    printable = " ".join(cmd)
    print(f"$ {printable}", flush=True)
    t0 = time.perf_counter()
    completed = subprocess.run(cmd, cwd=cwd, env=env)
    elapsed = time.perf_counter() - t0
    result = {
        "command": cmd,
        "cwd": str(cwd),
        "elapsed_s": elapsed,
        "returncode": int(completed.returncode),
    }
    if completed.returncode != 0:
        raise RuntimeError(f"command failed with return code {completed.returncode}: {printable}")
    return result


def _env_for_platform(platform: str) -> dict[str, str]:
    env = os.environ.copy()
    env["JAX_PLATFORMS"] = platform
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    return env


def _genex_trace_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PARALLAX_TRACE_INTEGRATOR"] = "rk4"
    env["PARALLAX_TRACE_RK4_SUBSTEPS"] = "1"
    return env


def _mesh_correctness(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "passed": _passed(report),
        "failed_fields": report.get("failed_fields", []),
        "max_abs": _max_metric(report, "max_abs"),
        "max_rel": _max_metric(report, "max_rel"),
        "map_max_abs": _max_metric(report.get("map_comparisons", {}), "max_abs"),
        "trace_max_abs": _max_metric(report.get("trace_comparisons", {}), "max_abs"),
    }


def _runtime_correctness(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "passed": _passed(report),
        "failed_fields": report.get("failed_fields", []),
        "rk4_derivative_max_abs": _max_of_paths(
            report,
            [
                "vlasov_rhs.rk4_one_step.one_step_derivative_vs_genex.electrons.max_abs",
                "vlasov_rhs.rk4_one_step.one_step_derivative_vs_genex.ions.max_abs",
            ],
        ),
        "checkpoint_max_abs": _max_of_paths(
            report,
            [
                "vlasov_rhs.rk4_one_step.checkpoint_vs_genex.electrons.max_abs",
                "vlasov_rhs.rk4_one_step.checkpoint_vs_genex.ions.max_abs",
            ],
        ),
        "full_toroidal_checkpoint_max_abs": _max_of_paths(
            report,
            [
                "vlasov_rhs.rk4_full_toroidal_one_step.checkpoint_vs_genex.electrons.max_abs",
                "vlasov_rhs.rk4_full_toroidal_one_step.checkpoint_vs_genex.ions.max_abs",
            ],
        ),
    }


def _field_solver_gmg_correctness(qn_report: dict[str, Any], amp_report: dict[str, Any]) -> dict[str, Any]:
    return {
        "passed": bool(_passed(qn_report) and _passed(amp_report)),
        "quasineutrality": _single_field_solver_report(qn_report),
        "ampere": _single_field_solver_report(amp_report),
        "max_solution_linf_error": max(
            float(qn_report.get("solution_linf_error", 0.0)),
            float(amp_report.get("solution_linf_error", 0.0)),
        ),
        "max_gmg_residual_norm": max(
            float(qn_report.get("gmg_residual_norm", 0.0)),
            float(amp_report.get("gmg_residual_norm", 0.0)),
        ),
        "max_gmg_relative_residual": max(
            float(qn_report.get("gmg_relative_residual", 0.0)),
            float(amp_report.get("gmg_relative_residual", 0.0)),
        ),
    }


def _single_field_solver_report(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "passed": _passed(report),
        "effective_solver": report.get("effective_solver"),
        "n_levels": report.get("n_levels"),
        "hierarchy_points": report.get("hierarchy_points", []),
        "solution_linf_error": report.get("solution_linf_error"),
        "solution_relative_l2_error": report.get("solution_relative_l2_error"),
        "gmg_residual_norm": report.get("gmg_residual_norm"),
        "gmg_relative_residual": report.get("gmg_relative_residual"),
    }


def _stage_correctness(report: dict[str, Any]) -> dict[str, Any]:
    failed: list[str] = []
    for stage, labels in report.get("stages", {}).items():
        for label, item in labels.items():
            if not _passed(item):
                failed.append(f"{stage}:{label}")
    if not _passed(report.get("final_state_s4", {})):
        failed.append("final_state_s4")
    return {
        "enabled": True,
        "passed": _passed(report),
        "failed_fields": failed,
        "max_abs": _max_metric(report, "max_abs"),
    }


def _profile_speed(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "jax_devices": report.get("jax", {}).get("devices", []),
        "jax_setup_s": report.get("setup_s"),
        "jax_compile_s": report.get("compile_s"),
        "jax_step_mean_s": report.get("step_mean_s"),
        "jax_step_min_s": report.get("step_min_s"),
        "jax_step_max_s": report.get("step_max_s"),
        "jax_step_times_s": report.get("step_times_s", []),
    }


def _comparison(lanes: dict[str, Any]) -> dict[str, Any]:
    numpy = lanes.get("numpy_cpu", {})
    cupy = lanes.get("cupy_gpu", {})
    return {
        "mesh_generation_numpy_over_cupy": _ratio(
            _speed(numpy, "mesh_generation_wall_s"),
            _speed(cupy, "mesh_generation_wall_s"),
        ),
        "restart_generation_numpy_over_cupy": _ratio(
            _speed(numpy, "restart_generation_wall_s"),
            _speed(cupy, "restart_generation_wall_s"),
        ),
        "jax_step_cpu_over_gpu": _ratio(
            _speed(numpy, "jax_step_mean_s"),
            _speed(cupy, "jax_step_mean_s"),
        ),
    }


def _markdown_summary(report: dict[str, Any]) -> str:
    lines = [
        "# GENEJAX End-to-End Backend Audit",
        "",
        f"- Params: `{report['params']}`",
        f"- Equilibrium: `{report['equilibrium']}`",
        f"- Mesh layout: `{report.get('mesh_layout', 'legacy')}`",
        f"- RK4 substeps: `{report['rk4_substeps']}`",
        f"- Field solver: `{report.get('field_solver')}`",
        f"- Ohm's law backend: `{report.get('ohms_law_backend')}`",
        f"- GMG levels: `{report.get('n_levels')}`",
        "",
        "## Correctness",
        "",
        "| lane | mesh | GMG field solve | runtime | stage | mesh max abs | GMG solution linf | GMG residual | RK4 dF max abs |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, lane in report["lanes"].items():
        correctness = lane.get("correctness", {})
        mesh = correctness.get("mesh", {})
        gmg = correctness.get("field_solver_gmg", {})
        runtime = correctness.get("runtime", {})
        stage = correctness.get("stage", {})
        lines.append(
            "| "
            f"{name} | {_mark(mesh.get('passed'))} | {_mark(gmg.get('passed'))} | {_mark(runtime.get('passed'))} | "
            f"{_mark(stage.get('passed'))} | {_fmt(mesh.get('max_abs'))} | "
            f"{_fmt(gmg.get('max_solution_linf_error'))} | "
            f"{_fmt(gmg.get('max_gmg_residual_norm'))} | "
            f"{_fmt(runtime.get('rk4_derivative_max_abs'))} |"
        )

    lines.extend(
        [
            "",
            "## Speed",
            "",
            "| lane | mesh wall s | restart wall s | JAX setup s | JAX compile s | JAX step mean s | devices |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for name, lane in report["lanes"].items():
        speed = lane.get("speed", {})
        lines.append(
            "| "
            f"{name} | {_fmt(speed.get('mesh_generation_wall_s'))} | "
            f"{_fmt(speed.get('restart_generation_wall_s'))} | "
            f"{_fmt(speed.get('jax_setup_s'))} | {_fmt(speed.get('jax_compile_s'))} | "
            f"{_fmt(speed.get('jax_step_mean_s'))} | "
            f"{', '.join(speed.get('jax_devices', []))} |"
        )

    comparison = report.get("comparison", {})
    lines.extend(
        [
            "",
            "## Ratios",
            "",
            "| metric | ratio |",
            "| --- | ---: |",
            f"| mesh generation, NumPy/CuPy | {_fmt(comparison.get('mesh_generation_numpy_over_cupy'))} |",
            f"| restart generation, NumPy/CuPy | {_fmt(comparison.get('restart_generation_numpy_over_cupy'))} |",
            f"| JAX step, CPU/GPU | {_fmt(comparison.get('jax_step_cpu_over_gpu'))} |",
            "",
        ]
    )
    return "\n".join(lines)


def _speed(report: dict[str, Any], key: str) -> float | None:
    value = report.get("speed", {}).get(key)
    return float(value) if value is not None else None


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator in (None, 0.0):
        return None
    return float(numerator) / float(denominator)


def _max_of_paths(report: dict[str, Any], paths: list[str]) -> float | None:
    values = [_get_path(report, path) for path in paths]
    values = [float(value) for value in values if value is not None]
    return max(values) if values else None


def _get_path(report: dict[str, Any], dotted: str) -> Any:
    value: Any = report
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _max_metric(value: Any, key: str) -> float | None:
    found: list[float] = []

    def visit(item: Any) -> None:
        if isinstance(item, dict):
            for item_key, child in item.items():
                if item_key == key and isinstance(child, (int, float)):
                    found.append(float(child))
                else:
                    visit(child)
        elif isinstance(item, list):
            for child in item:
                visit(child)

    visit(value)
    return max(found) if found else None


def _passed(report: dict[str, Any]) -> bool | None:
    if "passed" in report:
        return bool(report["passed"])
    if "ok" in report:
        return bool(report["ok"])
    return None


def _all_passed(report: dict[str, Any]) -> bool:
    for lane in report.get("lanes", {}).values():
        correctness = lane.get("correctness", {})
        for item in correctness.values():
            passed = item.get("passed")
            if passed is False:
                return False
    return True


def _has_stage_dumps(run_dir: Path) -> bool:
    return any(run_dir.glob("stage_audit_*.bin"))


def _require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} does not exist: {path}")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _mark(value: bool | None) -> str:
    if value is True:
        return "pass"
    if value is False:
        return "fail"
    return "skip"


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


if __name__ == "__main__":
    raise SystemExit(main())
