#!/usr/bin/env python
"""Prepare, run, audit, and plot matching GENEX and GeneJAX cases."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from netCDF4 import Dataset


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template-case", type=Path, default=Path("data/audit_ref/perturbation_direct"))
    parser.add_argument("--equilibrium-source", type=Path, default=None, help="Optional TCV-X21.nc source when the template case only contains parameter files.")
    parser.add_argument("--work-dir", type=Path, default=Path("cases/genex_genejax_10step"))
    parser.add_argument("--genex-bin", type=Path, default=None, help="Path to GENEX executable. If omitted, GENEX run is skipped.")
    parser.add_argument("--mpiexec", default="mpiexec")
    parser.add_argument("--mpi-ranks", type=int, default=1)
    parser.add_argument("--n-timesteps", type=int, default=10)
    parser.add_argument("--steps-diagnostics", type=int, default=10)
    parser.add_argument("--steps-checkpoint", type=int, default=10)
    parser.add_argument("--initial-perturbation", default="deterministic_noise")
    parser.add_argument("--spline-backend", choices=("scipy", "parallax-numpy"), default="parallax-numpy")
    parser.add_argument("--rk4-substeps", type=int, default=1)
    parser.add_argument("--genejax-restart-implementation", choices=("numpy", "cupy"), default="numpy")
    parser.add_argument("--genejax-field-solver", choices=("jax_direct", "jax_gmg"), default="jax_gmg")
    parser.add_argument("--plot-phi-index", type=int, default=0)
    parser.add_argument("--plot-species", nargs="+", default=("ions", "electrons"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-genejax-run", action="store_true")
    parser.add_argument("--skip-genex-run", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    work_dir = _resolve(args.work_dir)
    genex_case = work_dir / "genex"
    genejax_case = work_dir / "genejax"
    reports_dir = work_dir / "reports"
    plots_dir = work_dir / "plots"

    if work_dir.exists() and args.overwrite:
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    _prepare_case(args.template_case, genex_case, args)
    _prepare_case(args.template_case, genejax_case, args)

    summary: dict[str, Any] = {
        "schema": "genejax.tools.genex_genejax_case_audit.v1",
        "work_dir": str(work_dir),
        "genex_case": str(genex_case),
        "genejax_case": str(genejax_case),
        "commands": [],
        "reports": {},
        "plots": [],
    }

    if not args.skip_genejax_run:
        _run_genejax_pipeline(args, genejax_case, summary)

    if not args.skip_genex_run:
        if args.genex_bin is None:
            print("[genex] --genex-bin omitted; skipping GENEX run", flush=True)
        else:
            _run_genex(args, genex_case, summary)

    if (genex_case / "mesh.nc").exists():
        summary["reports"]["genex_mesh"] = str(
            _mesh_audit(genex_case, reports_dir / "genex_mesh_audit.json", summary)
        )
    if (genejax_case / "mesh.nc").exists():
        summary["reports"]["genejax_mesh"] = str(
            _mesh_audit(genejax_case, reports_dir / "genejax_mesh_audit.json", summary)
        )
    if (genex_case / "mesh.nc").exists() and (genejax_case / "mesh.nc").exists():
        summary["reports"]["mesh_topology_alignment"] = str(
            _mesh_topology_alignment(
                reference=genex_case / "mesh.nc",
                candidate=genejax_case / "mesh.nc",
                output=reports_dir / "mesh_topology_alignment.json",
                summary=summary,
            )
        )

    if _checkpoint(genex_case, 1).exists() and _checkpoint(genejax_case / "genejax_run", 1).exists():
        summary["reports"]["initial_checkpoint"] = str(
            _checkpoint_audit(
                genex_case,
                genejax_case / "genejax_run",
                part=1,
                output=reports_dir / "initial_checkpoint_compare.json",
                summary=summary,
            )
        )
    if _checkpoint(genex_case, 2).exists() and _checkpoint(genejax_case / "genejax_run", 2).exists():
        summary["reports"]["final_checkpoint"] = str(
            _checkpoint_audit(
                genex_case,
                genejax_case / "genejax_run",
                part=2,
                output=reports_dir / "final_checkpoint_compare.json",
                summary=summary,
            )
        )
        if not args.skip_plots:
            plot_paths = _plot_checkpoint_differences(
                genex_checkpoint=_checkpoint(genex_case, 2),
                genejax_checkpoint=_checkpoint(genejax_case / "genejax_run", 2),
                output_dir=plots_dir,
                phi_index=int(args.plot_phi_index),
                species_names=tuple(str(item) for item in args.plot_species),
            )
            summary["plots"].extend(str(path) for path in plot_paths)

    summary_path = work_dir / "summary.json"
    summary_path.write_text(json.dumps(_json_value(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[summary] wrote {summary_path}", flush=True)
    return 0


def _run_genejax_pipeline(args: argparse.Namespace, case_dir: Path, summary: dict[str, Any]) -> None:
    params = case_dir / "params_in.txt"
    mesh = case_dir / "mesh.nc"
    restart = case_dir / "restart_initial.h5"
    run_dir = case_dir / "genejax_run"
    _run(
        [
            sys.executable,
            "-m",
            "genejax.mesh",
            str(params),
            "--output-mesh",
            str(mesh),
            "--spline-backend",
            str(args.spline_backend),
            "--rk4-substeps",
            str(args.rk4_substeps),
        ],
        summary=summary,
    )
    _run(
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
                "generate_initial_restart(ctx, Path(sys.argv[4]), genex_output_dir=Path(sys.argv[5]), "
                "solve_initial_fields=True, distribution_backend=sys.argv[6], initial_field_solver=sys.argv[7]); "
                "print(f'initial restart generation done in {perf_counter() - t0:.3f}s', flush=True)"
            ),
            str(params),
            str(mesh),
            str(case_dir / "TCV-X21.nc"),
            str(restart),
            str(run_dir),
            str(args.genejax_restart_implementation),
            str(args.genejax_field_solver),
        ],
        summary=summary,
    )
    _run(
        [
            sys.executable,
            "-m",
            "genejax.run",
            str(params),
            "--mesh",
            str(mesh),
            "--input-restart",
            str(restart),
            "--output-dir",
            str(run_dir),
            "--n-timesteps",
            str(args.n_timesteps),
            "--field-solver",
            str(args.genejax_field_solver),
            "--overwrite",
        ],
        summary=summary,
    )


def _run_genex(args: argparse.Namespace, case_dir: Path, summary: dict[str, Any]) -> None:
    genex_bin = _resolve(args.genex_bin)
    env = os.environ.copy()
    env["PARALLAX_TRACE_INTEGRATOR"] = "rk4"
    env["PARALLAX_TRACE_RK4_SUBSTEPS"] = str(args.rk4_substeps)
    _run(
        [
            str(args.mpiexec),
            "-n",
            str(args.mpi_ranks),
            str(genex_bin),
            "-o",
            "./",
            "params_in.txt",
        ],
        cwd=case_dir,
        env=env,
        summary=summary,
    )


def _mesh_audit(case_dir: Path, output: Path, summary: dict[str, Any]) -> Path:
    _run(
        [
            sys.executable,
            "tools/genex_parallax_audit.py",
            "--mesh",
            str(case_dir / "mesh.nc"),
            "--equilibrium",
            str(case_dir / "TCV-X21.nc"),
            "--params",
            str(case_dir / "params_in.txt"),
            "--output",
            str(output),
            "--rk4-substeps",
            "1",
            "--spline-backend",
            "parallax-numpy",
        ],
        summary=summary,
    )
    return output


def _checkpoint_audit(genex_run: Path, genejax_run: Path, *, part: int, output: Path, summary: dict[str, Any]) -> Path:
    _run(
        [
            sys.executable,
            "tools/compare_genex_genejax_checkpoints.py",
            "--genex-run-dir",
            str(genex_run),
            "--genejax-run-dir",
            str(genejax_run),
            "--part",
            str(part),
            "--output",
            str(output),
        ],
        summary=summary,
        allow_failure=True,
    )
    return output


def _mesh_topology_alignment(
    *,
    reference: Path,
    candidate: Path,
    output: Path,
    summary: dict[str, Any],
) -> Path:
    _run(
        [
            sys.executable,
            "tools/audit_mesh_topology_alignment.py",
            "--reference",
            str(reference),
            "--candidate",
            str(candidate),
            "--output",
            str(output),
        ],
        summary=summary,
    )
    return output


def _prepare_case(template_case: Path, case_dir: Path, args: argparse.Namespace) -> None:
    template_case = _resolve(template_case)
    case_dir.mkdir(parents=True, exist_ok=True)
    for name in ("params_in.txt", "params_ions.txt", "params_electrons.txt", "TCV-X21.nc"):
        src = template_case / name
        if src.exists():
            shutil.copy2(src, case_dir / name)
    if args.equilibrium_source is not None:
        shutil.copy2(_resolve(args.equilibrium_source), case_dir / "TCV-X21.nc")
    params = case_dir / "params_in.txt"
    if not params.exists():
        raise FileNotFoundError(f"missing params_in.txt in {template_case}")
    _patch_params(
        params,
        n_timesteps=int(args.n_timesteps),
        steps_diagnostics=int(args.steps_diagnostics),
        steps_checkpoint=int(args.steps_checkpoint),
        initial_perturbation=str(args.initial_perturbation),
    )


def _patch_params(
    path: Path,
    *,
    n_timesteps: int,
    steps_diagnostics: int,
    steps_checkpoint: int,
    initial_perturbation: str,
) -> None:
    text = path.read_text(encoding="utf-8")
    replacements = {
        "n_timesteps": str(n_timesteps),
        "steps_diagnostics": str(steps_diagnostics),
        "steps_checkpoint": str(steps_checkpoint),
        "initial_perturbation": f'"{initial_perturbation}"',
        "use_parallax_gpu_offload": ".false.",
        "use_parallax_gpu_data_explicit": ".false.",
    }
    for key, value in replacements.items():
        text = _replace_assignment(text, key, value)
    path.write_text(text, encoding="utf-8")


def _replace_assignment(text: str, key: str, value: str) -> str:
    pattern = re.compile(rf"(^\s*{re.escape(key)}\s*=\s*)([^!\n,]*)(.*$)", re.MULTILINE)
    if not pattern.search(text):
        return text
    def replace(match: re.Match[str]) -> str:
        suffix = match.group(3)
        spacing = " " if suffix.startswith("!") else ""
        return f"{match.group(1)}{value}{spacing}{suffix}"

    return pattern.sub(replace, text, count=1)


def _checkpoint(run_dir: Path, part: int) -> Path:
    return run_dir / f"part_{int(part)}" / "checkpoint_1.nc"


def _plot_checkpoint_differences(
    *,
    genex_checkpoint: Path,
    genejax_checkpoint: Path,
    output_dir: Path,
    phi_index: int,
    species_names: tuple[str, ...],
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    with Dataset(genex_checkpoint) as genex_ds, Dataset(genejax_checkpoint) as genejax_ds:
        genex_f = np.asarray(genex_ds["dist_func"][-1], dtype=np.float64)
        genejax_f = np.asarray(genejax_ds["dist_func"][-1], dtype=np.float64)
    if genex_f.shape != genejax_f.shape:
        raise ValueError(f"checkpoint shapes differ: GENEX {genex_f.shape}, GeneJAX {genejax_f.shape}")
    paths: list[Path] = []
    n_species = int(genex_f.shape[0])
    phi_index = min(max(int(phi_index), 0), int(genex_f.shape[1]) - 1)
    mid_vp = int(genex_f.shape[-2]) // 2
    mid_mu = int(genex_f.shape[-1]) // 2
    for species_index in range(n_species):
        name = species_names[species_index] if species_index < len(species_names) else f"species_{species_index}"
        genex_plane = genex_f[species_index, phi_index, :, mid_vp, mid_mu]
        genejax_plane = genejax_f[species_index, phi_index, :, mid_vp, mid_mu]
        diff = genejax_plane - genex_plane
        side = _square_side(genex_plane.size)
        arrays = [
            ("GENEX", _reshape_for_plot(genex_plane, side)),
            ("GeneJAX", _reshape_for_plot(genejax_plane, side)),
            ("GeneJAX - GENEX", _reshape_for_plot(diff, side)),
        ]
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True)
        fig.suptitle(f"{name}, phi={phi_index}, vp={mid_vp}, mu={mid_mu}")
        for ax, (title, values) in zip(axes, arrays, strict=True):
            vmax = float(np.nanmax(np.abs(values))) if values.size else 1.0
            vmax = vmax if vmax > 0.0 else 1.0
            image = ax.imshow(values.T, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
            ax.set_title(title)
            fig.colorbar(image, ax=ax, shrink=0.82)
        path = output_dir / f"final_distribution_{name}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"[plot] wrote {path}", flush=True)
        paths.append(path)
    return paths


def _square_side(size: int) -> int | None:
    side = int(round(float(size) ** 0.5))
    return side if side * side == int(size) else None


def _reshape_for_plot(values: np.ndarray, side: int | None) -> np.ndarray:
    if side is None:
        return np.asarray(values, dtype=np.float64)[None, :]
    return np.asarray(values, dtype=np.float64).reshape(side, side)


def _run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    summary: dict[str, Any],
    allow_failure: bool = False,
) -> None:
    cwd = ROOT if cwd is None else cwd
    env = _script_env(env)
    printable = " ".join(cmd)
    print(f"$ {printable}", flush=True)
    completed = subprocess.run(cmd, cwd=cwd, env=env)
    summary["commands"].append({"cmd": cmd, "cwd": str(cwd), "returncode": int(completed.returncode)})
    if completed.returncode != 0 and not allow_failure:
        raise RuntimeError(f"command failed with return code {completed.returncode}: {printable}")


def _script_env(env: dict[str, str] | None = None) -> dict[str, str]:
    out = os.environ.copy() if env is None else dict(env)
    src = str(ROOT / "src")
    existing = out.get("PYTHONPATH")
    out["PYTHONPATH"] = src if not existing else f"{src}{os.pathsep}{existing}"
    out.setdefault("MPLCONFIGDIR", "/tmp/genejax_mpl_cache/matplotlib")
    out.setdefault("XDG_CACHE_HOME", "/tmp/genejax_mpl_cache/xdg")
    return out


def _resolve(path: Path | None) -> Path:
    if path is None:
        raise ValueError("path cannot be None")
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


if __name__ == "__main__":
    raise SystemExit(main())
