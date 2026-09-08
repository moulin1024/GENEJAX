#!/usr/bin/env python
"""Run a GENEX MMS case with RK4 variants and summarize exact-solution errors."""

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


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASE = Path("audit/build/genex-audit/mms-testing/grid/slab/resolution_1/ompx")
DEFAULT_GENEX = Path("audit/install/genex-audit/bin/genex")
DEFAULT_WORK = Path("audit/output/genex-mms-rk4-consistency")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", type=Path, default=DEFAULT_CASE)
    parser.add_argument("--genex-bin", type=Path, default=DEFAULT_GENEX)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--schemes", nargs="+", default=("rk4", "rk4_galerkin"))
    parser.add_argument("--mpiexec", default="mpiexec")
    parser.add_argument("--mpi-ranks", type=int, default=None)
    parser.add_argument("--omp-num-threads", type=int, default=1)
    parser.add_argument(
        "--single-gpu",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Force a one-rank GPU decomposition in copied params_in.txt.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_case = _resolve(args.case_dir)
    genex_bin = _resolve(args.genex_bin)
    work_dir = _resolve(args.work_dir)
    params_template = source_case / "params_in.txt"
    if not params_template.exists():
        raise FileNotFoundError(params_template)
    if not genex_bin.exists():
        raise FileNotFoundError(genex_bin)

    if work_dir.exists() and args.overwrite:
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    mpi_ranks = args.mpi_ranks or (1 if args.single_gpu else _infer_mpi_ranks(params_template))
    summary: dict[str, Any] = {
        "schema": "genejax.tools.genex_mms_rk4_consistency.v1",
        "case_dir": str(source_case),
        "genex_bin": str(genex_bin),
        "work_dir": str(work_dir),
        "mpi_ranks": mpi_ranks,
        "omp_num_threads": int(args.omp_num_threads),
        "runs": {},
    }

    for scheme in args.schemes:
        run_dir = work_dir / _safe_name(scheme)
        _prepare_case(source_case, run_dir, scheme, single_gpu=bool(args.single_gpu))
        log_path = run_dir / "job.out"
        command = [
            str(args.mpiexec),
            "-n",
            str(mpi_ranks),
            str(genex_bin),
            "-o",
            "./",
            "params_in.txt",
        ]
        print(f"[{scheme}] {' '.join(command)}", flush=True)
        returncode = _run(command, cwd=run_dir, log_path=log_path, omp_num_threads=args.omp_num_threads)
        parsed = _parse_mms_output(log_path)
        parsed["returncode"] = returncode
        parsed["command"] = command
        parsed["run_dir"] = str(run_dir)
        summary["runs"][scheme] = parsed
        if returncode != 0:
            raise subprocess.CalledProcessError(returncode, command)

    baseline = str(args.schemes[0])
    _add_comparisons(summary, baseline)
    summary_path = work_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _print_final_table(summary, baseline)
    print(f"[summary] wrote {summary_path}", flush=True)
    return 0


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())


def _infer_mpi_ranks(params_path: Path) -> int:
    text = params_path.read_text(encoding="utf-8")
    ranks = 1
    for key in ("n_procs_phi", "n_procs_vp", "n_procs_mu", "n_procs_sp"):
        match = re.search(rf"\b{key}\s*=\s*([0-9]+)", text)
        if match:
            ranks *= int(match.group(1))
    return ranks


def _prepare_case(source_case: Path, run_dir: Path, scheme: str, *, single_gpu: bool) -> None:
    if run_dir.exists():
        shutil.rmtree(run_dir)
    shutil.copytree(source_case, run_dir)
    params_path = run_dir / "params_in.txt"
    text = params_path.read_text(encoding="utf-8")
    text, count = re.subn(
        r'time_stepping_scheme\s*=\s*"[^"]+"',
        f'time_stepping_scheme = "{scheme}"',
        text,
        count=1,
    )
    if count != 1:
        raise ValueError(f"could not replace time_stepping_scheme in {params_path}")
    if single_gpu:
        for key in ("n_procs_phi", "n_procs_vp", "n_procs_mu", "n_procs_sp"):
            text, count = re.subn(rf"\b{key}\s*=\s*[0-9]+", f"{key} = 1", text, count=1)
            if count != 1:
                raise ValueError(f"could not replace {key} in {params_path}")
    params_path.write_text(text, encoding="utf-8")


def _run(command: list[str], *, cwd: Path, log_path: Path, omp_num_threads: int) -> int:
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", str(int(omp_num_threads)))
    env.setdefault("OMP_PROC_BIND", "false")
    env.setdefault("OMP_STACKSIZE", "256M")
    env.setdefault("OMPI_MCA_coll_hcoll_enable", "0")
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log.write(line)
        return process.wait()


def _parse_mms_output(log_path: Path) -> dict[str, Any]:
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    headers: list[str] | None = None
    rows: list[dict[str, float]] = []
    stats: dict[str, dict[str, float | int]] = {}
    marker_seen = False
    for line in lines:
        if "Result of the MMS verification:" in line:
            marker_seen = True
            headers = None
            continue
        if marker_seen and headers is None and "L2 error" in line:
            headers = [item.strip() for item in re.split(r"\s{2,}", line.strip()) if item.strip()]
            continue
        if marker_seen and headers:
            values = _float_values(line)
            if len(values) == len(headers):
                rows.append(dict(zip(headers, values, strict=True)))
                continue
            if rows and "Finalize time integration" in line:
                marker_seen = False
        stat = _parse_galerkin_stat(line)
        if stat is not None:
            name, values = stat
            stats[name] = values
    return {
        "mms_rows": rows,
        "final_mms_row": rows[-1] if rows else None,
        "galerkin_stats": stats,
        "log": str(log_path),
    }


def _float_values(line: str) -> list[float]:
    return [float(item.replace("D", "E")) for item in re.findall(r"[-+]?\d+(?:\.\d*)?(?:[EDed][-+]?\d+)?", line)]


def _parse_galerkin_stat(line: str) -> tuple[str, dict[str, float | int]] | None:
    match = re.match(r"\s*(qn|ampere|ohm):\s+(.*)$", line)
    if not match:
        return None
    values: dict[str, float | int] = {}
    for key, raw in re.findall(r"([A-Za-z_]+)=\s*([-+]?\d+(?:\.\d*)?(?:[EDed][-+]?\d+)?)", match.group(2)):
        value = float(raw.replace("D", "E"))
        values[key] = int(value) if value.is_integer() else value
    return match.group(1), values


def _add_comparisons(summary: dict[str, Any], baseline: str) -> None:
    base_row = summary["runs"].get(baseline, {}).get("final_mms_row")
    if not base_row:
        return
    comparisons: dict[str, dict[str, float]] = {}
    for scheme, run in summary["runs"].items():
        row = run.get("final_mms_row")
        if scheme == baseline or not row:
            continue
        comparisons[scheme] = {key: float(row[key]) - float(base_row[key]) for key in base_row if key != "t"}
    summary["comparisons_vs_" + baseline] = comparisons


def _print_final_table(summary: dict[str, Any], baseline: str) -> None:
    rows = []
    for scheme, run in summary["runs"].items():
        final = run.get("final_mms_row") or {}
        rows.append(
            (
                scheme,
                final.get("t"),
                final.get("L2 error ions"),
                final.get("L2 error electrons"),
                final.get("L2 error es_pot"),
                final.get("L2 error A_par"),
                final.get("L2 error B_par"),
                final.get("L2 error E_par"),
            )
        )
    print("\nFinal MMS row")
    print("scheme            t        ions        electrons   es_pot      A_par       B_par       E_par")
    for row in rows:
        print(
            f"{row[0]:<16} "
            + " ".join("       nan" if value is None else f"{float(value):10.4e}" for value in row[1:])
        )
    comparisons = summary.get("comparisons_vs_" + baseline, {})
    if comparisons:
        print(f"\nFinal-row deltas versus {baseline}")
        for scheme, values in comparisons.items():
            max_abs = max(abs(float(value)) for value in values.values())
            print(f"{scheme}: max_abs_delta={max_abs:.4e}")


if __name__ == "__main__":
    raise SystemExit(main())
