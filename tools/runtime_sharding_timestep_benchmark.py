#!/usr/bin/env python
"""Benchmark one JAX RK4 timestep with runtime phi/species sharding."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from genejax.io.params import read_run_config  # noqa: E402
from genejax.jax.distributed import (  # noqa: E402
    device_put_sharded_state,
    make_runtime_mesh,
    process_summary,
    validate_runtime_sharding_ready,
)
from genejax.jax.integrator import (  # noqa: E402
    make_sectioned_sharded_runner,
    make_solver_state,
    make_stage_fused_runner,
    make_stage_fused_sharded_runner,
    prepare_cached_coulomb_logarithm,
    rk4_step,
    rk4_step_sharded_spmd,
    solve_fields_for_state,
    solve_fields_for_state_sharded_spmd,
)
from genejax.jax.sharding import RuntimeShardingConfig, make_runtime_layout  # noqa: E402
from genejax.workflows.context import build_static_context_from_ref  # noqa: E402
from genejax.workflows.jax_runtime import (  # noqa: E402
    build_jax_static_context,
    initialize_jax_state,
    solve_diagnostics_to_dict,
    step_diagnostics_to_dict,
)
from genejax.workflows.run_cli import (  # noqa: E402
    _resolve_equilibrium_path,
    _resolve_mesh_path,
    _resolve_params_path,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "namelist",
        nargs="?",
        type=Path,
        help="GENEX-style namelist. Defaults to data/audit_ref/default/params_in.txt.",
    )
    parser.add_argument("--params", type=Path, default=None, help="Legacy alias for the positional namelist.")
    parser.add_argument("--mesh", type=Path, default=None, help="Defaults to mesh.nc next to the namelist.")
    parser.add_argument("--equilibrium", type=Path, default=None)
    parser.add_argument("--spline-backend", choices=("scipy", "parallax-numpy"), default="parallax-numpy")
    parser.add_argument("--rk4-substeps", type=int, default=1)
    parser.add_argument("--field-solver", choices=("jax_direct", "jax_gmg"), default="jax_direct")
    parser.add_argument("--ohms-law-backend", choices=("jax_direct", "jax_gmg"), default=None)
    parser.add_argument("--n-levels", type=int, default=None, help="Override params_mesh.n_levels for GMG solves.")
    parser.add_argument("--iterative-tol", type=float, default=1.0e-10)
    parser.add_argument("--iterative-atol", type=float, default=1.0e-12)
    parser.add_argument("--iterative-maxiter", type=int, default=15)
    parser.add_argument("--gmg-preconditioner-precision", choices=("fp64", "fp32"), default="fp32")
    parser.add_argument(
        "--field-solve-distribution",
        choices=("owner_broadcast", "equation_split"),
        default="owner_broadcast",
        help="How sharded field solves use non-phi lanes.",
    )
    parser.add_argument("--phi", type=int, default=1, help="Runtime phi partitions.")
    parser.add_argument("--sp", type=int, default=1, help="Runtime species partitions.")
    parser.add_argument("--vp", type=int, default=1, help="Runtime vp partitions.")
    parser.add_argument("--mu", type=int, default=1, help="Runtime mu partitions.")
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--timed-steps", type=int, default=5)
    parser.add_argument(
        "--step-mode",
        choices=("jit", "stage-fused", "stage-fused-lowmem", "sectioned", "eager"),
        default="jit",
        help="Default jit mode is the cleanest diagnostics on/off comparison.",
    )
    parser.add_argument(
        "--precompile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compile before warmup/timed measurements when the selected mode supports it.",
    )
    parser.add_argument(
        "--step-diagnostics",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Collect per-step diagnostics. Disabled by default for benchmark fast path timing.",
    )
    parser.add_argument(
        "--section-blocking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="In sectioned mode, block after every section and report section-level execution timings.",
    )
    parser.add_argument(
        "--section-static-ohm-b-mode",
        choices=("analytic", "split", "components"),
        default="split",
        help="Static Ohm-b implementation for sharded sectioned mode.",
    )
    parser.add_argument(
        "--section-mu-chunk-size",
        type=int,
        default=None,
        help="Local mu planes per split static Ohm-b section; defaults to local mu size and must divide it.",
    )
    parser.add_argument(
        "--diagnostics-compare",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also run the sharded case with diagnostics enabled and report the overhead.",
    )
    parser.add_argument(
        "--include-unsharded",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also benchmark the unsharded JAX RK4 step for speedup comparison.",
    )
    parser.add_argument(
        "--solve-initial-fields",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Solve initial fields before timing. The solve is reported but excluded from step timings.",
    )
    parser.add_argument(
        "--check-result",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compare one sharded step against one unsharded step when --include-unsharded is enabled.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.namelist is None and args.params is None:
        args.namelist = ROOT / "data" / "audit_ref" / "default" / "params_in.txt"
    if int(args.warmup_steps) < 0:
        raise ValueError(f"warmup_steps must be non-negative; got {args.warmup_steps}")
    if int(args.timed_steps) <= 0:
        raise ValueError(f"timed_steps must be positive; got {args.timed_steps}")

    params_path = _resolve_params_path(args)
    mesh_path = _resolve_mesh_path(args, params_path)
    equilibrium_path = _resolve_equilibrium_path(args, params_path)
    run = read_run_config(params_path)
    device_backend_hint = _configure_jax_platform_env(run)

    import jax

    jax.config.update("jax_enable_x64", True)
    runtime_config = RuntimeShardingConfig(
        phi=int(args.phi),
        sp=int(args.sp),
        vp=int(args.vp),
        mu=int(args.mu),
    )
    runtime_config.require_supported_runtime(context="runtime_sharding_timestep_benchmark")

    print("[runtime-bench] starting JAX runtime sharding timestep benchmark", flush=True)
    print(f"[runtime-bench] params: {params_path}", flush=True)
    print(f"[runtime-bench] mesh: {mesh_path}", flush=True)
    print(f"[runtime-bench] equilibrium: {equilibrium_path}", flush=True)
    print(f"[runtime-bench] runtime config: {runtime_config.to_parallelization_dict()}", flush=True)
    print(f"[runtime-bench] field solve distribution: {args.field_solve_distribution}", flush=True)
    print(f"[runtime-bench] step diagnostics fast path: {bool(args.step_diagnostics)}", flush=True)
    print(f"[runtime-bench] section blocking: {bool(args.section_blocking)}", flush=True)
    print(f"[runtime-bench] section static Ohm-b mode: {args.section_static_ohm_b_mode}", flush=True)
    requested_section_mu_chunk_size = "local_mu" if args.section_mu_chunk_size is None else str(int(args.section_mu_chunk_size))
    print(f"[runtime-bench] section mu chunk size: {requested_section_mu_chunk_size}", flush=True)
    print(f"[runtime-bench] diagnostics compare: {bool(args.diagnostics_compare)}", flush=True)
    print(f"[runtime-bench] device backend hint: {device_backend_hint}", flush=True)
    print(f"[runtime-bench] jax backend: {jax.default_backend()}", flush=True)
    print(f"[runtime-bench] process: {process_summary()}", flush=True)

    setup_t0 = perf_counter()
    context = build_static_context_from_ref(
        params_path=params_path,
        mesh_path=mesh_path,
        equilibrium_path=equilibrium_path,
        spline_backend=args.spline_backend,
        rk4_substeps=args.rk4_substeps,
    )
    context = _with_n_levels(context, args.n_levels)
    static = build_jax_static_context(context, n_phi=int(context.run.mesh.n_points_phi))
    base_state = initialize_jax_state(context, static)
    runtime_mesh = make_runtime_mesh(runtime_config)
    layout = make_runtime_layout(runtime_config, runtime_mesh)
    validate_runtime_sharding_ready(base_state, runtime_config)
    unsharded_cached_collog = prepare_cached_coulomb_logarithm(base_state, static)
    if unsharded_cached_collog is not None:
        _block(unsharded_cached_collog)
    unsharded_solver_state = make_solver_state(
        field_solver=str(args.field_solver),
        ohms_law_backend=str(args.ohms_law_backend or args.field_solver),
        iterative_tol=float(args.iterative_tol),
        iterative_atol=float(args.iterative_atol),
        iterative_maxiter=int(args.iterative_maxiter),
        gmg_preconditioner_precision=str(args.gmg_preconditioner_precision),
        field_solve_distribution=str(args.field_solve_distribution),
        cached_collog=unsharded_cached_collog,
    )
    sharded_base = device_put_sharded_state(base_state, runtime_mesh, runtime_config)
    section_mu_chunk_size = _resolve_section_mu_chunk_size(args.section_mu_chunk_size, sharded_base, layout)
    print(f"[runtime-bench] effective section mu chunk size: {section_mu_chunk_size}", flush=True)
    sharded_cached_collog = prepare_cached_coulomb_logarithm(sharded_base, static, layout=layout)
    if sharded_cached_collog is not None:
        _block(sharded_cached_collog)
    sharded_solver_state = make_solver_state(
        field_solver=str(args.field_solver),
        ohms_law_backend=str(args.ohms_law_backend or args.field_solver),
        iterative_tol=float(args.iterative_tol),
        iterative_atol=float(args.iterative_atol),
        iterative_maxiter=int(args.iterative_maxiter),
        gmg_preconditioner_precision=str(args.gmg_preconditioner_precision),
        field_solve_distribution=str(args.field_solve_distribution),
        cached_collog=sharded_cached_collog,
    )
    setup_s = perf_counter() - setup_t0

    print(
        "[runtime-bench] shapes: "
        f"f={tuple(int(x) for x in base_state.f.shape)} "
        f"phi={tuple(int(x) for x in base_state.phi.shape)}",
        flush=True,
    )
    print(f"[runtime-bench] f sharding spec: {layout.f_spec}", flush=True)
    print(f"[runtime-bench] field sharding spec: {layout.field_spec}", flush=True)

    reports: dict[str, Any] = {}
    unsharded_report = None
    unsharded_final = None
    sharded_final = None
    if bool(args.include_unsharded):
        unsharded_state = base_state
        if bool(args.solve_initial_fields):
            unsharded_state, unsharded_solve = _time_initial_solve(
                "unsharded",
                lambda state_arg: solve_fields_for_state(state_arg, static, unsharded_solver_state),
                unsharded_state,
            )
        else:
            unsharded_solve = None
        unsharded_report, unsharded_final, _unsharded_diag = _run_case(
            "unsharded",
            unsharded_state,
            static,
            unsharded_solver_state,
            layout=None,
            step_mode=str(args.step_mode),
            collect_diagnostics=True,
            section_blocking=bool(args.section_blocking),
            static_ohm_b_mode=str(args.section_static_ohm_b_mode),
            section_mu_chunk_size=section_mu_chunk_size,
            warmup_steps=int(args.warmup_steps),
            timed_steps=int(args.timed_steps),
            precompile=bool(args.precompile),
        )
        unsharded_report["initial_field_solve"] = unsharded_solve
        reports["unsharded"] = unsharded_report

    if bool(args.solve_initial_fields):
        sharded_base, sharded_solve = _time_initial_solve(
            "sharded",
            lambda state_arg: solve_fields_for_state_sharded_spmd(state_arg, static, sharded_solver_state, layout),
            sharded_base,
        )
    else:
        sharded_solve = None
    sharded_report, sharded_final, sharded_diag = _run_case(
        "sharded",
        sharded_base,
        static,
        sharded_solver_state,
        layout=layout,
        step_mode=str(args.step_mode),
        collect_diagnostics=bool(args.step_diagnostics),
        section_blocking=bool(args.section_blocking),
        static_ohm_b_mode=str(args.section_static_ohm_b_mode),
        section_mu_chunk_size=section_mu_chunk_size,
        warmup_steps=int(args.warmup_steps),
        timed_steps=int(args.timed_steps),
        precompile=bool(args.precompile),
    )
    sharded_report["initial_field_solve"] = sharded_solve
    reports["sharded"] = sharded_report

    if unsharded_report is not None:
        reports["sharded"]["speedup_vs_unsharded"] = _speedup(
            unsharded_report["timing_summary"],
            sharded_report["timing_summary"],
        )

    if bool(args.diagnostics_compare):
        compare_state = device_put_sharded_state(base_state, runtime_mesh, runtime_config)
        if bool(args.solve_initial_fields):
            compare_state, compare_solve = _time_initial_solve(
                "sharded_diagnostics_on",
                lambda state_arg: solve_fields_for_state_sharded_spmd(state_arg, static, sharded_solver_state, layout),
                compare_state,
            )
        else:
            compare_solve = None
        compare_report, _compare_final, _compare_diag = _run_case(
            "sharded_diagnostics_on",
            compare_state,
            static,
            sharded_solver_state,
            layout=layout,
            step_mode=str(args.step_mode),
            collect_diagnostics=True,
            section_blocking=bool(args.section_blocking),
            static_ohm_b_mode=str(args.section_static_ohm_b_mode),
            section_mu_chunk_size=section_mu_chunk_size,
            warmup_steps=int(args.warmup_steps),
            timed_steps=int(args.timed_steps),
            precompile=bool(args.precompile),
        )
        compare_report["initial_field_solve"] = compare_solve
        compare_report["overhead_vs_fast_path"] = _overhead(
            sharded_report["timing_summary"],
            compare_report["timing_summary"],
        )
        reports["sharded_diagnostics_on"] = compare_report

    correctness = None
    if bool(args.check_result) and unsharded_final is not None and sharded_final is not None:
        correctness = _state_error_report(unsharded_final, sharded_final)
        print(f"[runtime-bench] correctness: {correctness}", flush=True)

    if bool(args.step_diagnostics) and sharded_diag is not None:
        reports["sharded"]["last_diagnostics"] = step_diagnostics_to_dict(sharded_diag)

    output = {
        "schema": "genejax.runtime_sharding_timestep_benchmark.v1",
        "params": str(params_path),
        "mesh": str(mesh_path),
        "equilibrium": str(equilibrium_path),
        "device_backend_hint": device_backend_hint,
        "process": process_summary(),
        "runtime_config": runtime_config.to_parallelization_dict(),
        "runtime_layout": layout.report(),
        "step_mode": str(args.step_mode),
        "step_diagnostics": bool(args.step_diagnostics),
        "section_blocking": bool(args.section_blocking),
        "section_static_ohm_b_mode": str(args.section_static_ohm_b_mode),
        "section_mu_chunk_size": int(section_mu_chunk_size),
        "diagnostics_compare": bool(args.diagnostics_compare),
        "warmup_steps": int(args.warmup_steps),
        "timed_steps": int(args.timed_steps),
        "solve_initial_fields": bool(args.solve_initial_fields),
        "setup_s": setup_s,
        "shapes": {
            "f": [int(x) for x in base_state.f.shape],
            "phi": [int(x) for x in base_state.phi.shape],
            "local_f": [int(x) for x in sharded_base.f.addressable_shards[0].data.shape],
            "local_phi": [int(x) for x in sharded_base.phi.addressable_shards[0].data.shape],
        },
        "reports": reports,
        "correctness": correctness,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(_json_safe(output), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[runtime-bench] wrote: {args.output}", flush=True)
    return 0


def _configure_jax_platform_env(run) -> str:
    if not bool(run.gpu_offload.use_gpu_offload):
        return "cpu-or-default"
    os.environ.setdefault("JAX_PLATFORMS", "cuda")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")
    return "cuda"


def _with_n_levels(context, n_levels: int | None):
    if n_levels is None:
        return context
    if int(n_levels) < 1:
        raise ValueError(f"n_levels must be >= 1, got {n_levels}")
    return replace(
        context,
        run=replace(context.run, mesh=replace(context.run.mesh, n_levels=int(n_levels))),
    )


def _time_initial_solve(name: str, solve_fn, state):
    print(f"[runtime-bench] {name} initial field solve start", flush=True)
    t0 = perf_counter()
    solved, diagnostics = solve_fn(state)
    _block((solved, diagnostics))
    elapsed = perf_counter() - t0
    report = {
        "elapsed_s": elapsed,
        "diagnostics": solve_diagnostics_to_dict(diagnostics),
    }
    print(f"[runtime-bench] {name} initial field solve elapsed: {elapsed:.6f}s", flush=True)
    return solved, report


def _run_case(
    name: str,
    state,
    static,
    solver_state,
    *,
    layout,
    step_mode: str,
    collect_diagnostics: bool,
    section_blocking: bool,
    static_ohm_b_mode: str,
    section_mu_chunk_size: int,
    warmup_steps: int,
    timed_steps: int,
    precompile: bool,
):
    print(
        f"[runtime-bench] case={name} mode={step_mode} collect_diagnostics={collect_diagnostics}",
        flush=True,
    )
    runner = _make_runner(
        static,
        solver_state,
        layout=layout,
        step_mode=step_mode,
        collect_diagnostics=collect_diagnostics,
        section_blocking=section_blocking,
        static_ohm_b_mode=static_ohm_b_mode,
        section_mu_chunk_size=section_mu_chunk_size,
    )
    compile_s = 0.0
    if bool(precompile) and hasattr(runner, "precompile"):
        t0 = perf_counter()
        runner.precompile(state)
        compile_s = perf_counter() - t0
        print(f"[runtime-bench] {name} precompile elapsed: {compile_s:.6f}s", flush=True)
    precompile_report = list(getattr(runner, "precompile_report", []))

    warmup = []
    for index in range(int(warmup_steps)):
        t0 = perf_counter()
        state, diagnostics = runner(state)
        _block((state, diagnostics))
        elapsed = perf_counter() - t0
        warmup.append({"step": index + 1, "elapsed_s": elapsed})
        print(f"[runtime-bench] {name} warmup {index + 1}: {elapsed:.6f}s", flush=True)

    timed = []
    last_diagnostics = None
    for index in range(int(timed_steps)):
        t0 = perf_counter()
        state, diagnostics = runner(state)
        _block((state, diagnostics))
        elapsed = perf_counter() - t0
        timed.append({"step": index + 1, "elapsed_s": elapsed})
        last_diagnostics = diagnostics
        print(f"[runtime-bench] {name} timed {index + 1}: {elapsed:.6f}s", flush=True)

    values = [float(item["elapsed_s"]) for item in timed]
    summary = _timing_summary(values)
    print(f"[runtime-bench] {name} summary: {summary}", flush=True)
    return (
        {
            "collect_diagnostics": bool(collect_diagnostics),
            "compile_s": compile_s,
            "precompile_report": precompile_report,
            "warmup": warmup,
            "timed": timed,
            "timing_summary": summary,
        },
        state,
        last_diagnostics,
    )


def _make_runner(
    static,
    solver_state,
    *,
    layout,
    step_mode: str,
    collect_diagnostics: bool,
    section_blocking: bool,
    static_ohm_b_mode: str,
    section_mu_chunk_size: int,
):
    if step_mode in {"stage-fused", "stage-fused-lowmem"}:
        lowmem = step_mode == "stage-fused-lowmem"
        if layout is None:
            runner = make_stage_fused_runner(
                static,
                solver_state=solver_state,
                block_between_stages=lowmem,
                split_accumulate=lowmem,
            )
        else:
            runner = make_stage_fused_sharded_runner(
                static,
                layout,
                solver_state=solver_state,
                block_between_stages=lowmem,
                split_accumulate=lowmem,
                collect_diagnostics=collect_diagnostics,
            )

        def step(state):
            return runner(state, n_steps=1)

        def precompile(state):
            runner.precompile(state)
            step.precompile_report = list(getattr(runner, "precompile_report", []))

        step.precompile = precompile
        step.precompile_report = []
        return step

    if step_mode == "sectioned":
        if layout is None:
            raise ValueError("runtime sharding benchmark sectioned mode is currently sharded-only")
        runner = make_sectioned_sharded_runner(
            static,
            layout,
            solver_state=solver_state,
            block_between_sections=bool(section_blocking),
            collect_diagnostics=collect_diagnostics,
            static_ohm_b_mode=str(static_ohm_b_mode),
            section_mu_chunk_size=section_mu_chunk_size,
        )

        def step(state):
            return runner(state, n_steps=1)

        def precompile(state):
            runner.precompile(state)
            step.precompile_report = list(getattr(runner, "precompile_report", []))

        step.precompile = precompile
        step.precompile_report = []
        return step

    if step_mode == "eager":
        if layout is None:
            return lambda state: rk4_step(state, static, solver_state)
        return lambda state: rk4_step_sharded_spmd(
            state,
            static,
            layout,
            solver_state=solver_state,
            collect_diagnostics=collect_diagnostics,
        )

    if step_mode != "jit":
        raise ValueError(f"unknown step_mode: {step_mode!r}")

    import jax

    if layout is None:
        fn = jax.jit(lambda state: rk4_step(state, static, solver_state))
    else:
        fn = jax.jit(
            lambda state: rk4_step_sharded_spmd(
                state,
                static,
                layout,
                solver_state=solver_state,
                collect_diagnostics=collect_diagnostics,
            )
        )
    compiled = None

    def step(state):
        if compiled is None:
            return fn(state)
        return compiled(state)

    def precompile(state):
        nonlocal compiled
        compiled = fn.lower(state).compile()

    step.precompile = precompile
    return step


def _timing_summary(values: list[float]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "mean_s": float(mean(values)),
        "median_s": float(median(values)),
        "min_s": float(min(values)),
        "max_s": float(max(values)),
        "std_s": float(np.std(np.asarray(values, dtype=np.float64))),
    }


def _speedup(reference: dict[str, Any], candidate: dict[str, Any]) -> dict[str, float]:
    return {
        "mean": float(reference["mean_s"]) / float(candidate["mean_s"]),
        "median": float(reference["median_s"]) / float(candidate["median_s"]),
        "min": float(reference["min_s"]) / float(candidate["min_s"]),
    }


def _overhead(fast: dict[str, Any], diagnostics: dict[str, Any]) -> dict[str, float]:
    return {
        "mean_ratio": float(diagnostics["mean_s"]) / float(fast["mean_s"]),
        "mean_extra_s": float(diagnostics["mean_s"]) - float(fast["mean_s"]),
        "median_ratio": float(diagnostics["median_s"]) / float(fast["median_s"]),
        "median_extra_s": float(diagnostics["median_s"]) - float(fast["median_s"]),
    }


def _resolve_section_mu_chunk_size(value: int | None, state, layout) -> int:
    kinetic = getattr(layout, "kinetic", None)
    if kinetic is not None:
        mu_partitions = int(kinetic.mu)
    else:
        mesh = getattr(layout, "mesh", layout)
        mu_partitions = int(getattr(mesh, "shape", {}).get("mu", 1))
    if int(state.f.shape[-1]) % mu_partitions != 0:
        raise ValueError(
            "section_mu_chunk_size resolution requires global mu size divisible by mu partitions; "
            f"got mu_size={int(state.f.shape[-1])}, mu_partitions={mu_partitions}"
        )
    local_mu_size = int(state.f.shape[-1]) // mu_partitions
    chunk_size = local_mu_size if value is None else int(value)
    if chunk_size <= 0:
        raise ValueError(f"section_mu_chunk_size must be positive; got {chunk_size}")
    if chunk_size > local_mu_size:
        raise ValueError(
            "section_mu_chunk_size cannot exceed local mu size; "
            f"got section_mu_chunk_size={chunk_size}, local_mu_size={local_mu_size}"
        )
    if local_mu_size % chunk_size != 0:
        raise ValueError(
            "section_mu_chunk_size must divide local mu size to keep a single compiled chunk shape; "
            f"got section_mu_chunk_size={chunk_size}, local_mu_size={local_mu_size}"
        )
    return chunk_size


def _state_error_report(reference, candidate) -> dict[str, float]:
    import jax.numpy as jnp

    return {
        "f_max_abs": float(jnp.max(jnp.abs(reference.f - candidate.f))),
        "phi_max_abs": float(jnp.max(jnp.abs(reference.phi - candidate.phi))),
        "apar_max_abs": float(jnp.max(jnp.abs(reference.apar - candidate.apar))),
        "bpar_max_abs": float(jnp.max(jnp.abs(reference.bpar - candidate.bpar))),
    }


def _block(value) -> None:
    if hasattr(value, "block_until_ready"):
        value.block_until_ready()
        return
    if isinstance(value, dict):
        for item in value.values():
            _block(item)
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            _block(item)
        return
    if hasattr(value, "_asdict"):
        for item in value:
            _block(item)


def _json_safe(value):
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            return value.item()
        except ValueError:
            pass
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    return value


if __name__ == "__main__":
    raise SystemExit(main())
