#!/usr/bin/env python
"""Run a GeneJAX refactor case while streaming cadence outputs."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from genejax_refactor.field_solver.runtime import solve_fields_for_state  # noqa: E402
from genejax_refactor.field_solver.stage import GMGPolicy  # noqa: E402
from genejax_refactor.runtime.step import run_one_step  # noqa: E402
from genejax_refactor.workflows import (  # noqa: E402
    RunRequest,
    allocate_initial_state_from_request,
    build_static_model_from_request,
    build_step_context,
)
from genejax_refactor.workflows.execution import runtime_layout_for_request  # noqa: E402
from genejax_refactor.workflows.output import write_initial_outputs, write_step_outputs  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--equilibrium", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--field-solver", choices=("direct", "gmg"), default="gmg")
    parser.add_argument("--time-scheme", choices=("rk4", "rk4-3/8", "ab4"), default="rk4")
    parser.add_argument("--gmg-preconditioner-precision", choices=("fp32", "fp64"), default="fp32")
    parser.add_argument("--iterative-tol", type=float, default=1.0e-8)
    parser.add_argument("--iterative-atol", type=float, default=None)
    parser.add_argument("--iterative-maxiter", type=int, default=None)
    parser.add_argument("--initial-field-solver", choices=("same", "direct"), default="same")
    parser.add_argument("--initial-field-tol", type=float, default=None)
    parser.add_argument("--initial-field-atol", type=float, default=None)
    parser.add_argument("--initial-field-maxiter", type=int, default=None)
    parser.add_argument("--initial-field-preconditioner-precision", choices=("fp32", "fp64"), default=None)
    parser.add_argument("--restart-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    devices = jax.devices()
    platform = devices[0].platform
    device_kind = getattr(devices[0], "device_kind", str(devices[0]))
    print(
        f"[stream] platform={platform} device={device_kind} "
        f"field_solver={args.field_solver} time_scheme={args.time_scheme}",
        file=sys.stderr,
        flush=True,
    )
    request = RunRequest.from_paths(
        args.params,
        mesh=args.mesh,
        equilibrium=args.equilibrium,
        output_dir=args.output_dir,
        field_solver=args.field_solver,
        iterative_tol=args.iterative_tol,
        iterative_atol=args.iterative_atol,
        iterative_maxiter=args.iterative_maxiter,
        gmg_preconditioner_precision=args.gmg_preconditioner_precision,
        time_scheme=args.time_scheme,
        restart_dir=args.restart_dir,
    )
    static_model = build_static_model_from_request(request)
    initial_static_model = _initial_static_model(request, static_model, args)
    initial_state = solve_fields_for_state(
        initial_static_model,
        allocate_initial_state_from_request(
            request,
            static_model,
            layout_builder=runtime_layout_for_request,
        ),
    )
    ctx = build_step_context(request, static_model=static_model, initial_state=initial_state)
    manifest: list[dict] = []
    manifest.extend(write_initial_outputs(request, ctx.state))
    state = ctx.state
    step_times = []
    start = time.perf_counter()
    for index in range(int(request.n_timesteps)):
        t0 = time.perf_counter()
        result = run_one_step(ctx.plan, state, step_function=ctx.step_function)
        jax.block_until_ready(result.state.distribution)
        elapsed = time.perf_counter() - t0
        state = result.state
        step_times.append(elapsed)
        manifest.extend(write_step_outputs(request, state, diagnostics=result.diagnostics))
        if int(state.step) % max(int(request.run.time_loop.steps_diagnostics), 1) == 0:
            print(
                f"[stream] step {int(state.step)}/{int(request.n_timesteps)} "
                f"time={float(state.time):.8e} step_s={elapsed:.3f}",
                file=sys.stderr,
                flush=True,
            )
        del result
    total_elapsed = time.perf_counter() - start
    step_times_arr = np.asarray(step_times, dtype=np.float64)
    summary = {
        "schema": "genejax_refactor.streaming_run_summary.v1",
        "platform": str(platform),
        "device": str(device_kind),
        "params": str(args.params),
        "mesh": str(args.mesh),
        "equilibrium": str(args.equilibrium),
        "output_dir": str(args.output_dir),
        "field_solver": str(args.field_solver),
        "time_scheme": str(args.time_scheme),
        "n_timesteps": int(request.n_timesteps),
        "dt": float(request.dt),
        "final_step": int(state.step),
        "final_time": float(state.time),
        "steps_diagnostics": int(request.run.time_loop.steps_diagnostics),
        "steps_checkpoint": int(request.run.time_loop.steps_checkpoint),
        "initial_field_solve": _initial_field_solve_summary(args),
        "total_elapsed_s": round(float(total_elapsed), 4),
        "step_times_s": [round(float(value), 4) for value in step_times],
        "mean_step_s": round(float(step_times_arr.mean()), 4),
        "min_step_s": round(float(step_times_arr.min()), 4),
        "max_step_s": round(float(step_times_arr.max()), 4),
        "std_step_s": round(float(step_times_arr.std()), 4),
        "field_galerkin": _field_galerkin_summary(static_model),
        "output_manifest": manifest,
    }
    (args.output_dir / "streaming_run_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary), flush=True)
    return 0


def _initial_static_model(request, static_model, args):
    if args.initial_field_solver == "direct":
        if _has_custom_initial_gmg_policy(args):
            raise ValueError("initial GMG tolerance flags are only valid with --initial-field-solver same")
        initial_request = replace(request, field_solver="direct")
        return build_static_model_from_request(initial_request)
    if args.initial_field_solver != "same":
        raise ValueError(f"unsupported initial field solver: {args.initial_field_solver!r}")
    if not _has_custom_initial_gmg_policy(args):
        return static_model
    policies = _initial_gmg_policies(static_model, args)
    return replace(static_model, policies=policies)


def _has_custom_initial_gmg_policy(args) -> bool:
    return (
        args.initial_field_tol is not None
        or args.initial_field_atol is not None
        or args.initial_field_maxiter is not None
        or args.initial_field_preconditioner_precision is not None
    )


def _initial_gmg_policies(static_model, args):
    if (
        args.initial_field_tol is None
        and args.initial_field_atol is None
        and args.initial_field_maxiter is None
        and args.initial_field_preconditioner_precision is None
    ):
        return static_model.policies
    policies = dict(static_model.policies)
    field_policy = dict(policies["field"])
    policy = field_policy.get("policy")
    if not isinstance(policy, GMGPolicy):
        raise TypeError("custom initial field solve currently expects a GMGPolicy")
    field_policy["policy"] = replace(
        policy,
        tol=float(policy.tol if args.initial_field_tol is None else args.initial_field_tol),
        atol=float(policy.atol if args.initial_field_atol is None else args.initial_field_atol),
        maxiter=int(policy.maxiter if args.initial_field_maxiter is None else args.initial_field_maxiter),
        preconditioner_precision=str(
            policy.preconditioner_precision
            if args.initial_field_preconditioner_precision is None
            else args.initial_field_preconditioner_precision
        ),
    )
    policies["field"] = field_policy
    return policies


def _initial_field_solve_summary(args) -> dict:
    return {
        "solver": str(args.initial_field_solver),
        "tol": None if args.initial_field_tol is None else float(args.initial_field_tol),
        "atol": None if args.initial_field_atol is None else float(args.initial_field_atol),
        "maxiter": None if args.initial_field_maxiter is None else int(args.initial_field_maxiter),
        "preconditioner_precision": args.initial_field_preconditioner_precision,
    }


def _field_galerkin_summary(static_model) -> dict | None:
    field_policy = static_model.policies.get("field", {})
    runner = field_policy.get("sectioned_rk4_runner_custom") or field_policy.get("sectioned_rk4_runner")
    if runner is None:
        return None
    qn = getattr(runner, "qn_galerkin_stats", None)
    ampere = getattr(runner, "ampere_cheb_stats", None)
    if qn is None and ampere is None:
        return None
    events = getattr(runner, "galerkin_events", ())
    return {
        "quasineutrality": None if qn is None else dict(qn),
        "ampere": None if ampere is None else dict(ampere),
        "events": {
            "total": int(len(events)),
            "fallback": int(sum(1 for event in events if event.get("decision") == "fallback")),
            "accepted": int(sum(1 for event in events if event.get("decision") == "accepted")),
            "exact": int(sum(1 for event in events if event.get("decision") == "exact")),
        },
    }


if __name__ == "__main__":
    raise SystemExit(main())
