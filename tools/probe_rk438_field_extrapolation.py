#!/usr/bin/env python
"""Probe field extrapolation on RK4 3/8 stages.

This tool does not feed extrapolated fields back into the timestep. It runs the
refactor direct solver exactly, records the exact stage fields, and compares
extrapolants against those exact stage fields.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from genejax_refactor.field_solver.runtime import (  # noqa: E402
    field_initial_guess_from_outputs,
    field_initial_guess_from_state,
    solve_fields_for_state,
)
from genejax_refactor.field_solver.stage import FieldInitialGuess  # noqa: E402
from genejax_refactor.numerics.time_integration import RK4_3_8  # noqa: E402
from genejax_refactor.state import FieldState  # noqa: E402
from genejax_refactor.timestep.direct_runner import (  # noqa: E402
    evaluate_direct_stage,
    stage_state_from_derivatives,
    state_update,
)
from genejax_refactor.workflows import (  # noqa: E402
    RunRequest,
    allocate_initial_state_from_request,
    build_static_model_from_request,
    build_step_context,
)
from genejax_refactor.workflows.execution import runtime_layout_for_request  # noqa: E402

FIELD_NAMES = ("phi", "apar", "epar")


@dataclass(frozen=True)
class EndpointSample:
    time: float
    fields: FieldState


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--equilibrium", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--degrees", type=int, nargs="+", default=(0, 1, 2, 3))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--probe-gmg-iterations",
        action="store_true",
        help="Also solve each exact direct stage with GMG initial guesses and record iteration counts.",
    )
    parser.add_argument("--iterative-tol", type=float, default=1.0e-8)
    parser.add_argument("--iterative-atol", type=float, default=None)
    parser.add_argument("--iterative-maxiter", type=int, default=None)
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Print only compact summaries; full records are still written when --output is provided.",
    )
    parser.add_argument(
        "--no-rolling-linear",
        action="store_false",
        dest="rolling_linear",
        default=True,
        help="Disable linear extrapolation from already solved stages within the current step.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    request = RunRequest.from_paths(
        args.params,
        mesh=args.mesh,
        equilibrium=args.equilibrium,
        field_solver="direct",
        time_scheme="rk4-3/8",
    )
    static_model = build_static_model_from_request(request)
    initial_state = solve_fields_for_state(
        static_model,
        allocate_initial_state_from_request(
            request,
            static_model,
            layout_builder=runtime_layout_for_request,
        ),
    )
    ctx = build_step_context(request, static_model=static_model, initial_state=initial_state)
    gmg_plan = None
    if args.probe_gmg_iterations:
        gmg_request = RunRequest.from_paths(
            args.params,
            mesh=args.mesh,
            equilibrium=args.equilibrium,
            field_solver="gmg",
            iterative_tol=float(args.iterative_tol),
            iterative_atol=args.iterative_atol,
            iterative_maxiter=args.iterative_maxiter,
            time_scheme="rk4",
        )
        gmg_static_model = build_static_model_from_request(gmg_request)
        gmg_plan = build_step_context(
            gmg_request,
            static_model=gmg_static_model,
            initial_state=initial_state,
        ).plan
    step_count = request.n_timesteps if args.steps is None else int(args.steps)
    records, iteration_records = run_probe(
        ctx.plan,
        ctx.state,
        step_count=step_count,
        degrees=tuple(args.degrees),
        rolling_linear=bool(args.rolling_linear),
        gmg_plan=gmg_plan,
    )
    first_step_records = [record for record in records if int(record["step"]) == int(ctx.state.step + 1)]
    first_step_iteration_records = [
        record for record in iteration_records if int(record["step"]) == int(ctx.state.step + 1)
    ]
    report = {
        "schema": "genejax_refactor.rk438_field_extrapolation_probe.v2",
        "params": str(args.params),
        "mesh": str(args.mesh),
        "equilibrium": str(args.equilibrium),
        "dt": float(ctx.plan.dt),
        "steps": int(step_count),
        "degrees": [int(item) for item in args.degrees],
        "rolling_linear": bool(args.rolling_linear),
        "fields": list(FIELD_NAMES),
        "summary_first_step": summarize_records(first_step_records, mature_only=False),
        "summary_first_step_mature": summarize_records(first_step_records, mature_only=True),
        "summary_all": summarize_records(records, mature_only=False),
        "summary_mature": summarize_records(records, mature_only=True),
        "gmg_iteration_probe": bool(args.probe_gmg_iterations),
        "gmg_iteration_summary_first_step": summarize_iteration_records(first_step_iteration_records),
        "gmg_iteration_summary": summarize_iteration_records(iteration_records),
    }
    if not args.summary_only or args.output is not None:
        report["records"] = records
        if args.probe_gmg_iterations:
            report["gmg_iteration_records"] = iteration_records
    text = json.dumps(report, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    if args.summary_only:
        text = json.dumps(
            {
                "schema": report["schema"],
                "dt": report["dt"],
                "steps": report["steps"],
                "summary_first_step": report["summary_first_step"],
                "summary_first_step_mature": report["summary_first_step_mature"],
                "summary_mature": report["summary_mature"],
                "gmg_iteration_summary_first_step": report["gmg_iteration_summary_first_step"],
                "gmg_iteration_summary": report["gmg_iteration_summary"],
            },
            indent=2,
        ) + "\n"
    print(text, end="", flush=True)
    return 0


def run_probe(
    plan,
    state,
    *,
    step_count: int,
    degrees: tuple[int, ...],
    rolling_linear: bool,
    gmg_plan=None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    history = [EndpointSample(time=float(state.time), fields=state.fields)]
    records: list[dict[str, Any]] = []
    iteration_records: list[dict[str, Any]] = []
    for _ in range(int(step_count)):
        state, step_records, step_iteration_records = run_one_exact_rk438_step_with_extrapolation_probe(
            plan,
            state,
            history=tuple(history),
            degrees=degrees,
            rolling_linear=rolling_linear,
            gmg_plan=gmg_plan,
        )
        records.extend(step_records)
        iteration_records.extend(step_iteration_records)
        history.append(EndpointSample(time=float(state.time), fields=state.fields))
    return records, iteration_records


def run_one_exact_rk438_step_with_extrapolation_probe(
    plan,
    state,
    *,
    history: tuple[EndpointSample, ...],
    degrees: tuple[int, ...],
    rolling_linear: bool,
    gmg_plan=None,
):
    accumulated = state
    derivatives = []
    previous_field_guess = field_initial_guess_from_state(state)
    rolling_samples: list[EndpointSample] = []
    records = []
    iteration_records = []

    for stage_index, (node, weight) in enumerate(zip(RK4_3_8.nodes, RK4_3_8.weights, strict=True), start=1):
        stage_time = float(state.time + node * plan.dt)
        rolling_prediction = None
        if rolling_linear and rolling_samples:
            rolling_prediction = extrapolate_fields(tuple(rolling_samples), stage_time, requested_degree=1)
        if stage_index == 1:
            stage_state = state
        else:
            stage_state = stage_state_from_derivatives(
                state,
                derivatives,
                coefficients=RK4_3_8.stage_coefficients[stage_index - 1],
                dt=float(plan.dt),
                stage_time=stage_time,
            )
            stage_state = solve_fields_for_state(
                plan.static_model,
                stage_state,
                initial_guess=previous_field_guess,
                materialize=False,
            )

        outputs = evaluate_direct_stage(
            plan,
            stage_state,
            stage_time=stage_time,
            stage_index=stage_index,
            field_guess=previous_field_guess,
        )
        exact_fields = FieldState(
            phi=outputs.fields.phi,
            apar=outputs.fields.apar,
            bpar=outputs.fields.bpar,
            epar=outputs.fields.epar,
        )
        for degree in degrees:
            predicted = extrapolate_fields(history, stage_time, requested_degree=int(degree))
            records.append(
                {
                    "predictor": "endpoint_history",
                    "step": int(state.step + 1),
                    "step_start_time": float(state.time),
                    "stage_index": int(stage_index),
                    "stage_node": float(node),
                    "stage_time": float(stage_time),
                    "requested_degree": int(degree),
                    "actual_degree": int(predicted["actual_degree"]),
                    "field_errors": compare_fields(predicted["fields"], exact_fields),
                }
            )
            if gmg_plan is not None and int(degree) == 1:
                endpoint_outputs = evaluate_direct_stage(
                    gmg_plan,
                    stage_state,
                    stage_time=stage_time,
                    stage_index=stage_index,
                    field_guess=field_initial_guess_from_field_state(predicted["fields"]),
                )
                iteration_records.append(
                    gmg_iteration_record(
                        endpoint_outputs.diagnostics.field_solve,
                        predictor="endpoint_history",
                        step=int(state.step + 1),
                        stage_index=int(stage_index),
                        stage_node=float(node),
                        actual_degree=int(predicted["actual_degree"]),
                    )
                )
        if gmg_plan is not None:
            baseline_outputs = evaluate_direct_stage(
                gmg_plan,
                stage_state,
                stage_time=stage_time,
                stage_index=stage_index,
                field_guess=previous_field_guess,
            )
            iteration_records.append(
                gmg_iteration_record(
                    baseline_outputs.diagnostics.field_solve,
                    predictor="previous_stage",
                    step=int(state.step + 1),
                    stage_index=int(stage_index),
                    stage_node=float(node),
                    actual_degree=0,
                )
            )
        if rolling_prediction is not None:
            records.append(
                {
                    "predictor": "rolling_stage_linear",
                    "step": int(state.step + 1),
                    "step_start_time": float(state.time),
                    "stage_index": int(stage_index),
                    "stage_node": float(node),
                    "stage_time": float(stage_time),
                    "requested_degree": 1,
                    "actual_degree": int(rolling_prediction["actual_degree"]),
                    "field_errors": compare_fields(rolling_prediction["fields"], exact_fields),
                }
            )
            if gmg_plan is not None:
                rolling_outputs = evaluate_direct_stage(
                    gmg_plan,
                    stage_state,
                    stage_time=stage_time,
                    stage_index=stage_index,
                    field_guess=field_initial_guess_from_field_state(rolling_prediction["fields"]),
                )
                iteration_records.append(
                    gmg_iteration_record(
                        rolling_outputs.diagnostics.field_solve,
                        predictor="rolling_stage_linear",
                        step=int(state.step + 1),
                        stage_index=int(stage_index),
                        stage_node=float(node),
                        actual_degree=int(rolling_prediction["actual_degree"]),
                    )
                )
        rolling_samples.append(EndpointSample(time=stage_time, fields=exact_fields))

        derivative = outputs.full.total
        accumulated = state_update(
            accumulated,
            derivative,
            weight * plan.dt,
            state.time,
        )
        derivatives.append(derivative)
        previous_field_guess = field_initial_guess_from_outputs(outputs.fields)

    next_state = replace(
        accumulated,
        time=float(state.time + plan.dt),
        step=int(state.step + 1),
        fields=replace(accumulated.fields, epar=previous_field_guess.epar),
    )
    final_state = solve_fields_for_state(
        plan.static_model,
        next_state,
        initial_guess=previous_field_guess,
        materialize=False,
    )
    return final_state, records, iteration_records


def field_initial_guess_from_field_state(fields: FieldState) -> FieldInitialGuess:
    return FieldInitialGuess(phi=fields.phi, apar=fields.apar, epar=fields.epar)


def gmg_iteration_record(diagnostics, *, predictor: str, step: int, stage_index: int, stage_node: float, actual_degree: int):
    return {
        "predictor": predictor,
        "step": int(step),
        "stage_index": int(stage_index),
        "stage_node": float(stage_node),
        "actual_degree": int(actual_degree),
        "iterations": {
            "quasineutrality": int(np.asarray(diagnostics.quasineutrality.iterations)),
            "ampere": int(np.asarray(diagnostics.ampere.iterations)),
            "ohm": None if diagnostics.ohm is None else int(np.asarray(diagnostics.ohm.iterations)),
        },
        "relative_residual": {
            "quasineutrality": float(np.asarray(diagnostics.quasineutrality.max_relative_residual)),
            "ampere": float(np.asarray(diagnostics.ampere.max_relative_residual)),
            "ohm": None
            if diagnostics.ohm is None
            else float(np.asarray(diagnostics.ohm.max_relative_residual)),
        },
    }


def extrapolate_fields(history: tuple[EndpointSample, ...], stage_time: float, *, requested_degree: int) -> dict[str, Any]:
    if not history:
        raise ValueError("field extrapolation requires at least one endpoint sample")
    actual_degree = min(int(requested_degree), len(history) - 1)
    samples = history[-(actual_degree + 1) :]
    predicted = {}
    for name in FIELD_NAMES:
        arrays = [getattr(sample.fields, name) for sample in samples]
        if any(array is None for array in arrays):
            predicted[name] = None
            continue
        value = jnp.zeros_like(jnp.asarray(arrays[-1], dtype=jnp.float64))
        for sample_index, sample in enumerate(samples):
            basis = 1.0
            for other_index, other in enumerate(samples):
                if other_index == sample_index:
                    continue
                basis *= (float(stage_time) - float(other.time)) / (float(sample.time) - float(other.time))
            value = value + jnp.asarray(basis, dtype=jnp.float64) * jnp.asarray(arrays[sample_index], dtype=jnp.float64)
        predicted[name] = value
    return {"actual_degree": actual_degree, "fields": FieldState(**predicted)}


def compare_fields(predicted: FieldState, exact: FieldState) -> dict[str, Any]:
    return {
        name: array_error_stats(getattr(predicted, name), getattr(exact, name))
        for name in FIELD_NAMES
        if getattr(predicted, name) is not None and getattr(exact, name) is not None
    }


def array_error_stats(predicted, exact) -> dict[str, float]:
    pred = np.asarray(predicted, dtype=np.float64)
    ref = np.asarray(exact, dtype=np.float64)
    diff = pred - ref
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    l2 = float(np.linalg.norm(diff.ravel()))
    ref_l2 = float(np.linalg.norm(ref.ravel()))
    ref_max = float(np.max(np.abs(ref))) if ref.size else 0.0
    return {
        "max_abs": max_abs,
        "rel_l2": l2 / max(ref_l2, 1.0e-300),
        "rel_max": max_abs / max(ref_max, 1.0e-300),
        "exact_l2": ref_l2,
        "exact_max_abs": ref_max,
    }


def summarize_records(records: list[dict[str, Any]], *, mature_only: bool) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for record in records:
        if mature_only and (
            int(record["stage_index"]) == 1 or int(record["actual_degree"]) != int(record["requested_degree"])
        ):
            continue
        degree_key = f"{record.get('predictor', 'endpoint_history')}_degree_{record['requested_degree']}"
        degree_summary = summary.setdefault(degree_key, {})
        for field, stats in record["field_errors"].items():
            field_summary = degree_summary.setdefault(
                field,
                {
                    "count": 0,
                    "max_abs": 0.0,
                    "max_rel_l2": 0.0,
                    "max_rel_max": 0.0,
                    "rel_l2_values": [],
                },
            )
            field_summary["count"] += 1
            field_summary["max_abs"] = max(field_summary["max_abs"], float(stats["max_abs"]))
            field_summary["max_rel_l2"] = max(field_summary["max_rel_l2"], float(stats["rel_l2"]))
            field_summary["max_rel_max"] = max(field_summary["max_rel_max"], float(stats["rel_max"]))
            field_summary["rel_l2_values"].append(float(stats["rel_l2"]))
    return _finalize_summary(summary)


def summarize_iteration_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for record in records:
        predictor_summary = summary.setdefault(record["predictor"], {})
        for equation, iterations in record["iterations"].items():
            if iterations is None:
                continue
            equation_summary = predictor_summary.setdefault(
                equation,
                {
                    "count": 0,
                    "min": None,
                    "max": 0,
                    "sum": 0,
                    "values": [],
                },
            )
            iteration_count = int(iterations)
            equation_summary["count"] += 1
            equation_summary["sum"] += iteration_count
            equation_summary["max"] = max(int(equation_summary["max"]), iteration_count)
            equation_summary["min"] = (
                iteration_count
                if equation_summary["min"] is None
                else min(int(equation_summary["min"]), iteration_count)
            )
            equation_summary["values"].append(iteration_count)
    finalized = {}
    for predictor, predictor_summary in summary.items():
        finalized[predictor] = {}
        for equation, equation_summary in predictor_summary.items():
            values = np.asarray(equation_summary.pop("values"), dtype=np.float64)
            count = int(equation_summary["count"])
            finalized[predictor][equation] = {
                **equation_summary,
                "mean": float(equation_summary["sum"] / count) if count else 0.0,
                "median": float(np.median(values)) if values.size else 0.0,
            }
    return finalized


def _finalize_summary(summary: dict[str, Any]) -> dict[str, Any]:
    finalized = {}
    for degree_key, degree_summary in summary.items():
        finalized[degree_key] = {}
        for field, field_summary in degree_summary.items():
            values = np.asarray(field_summary.pop("rel_l2_values"), dtype=np.float64)
            finalized[degree_key][field] = {
                **field_summary,
                "mean_rel_l2": float(np.mean(values)) if values.size else 0.0,
                "median_rel_l2": float(np.median(values)) if values.size else 0.0,
                "p95_rel_l2": float(np.percentile(values, 95)) if values.size else 0.0,
            }
    return finalized


if __name__ == "__main__":
    raise SystemExit(main())
