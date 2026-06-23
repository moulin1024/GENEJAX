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

from genejax_refactor.field_solver.equations import (  # noqa: E402
    assemble_ampere_request,
    assemble_ohm_request,
    assemble_quasineutrality_request,
)
from genejax_refactor.field_solver.gmg import solve_field_operator_gmg_batched  # noqa: E402
from genejax_refactor.field_solver.inputs import build_maxwell_field_inputs  # noqa: E402
from genejax_refactor.field_solver.operators import (  # noqa: E402
    field_matvec_batched,
    materialize_operator_coeffs,
)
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
        "--probe-ampere-recycling",
        action="store_true",
        help="Project Ampere residual onto recent solved correction vectors without feeding it back.",
    )
    parser.add_argument(
        "--probe-ampere-recycling-iterations",
        action="store_true",
        help="Solve Ampere-only GMG/BiCGSTAB with previous and projected recycled initial guesses.",
    )
    parser.add_argument(
        "--probe-maxwell-recycling-iterations",
        action="store_true",
        help="Solve coupled Maxwell GMG/BiCGSTAB with qn+Ampere recycled initial guesses.",
    )
    parser.add_argument(
        "--probe-ohm-recycling-iterations",
        action="store_true",
        help="Solve Ohm-law GMG/BiCGSTAB with previous and projected recycled initial guesses.",
    )
    parser.add_argument(
        "--probe-ampere-polynomial",
        action="store_true",
        help="Apply an Ampere-only polynomial smoother from the previous-stage guess without feeding it back.",
    )
    parser.add_argument("--polynomial-method", choices=("jacobi", "chebyshev"), default="jacobi")
    parser.add_argument("--polynomial-spectrum", choices=("gershgorin", "ritz", "both"), default="gershgorin")
    parser.add_argument("--polynomial-steps", type=int, nargs="+", default=(1, 2, 4, 8, 16, 32))
    parser.add_argument("--polynomial-damping", type=float, default=0.8)
    parser.add_argument("--polynomial-lambda-min-fraction", type=float, default=1.0e-2)
    parser.add_argument("--polynomial-ritz-dim", type=int, default=16)
    parser.add_argument("--polynomial-ritz-lower-safety", type=float, default=0.8)
    parser.add_argument("--polynomial-ritz-upper-safety", type=float, default=1.05)
    parser.add_argument("--polynomial-deflate-rank", type=int, default=0)
    parser.add_argument("--recycle-dim", type=int, default=4)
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
    if (
        args.probe_gmg_iterations
        or args.probe_ampere_recycling_iterations
        or args.probe_maxwell_recycling_iterations
        or args.probe_ohm_recycling_iterations
    ):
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
    (
        records,
        iteration_records,
        recycling_records,
        recycling_iteration_records,
        maxwell_recycling_iteration_records,
        ohm_recycling_iteration_records,
        polynomial_records,
    ) = run_probe(
        ctx.plan,
        ctx.state,
        step_count=step_count,
        degrees=tuple(args.degrees),
        rolling_linear=bool(args.rolling_linear),
        gmg_plan=gmg_plan,
        probe_gmg_iterations=bool(args.probe_gmg_iterations),
        probe_ampere_recycling=bool(
            args.probe_ampere_recycling
            or args.probe_ampere_recycling_iterations
            or args.probe_maxwell_recycling_iterations
        ),
        probe_ampere_recycling_iterations=bool(args.probe_ampere_recycling_iterations),
        probe_maxwell_recycling_iterations=bool(args.probe_maxwell_recycling_iterations),
        probe_ohm_recycling_iterations=bool(args.probe_ohm_recycling_iterations),
        probe_ampere_polynomial=bool(args.probe_ampere_polynomial),
        polynomial_method=str(args.polynomial_method),
        polynomial_spectrum=str(args.polynomial_spectrum),
        polynomial_steps=tuple(int(item) for item in args.polynomial_steps),
        polynomial_damping=float(args.polynomial_damping),
        polynomial_lambda_min_fraction=float(args.polynomial_lambda_min_fraction),
        polynomial_ritz_dim=int(args.polynomial_ritz_dim),
        polynomial_ritz_lower_safety=float(args.polynomial_ritz_lower_safety),
        polynomial_ritz_upper_safety=float(args.polynomial_ritz_upper_safety),
        polynomial_deflate_rank=int(args.polynomial_deflate_rank),
        recycle_dim=int(args.recycle_dim),
    )
    first_step_records = [record for record in records if int(record["step"]) == int(ctx.state.step + 1)]
    first_step_iteration_records = [
        record for record in iteration_records if int(record["step"]) == int(ctx.state.step + 1)
    ]
    first_step_recycling_records = [
        record for record in recycling_records if int(record["step"]) == int(ctx.state.step + 1)
    ]
    first_step_recycling_iteration_records = [
        record for record in recycling_iteration_records if int(record["step"]) == int(ctx.state.step + 1)
    ]
    first_step_maxwell_recycling_iteration_records = [
        record for record in maxwell_recycling_iteration_records if int(record["step"]) == int(ctx.state.step + 1)
    ]
    first_step_ohm_recycling_iteration_records = [
        record for record in ohm_recycling_iteration_records if int(record["step"]) == int(ctx.state.step + 1)
    ]
    first_step_polynomial_records = [
        record for record in polynomial_records if int(record["step"]) == int(ctx.state.step + 1)
    ]
    report = {
        "schema": "genejax_refactor.rk438_field_extrapolation_probe.v3",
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
        "ampere_recycling_probe": bool(args.probe_ampere_recycling or args.probe_ampere_recycling_iterations),
        "ampere_recycling_summary_first_step": summarize_recycling_records(
            [record for record in first_step_recycling_records if record.get("equation") == "ampere"]
        ),
        "ampere_recycling_summary": summarize_recycling_records(
            [record for record in recycling_records if record.get("equation") == "ampere"]
        ),
        "maxwell_recycling_projection_summary_first_step": summarize_recycling_records_by_equation(
            first_step_recycling_records
        ),
        "maxwell_recycling_projection_summary": summarize_recycling_records_by_equation(recycling_records),
        "ampere_recycling_iteration_probe": bool(args.probe_ampere_recycling_iterations),
        "ampere_recycling_iteration_summary_first_step": summarize_ampere_iteration_records(
            first_step_recycling_iteration_records
        ),
        "ampere_recycling_iteration_summary": summarize_ampere_iteration_records(recycling_iteration_records),
        "maxwell_recycling_iteration_probe": bool(args.probe_maxwell_recycling_iterations),
        "maxwell_recycling_iteration_summary_first_step": summarize_ampere_iteration_records(
            first_step_maxwell_recycling_iteration_records
        ),
        "maxwell_recycling_iteration_summary": summarize_ampere_iteration_records(maxwell_recycling_iteration_records),
        "ohm_recycling_iteration_probe": bool(args.probe_ohm_recycling_iterations),
        "ohm_recycling_projection_summary_first_step": summarize_recycling_records(
            [record for record in first_step_recycling_records if record.get("equation") == "ohm"]
        ),
        "ohm_recycling_projection_summary": summarize_recycling_records(
            [record for record in recycling_records if record.get("equation") == "ohm"]
        ),
        "ohm_recycling_iteration_summary_first_step": summarize_ampere_iteration_records(
            first_step_ohm_recycling_iteration_records
        ),
        "ohm_recycling_iteration_summary": summarize_ampere_iteration_records(ohm_recycling_iteration_records),
        "ampere_polynomial_probe": bool(args.probe_ampere_polynomial),
        "ampere_polynomial_summary_first_step": summarize_polynomial_records(first_step_polynomial_records),
        "ampere_polynomial_summary": summarize_polynomial_records(polynomial_records),
    }
    if not args.summary_only or args.output is not None:
        report["records"] = records
        if args.probe_gmg_iterations:
            report["gmg_iteration_records"] = iteration_records
        if args.probe_ampere_recycling:
            report["ampere_recycling_records"] = recycling_records
        if args.probe_ampere_recycling_iterations:
            report["ampere_recycling_records"] = recycling_records
            report["ampere_recycling_iteration_records"] = recycling_iteration_records
        if args.probe_maxwell_recycling_iterations:
            report["maxwell_recycling_records"] = recycling_records
            report["maxwell_recycling_iteration_records"] = maxwell_recycling_iteration_records
        if args.probe_ohm_recycling_iterations:
            report["ohm_recycling_records"] = [
                record for record in recycling_records if record.get("equation") == "ohm"
            ]
            report["ohm_recycling_iteration_records"] = ohm_recycling_iteration_records
        if args.probe_ampere_polynomial:
            report["ampere_polynomial_records"] = polynomial_records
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
                "ampere_recycling_summary_first_step": report["ampere_recycling_summary_first_step"],
                "ampere_recycling_summary": report["ampere_recycling_summary"],
                "ampere_recycling_iteration_summary_first_step": report[
                    "ampere_recycling_iteration_summary_first_step"
                ],
                "ampere_recycling_iteration_summary": report["ampere_recycling_iteration_summary"],
                "maxwell_recycling_projection_summary_first_step": report[
                    "maxwell_recycling_projection_summary_first_step"
                ],
                "maxwell_recycling_projection_summary": report["maxwell_recycling_projection_summary"],
                "maxwell_recycling_iteration_summary_first_step": report[
                    "maxwell_recycling_iteration_summary_first_step"
                ],
                "maxwell_recycling_iteration_summary": report["maxwell_recycling_iteration_summary"],
                "ohm_recycling_projection_summary_first_step": report[
                    "ohm_recycling_projection_summary_first_step"
                ],
                "ohm_recycling_projection_summary": report["ohm_recycling_projection_summary"],
                "ohm_recycling_iteration_summary_first_step": report[
                    "ohm_recycling_iteration_summary_first_step"
                ],
                "ohm_recycling_iteration_summary": report["ohm_recycling_iteration_summary"],
                "ampere_polynomial_summary_first_step": report["ampere_polynomial_summary_first_step"],
                "ampere_polynomial_summary": report["ampere_polynomial_summary"],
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
    probe_gmg_iterations: bool = False,
    probe_ampere_recycling: bool = False,
    probe_ampere_recycling_iterations: bool = False,
    probe_maxwell_recycling_iterations: bool = False,
    probe_ohm_recycling_iterations: bool = False,
    probe_ampere_polynomial: bool = False,
    polynomial_method: str = "jacobi",
    polynomial_spectrum: str = "gershgorin",
    polynomial_steps: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
    polynomial_damping: float = 0.8,
    polynomial_lambda_min_fraction: float = 1.0e-2,
    polynomial_ritz_dim: int = 16,
    polynomial_ritz_lower_safety: float = 0.8,
    polynomial_ritz_upper_safety: float = 1.05,
    polynomial_deflate_rank: int = 0,
    recycle_dim: int = 6,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    history = [EndpointSample(time=float(state.time), fields=state.fields)]
    records: list[dict[str, Any]] = []
    iteration_records: list[dict[str, Any]] = []
    recycling_records: list[dict[str, Any]] = []
    recycling_iteration_records: list[dict[str, Any]] = []
    maxwell_recycling_iteration_records: list[dict[str, Any]] = []
    ohm_recycling_iteration_records: list[dict[str, Any]] = []
    polynomial_records: list[dict[str, Any]] = []
    quasineutrality_recycle_history: list[np.ndarray] = []
    ampere_recycle_history: list[np.ndarray] = []
    ohm_recycle_history: list[np.ndarray] = []
    for _ in range(int(step_count)):
        (
            state,
            step_records,
            step_iteration_records,
            step_recycling_records,
            step_recycling_iteration_records,
            step_maxwell_recycling_iteration_records,
            step_ohm_recycling_iteration_records,
            step_polynomial_records,
        ) = (
            run_one_exact_rk438_step_with_extrapolation_probe(
                plan,
                state,
                history=tuple(history),
                degrees=degrees,
                rolling_linear=rolling_linear,
                gmg_plan=gmg_plan,
                probe_gmg_iterations=probe_gmg_iterations,
                probe_ampere_recycling=probe_ampere_recycling,
                probe_ampere_recycling_iterations=probe_ampere_recycling_iterations,
                probe_maxwell_recycling_iterations=probe_maxwell_recycling_iterations,
                probe_ohm_recycling_iterations=probe_ohm_recycling_iterations,
                probe_ampere_polynomial=probe_ampere_polynomial,
                polynomial_method=polynomial_method,
                polynomial_spectrum=polynomial_spectrum,
                polynomial_steps=polynomial_steps,
                polynomial_damping=polynomial_damping,
                polynomial_lambda_min_fraction=polynomial_lambda_min_fraction,
                polynomial_ritz_dim=polynomial_ritz_dim,
                polynomial_ritz_lower_safety=polynomial_ritz_lower_safety,
                polynomial_ritz_upper_safety=polynomial_ritz_upper_safety,
                polynomial_deflate_rank=polynomial_deflate_rank,
                quasineutrality_recycle_history=quasineutrality_recycle_history,
                ampere_recycle_history=ampere_recycle_history,
                ohm_recycle_history=ohm_recycle_history,
                recycle_dim=recycle_dim,
            )
        )
        records.extend(step_records)
        iteration_records.extend(step_iteration_records)
        recycling_records.extend(step_recycling_records)
        recycling_iteration_records.extend(step_recycling_iteration_records)
        maxwell_recycling_iteration_records.extend(step_maxwell_recycling_iteration_records)
        ohm_recycling_iteration_records.extend(step_ohm_recycling_iteration_records)
        polynomial_records.extend(step_polynomial_records)
        history.append(EndpointSample(time=float(state.time), fields=state.fields))
    return (
        records,
        iteration_records,
        recycling_records,
        recycling_iteration_records,
        maxwell_recycling_iteration_records,
        ohm_recycling_iteration_records,
        polynomial_records,
    )


def run_one_exact_rk438_step_with_extrapolation_probe(
    plan,
    state,
    *,
    history: tuple[EndpointSample, ...],
    degrees: tuple[int, ...],
    rolling_linear: bool,
    gmg_plan=None,
    probe_gmg_iterations: bool = False,
    probe_ampere_recycling: bool = False,
    probe_ampere_recycling_iterations: bool = False,
    probe_maxwell_recycling_iterations: bool = False,
    probe_ohm_recycling_iterations: bool = False,
    probe_ampere_polynomial: bool = False,
    polynomial_method: str = "jacobi",
    polynomial_spectrum: str = "gershgorin",
    polynomial_steps: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
    polynomial_damping: float = 0.8,
    polynomial_lambda_min_fraction: float = 1.0e-2,
    polynomial_ritz_dim: int = 16,
    polynomial_ritz_lower_safety: float = 0.8,
    polynomial_ritz_upper_safety: float = 1.05,
    polynomial_deflate_rank: int = 0,
    quasineutrality_recycle_history: list[np.ndarray] | None = None,
    ampere_recycle_history: list[np.ndarray] | None = None,
    ohm_recycle_history: list[np.ndarray] | None = None,
    recycle_dim: int = 6,
):
    accumulated = state
    derivatives = []
    previous_field_guess = field_initial_guess_from_state(state)
    rolling_samples: list[EndpointSample] = []
    records = []
    iteration_records = []
    recycling_records = []
    recycling_iteration_records = []
    maxwell_recycling_iteration_records = []
    ohm_recycling_iteration_records = []
    polynomial_records = []
    quasineutrality_recycle_history = (
        [] if quasineutrality_recycle_history is None else quasineutrality_recycle_history
    )
    ampere_recycle_history = [] if ampere_recycle_history is None else ampere_recycle_history
    ohm_recycle_history = [] if ohm_recycle_history is None else ohm_recycle_history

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
        quasineutrality_projection = None
        ampere_projection = None
        ohm_projection = None
        if probe_ampere_polynomial and previous_field_guess.apar is not None and exact_fields.apar is not None:
            polynomial_records.extend(
                ampere_polynomial_records(
                    plan.static_model,
                    stage_state.distribution,
                    previous_field_guess.apar,
                    exact_fields.apar,
                    step=int(state.step + 1),
                    stage_index=int(stage_index),
                    stage_node=float(node),
                    method=polynomial_method,
                    spectrum=polynomial_spectrum,
                    steps=tuple(int(item) for item in polynomial_steps),
                    damping=float(polynomial_damping),
                    lambda_min_fraction=float(polynomial_lambda_min_fraction),
                    ritz_dim=int(polynomial_ritz_dim),
                    ritz_lower_safety=float(polynomial_ritz_lower_safety),
                    ritz_upper_safety=float(polynomial_ritz_upper_safety),
                    deflation_basis=tuple(ampere_recycle_history[-max(0, int(polynomial_deflate_rank)) :])
                    if int(polynomial_deflate_rank) > 0
                    else (),
                    deflate_rank=int(polynomial_deflate_rank),
                )
            )
        if probe_ampere_recycling and previous_field_guess.apar is not None:
            if previous_field_guess.phi is not None:
                quasineutrality_projection = field_recycling_projection(
                    plan.static_model,
                    stage_state.distribution,
                    previous_field_guess.phi,
                    quasineutrality_recycle_history,
                    equation="quasineutrality",
                    step=int(state.step + 1),
                    stage_index=int(stage_index),
                    stage_node=float(node),
                    recycle_dim=int(recycle_dim),
                )
                if quasineutrality_projection is not None:
                    recycling_records.append(quasineutrality_projection["record"])
            ampere_projection = field_recycling_projection(
                plan.static_model,
                stage_state.distribution,
                previous_field_guess.apar,
                ampere_recycle_history,
                equation="ampere",
                step=int(state.step + 1),
                stage_index=int(stage_index),
                stage_node=float(node),
                recycle_dim=int(recycle_dim),
            )
            if ampere_projection is not None:
                recycling_records.append(ampere_projection["record"])
                if probe_ampere_recycling_iterations and gmg_plan is not None:
                    policy = gmg_plan.static_model.policies["field"]["policy"]
                    recycling_iteration_records.append(
                        ampere_gmg_iteration_record(
                            ampere_projection,
                            previous_field_guess.apar,
                            policy,
                            predictor="previous_stage",
                        )
                    )
                    recycling_iteration_records.append(
                        ampere_gmg_iteration_record(
                            ampere_projection,
                            ampere_projection["projected_field"],
                            policy,
                            predictor="recycled_projection",
                        )
                    )
                if (
                    probe_maxwell_recycling_iterations
                    and gmg_plan is not None
                    and quasineutrality_projection is not None
                ):
                    policy = gmg_plan.static_model.policies["field"]["policy"]
                    maxwell_recycling_iteration_records.append(
                        maxwell_gmg_iteration_record(
                            quasineutrality_projection,
                            ampere_projection,
                            FieldInitialGuess(phi=previous_field_guess.phi, apar=previous_field_guess.apar),
                            policy,
                            predictor="previous_stage",
                        )
                    )
                    maxwell_recycling_iteration_records.append(
                        maxwell_gmg_iteration_record(
                            quasineutrality_projection,
                            ampere_projection,
                            FieldInitialGuess(
                                phi=quasineutrality_projection["projected_field"],
                                apar=ampere_projection["projected_field"],
                            ),
                            policy,
                            predictor="recycled_projection",
                        )
                    )
        if (
            probe_ohm_recycling_iterations
            and previous_field_guess.epar is not None
            and outputs.ohm_inputs is not None
        ):
            ohm_projection = ohm_recycling_projection(
                plan.static_model,
                outputs.ohm_inputs,
                previous_field_guess.epar,
                ohm_recycle_history,
                step=int(state.step + 1),
                stage_index=int(stage_index),
                stage_node=float(node),
                recycle_dim=int(recycle_dim),
            )
            if ohm_projection is not None:
                recycling_records.append(ohm_projection["record"])
                if gmg_plan is not None:
                    policy = gmg_plan.static_model.policies["field"]["policy"]
                    ohm_recycling_iteration_records.append(
                        ampere_gmg_iteration_record(
                            ohm_projection,
                            previous_field_guess.epar,
                            policy,
                            predictor="previous_stage",
                        )
                    )
                    ohm_recycling_iteration_records.append(
                        ampere_gmg_iteration_record(
                            ohm_projection,
                            ohm_projection["projected_field"],
                            policy,
                            predictor="recycled_projection",
                        )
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
            if probe_gmg_iterations and gmg_plan is not None and int(degree) == 1:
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
        if probe_gmg_iterations and gmg_plan is not None:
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
            if probe_gmg_iterations and gmg_plan is not None:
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
        if probe_ampere_recycling and previous_field_guess.phi is not None and exact_fields.phi is not None:
            append_field_recycle_correction(
                quasineutrality_recycle_history,
                plan.static_model,
                exact_fields.phi,
                previous_field_guess.phi,
                max_history=max(4 * int(recycle_dim), int(recycle_dim)),
            )
        if (
            (probe_ampere_recycling or (probe_ampere_polynomial and int(polynomial_deflate_rank) > 0))
            and previous_field_guess.apar is not None
            and exact_fields.apar is not None
        ):
            append_field_recycle_correction(
                ampere_recycle_history,
                plan.static_model,
                exact_fields.apar,
                previous_field_guess.apar,
                max_history=max(4 * int(recycle_dim), int(recycle_dim)),
            )
        if (
            probe_ohm_recycling_iterations
            and previous_field_guess.epar is not None
            and exact_fields.epar is not None
        ):
            append_field_recycle_correction(
                ohm_recycle_history,
                plan.static_model,
                exact_fields.epar,
                previous_field_guess.epar,
                max_history=max(4 * int(recycle_dim), int(recycle_dim)),
            )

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
    return (
        final_state,
        records,
        iteration_records,
        recycling_records,
        recycling_iteration_records,
        maxwell_recycling_iteration_records,
        ohm_recycling_iteration_records,
        polynomial_records,
    )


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


def ampere_polynomial_records(
    static_model,
    distribution,
    initial_guess,
    exact_apar,
    *,
    step: int,
    stage_index: int,
    stage_node: float,
    method: str,
    spectrum: str,
    steps: tuple[int, ...],
    damping: float,
    lambda_min_fraction: float,
    ritz_dim: int,
    ritz_lower_safety: float,
    ritz_upper_safety: float,
    deflation_basis: tuple[np.ndarray, ...],
    deflate_rank: int,
) -> list[dict[str, Any]]:
    """Run Ampere-only polynomial smoothing diagnostics without feedback."""

    requested_steps = tuple(sorted({int(item) for item in steps if int(item) > 0}))
    if not requested_steps:
        return []
    static = static_model.field_static
    arrays = static.field_solver_arrays
    inner0 = arrays["inner0"]
    field_inputs = build_maxwell_field_inputs(distribution, static_model.field_inputs_static)
    requests = _field_equation_requests("ampere", field_inputs, static_model)
    coeffs = _stack_request_values(tuple(request.coeffs for request in requests))
    rhs = jnp.stack([request.rhs for request in requests], axis=0)
    diag = jnp.stack([request.diag for request in requests], axis=0)
    rhs_inner = _field_rhs_inner(coeffs, rhs, static)
    guess_inner = jnp.asarray(initial_guess, dtype=jnp.float64)[:, inner0]
    diag_inner = jnp.asarray(diag, dtype=jnp.float64)[:, inner0]
    gershgorin_upper = _preconditioned_gershgorin_upper(coeffs, diag_inner)
    gershgorin_lower = jnp.maximum(
        jnp.asarray(float(lambda_min_fraction), dtype=jnp.float64) * gershgorin_upper,
        jnp.asarray(1.0e-12, dtype=jnp.float64),
    )
    initial_residual = rhs_inner - _field_inner_matvec(coeffs, guess_inner, static)
    initial_summary = _relative_residual_summary(initial_residual, rhs_inner)
    spectra = _polynomial_spectra(
        coeffs,
        diag_inner,
        initial_residual,
        static,
        spectrum=str(spectrum),
        gershgorin_lower=gershgorin_lower,
        gershgorin_upper=gershgorin_upper,
        ritz_dim=int(ritz_dim),
        ritz_lower_safety=float(ritz_lower_safety),
        ritz_upper_safety=float(ritz_upper_safety),
    )
    coarse_variants = _polynomial_coarse_variants(
        coeffs,
        rhs_inner,
        guess_inner,
        initial_residual,
        static,
        basis=deflation_basis,
        max_rank=int(deflate_rank),
    )
    out = []
    for coarse_name, coarse_data in coarse_variants:
        start_inner = coarse_data["inner"]
        start_residual_summary = coarse_data["residual_summary"]
        start_field = _full_field_from_inner_batched(
            start_inner,
            static,
            boundary_values=rhs[:, arrays["boundary0"]],
        )
        start_field_error = array_error_stats(start_field, exact_apar)
        for spectrum_name, spectrum_data in spectra:
            lambda_lower = spectrum_data["lambda_lower"]
            lambda_upper = spectrum_data["lambda_upper"]
            for step_count in requested_steps:
                approximate_inner = _polynomial_smooth_inner(
                    coeffs,
                    rhs_inner,
                    start_inner,
                    diag_inner,
                    static,
                    method=str(method),
                    steps=int(step_count),
                    damping=float(damping),
                    lambda_lower=lambda_lower,
                    lambda_upper=lambda_upper,
                )
                approximate_field = _full_field_from_inner_batched(
                    approximate_inner,
                    static,
                    boundary_values=rhs[:, arrays["boundary0"]],
                )
                residual = rhs_inner - _field_inner_matvec(coeffs, approximate_inner, static)
                residual_summary = _relative_residual_summary(residual, rhs_inner)
                out.append(
                    {
                        "equation": "ampere",
                        "predictor": "polynomial",
                        "method": str(method),
                        "spectrum": str(spectrum_name),
                        "coarse": str(coarse_name),
                        "step": int(step),
                        "stage_index": int(stage_index),
                        "stage_node": float(stage_node),
                        "polynomial_steps": int(step_count),
                        "damping": float(damping),
                        "lambda_min_fraction": float(lambda_min_fraction),
                        "ritz_dim": int(ritz_dim),
                        "ritz_lower_safety": float(ritz_lower_safety),
                        "ritz_upper_safety": float(ritz_upper_safety),
                        "deflate_rank": int(deflate_rank),
                        "actual_deflate_rank": int(coarse_data["actual_rank"]),
                        "lambda_upper_max": float(np.max(np.asarray(lambda_upper, dtype=np.float64))),
                        "lambda_upper_min": float(np.min(np.asarray(lambda_upper, dtype=np.float64))),
                        "lambda_lower_max": float(np.max(np.asarray(lambda_lower, dtype=np.float64))),
                        "lambda_lower_min": float(np.min(np.asarray(lambda_lower, dtype=np.float64))),
                        "gershgorin_lambda_upper_max": float(
                            np.max(np.asarray(gershgorin_upper, dtype=np.float64))
                        ),
                        "gershgorin_lambda_lower_min": float(
                            np.min(np.asarray(gershgorin_lower, dtype=np.float64))
                        ),
                        "ritz_lambda_upper_max": spectrum_data.get("ritz_lambda_upper_max"),
                        "ritz_lambda_lower_min": spectrum_data.get("ritz_lambda_lower_min"),
                        "initial_max_relative_residual": initial_summary["max_relative_residual"],
                        "initial_mean_relative_residual": initial_summary["mean_relative_residual"],
                        "coarse_max_relative_residual": start_residual_summary["max_relative_residual"],
                        "coarse_mean_relative_residual": start_residual_summary["mean_relative_residual"],
                        "coarse_reduction_factor": initial_summary["max_relative_residual"]
                        / max(start_residual_summary["max_relative_residual"], 1.0e-300),
                        "coarse_field_error": start_field_error,
                        "max_relative_residual": residual_summary["max_relative_residual"],
                        "mean_relative_residual": residual_summary["mean_relative_residual"],
                        "max_reduction_factor": initial_summary["max_relative_residual"]
                        / max(residual_summary["max_relative_residual"], 1.0e-300),
                        "mean_reduction_factor": initial_summary["mean_relative_residual"]
                        / max(residual_summary["mean_relative_residual"], 1.0e-300),
                        "field_error": array_error_stats(approximate_field, exact_apar),
                    }
                )
    return out


def _polynomial_coarse_variants(
    coeffs,
    rhs_inner,
    guess_inner,
    initial_residual,
    static,
    *,
    basis: tuple[np.ndarray, ...],
    max_rank: int,
):
    variants: list[tuple[str, dict[str, Any]]] = [
        (
            "none",
            {
                "inner": guess_inner,
                "actual_rank": 0,
                "residual_summary": _relative_residual_summary(initial_residual, rhs_inner),
            },
        )
    ]
    if int(max_rank) <= 0:
        return tuple(variants)
    active_basis = tuple(basis[-max(0, int(max_rank)) :])
    if not active_basis:
        return tuple(variants)

    basis_arrays = tuple(jnp.asarray(item, dtype=jnp.float64) for item in active_basis)
    basis_matvecs = tuple(_field_inner_matvec(coeffs, item, static) for item in basis_arrays)
    projected = _project_residual_onto_recycled_space(
        initial_residual,
        rhs_inner,
        basis_arrays,
        basis_matvecs,
    )
    deflated_inner = guess_inner + jnp.asarray(projected["correction_inner"], dtype=jnp.float64)
    deflated_residual = rhs_inner - _field_inner_matvec(coeffs, deflated_inner, static)
    variants.append(
        (
            f"deflated_rank_{len(active_basis)}",
            {
                "inner": deflated_inner,
                "actual_rank": int(len(active_basis)),
                "residual_summary": _relative_residual_summary(deflated_residual, rhs_inner),
            },
        )
    )
    return tuple(variants)


def _polynomial_spectra(
    coeffs,
    diag_inner,
    initial_residual,
    static,
    *,
    spectrum: str,
    gershgorin_lower,
    gershgorin_upper,
    ritz_dim: int,
    ritz_lower_safety: float,
    ritz_upper_safety: float,
):
    spectra = []
    if spectrum in ("gershgorin", "both"):
        spectra.append(
            (
                "gershgorin",
                {
                    "lambda_lower": gershgorin_lower,
                    "lambda_upper": gershgorin_upper,
                    "ritz_lambda_lower_min": None,
                    "ritz_lambda_upper_max": None,
                },
            )
        )
    if spectrum in ("ritz", "both"):
        spectra.append(
            (
                "ritz",
                _preconditioned_ritz_bounds(
                    coeffs,
                    diag_inner,
                    initial_residual,
                    static,
                    dim=int(ritz_dim),
                    lower_safety=float(ritz_lower_safety),
                    upper_safety=float(ritz_upper_safety),
                    fallback_lower=gershgorin_lower,
                    fallback_upper=gershgorin_upper,
                ),
            )
        )
    if not spectra:
        raise ValueError(f"unsupported polynomial spectrum: {spectrum!r}")
    return tuple(spectra)


def _preconditioned_ritz_bounds(
    coeffs,
    diag_inner,
    initial_residual,
    static,
    *,
    dim: int,
    lower_safety: float,
    upper_safety: float,
    fallback_lower,
    fallback_upper,
):
    """Estimate Ritz bounds for D^{-1/2} A D^{-1/2} from the current residual."""

    steps = max(1, int(dim))
    abs_diag = jnp.maximum(jnp.abs(diag_inner), 1.0e-300)
    inv_sqrt_diag = 1.0 / jnp.sqrt(abs_diag)
    start = initial_residual * inv_sqrt_diag
    start_norm = _row_norm(start)
    q = jnp.where(start_norm[:, None] > 1.0e-300, start / jnp.maximum(start_norm[:, None], 1.0e-300), 0.0)
    q_prev = jnp.zeros_like(q)
    beta_prev = jnp.zeros((q.shape[0],), dtype=q.dtype)
    q_basis = []
    alphas = []
    betas = []
    for index in range(steps):
        q_basis.append(q)
        z = inv_sqrt_diag * _field_inner_matvec(coeffs, inv_sqrt_diag * q, static)
        if index:
            z = z - beta_prev[:, None] * q_prev
        alpha = jnp.sum(q * z, axis=1)
        z = z - alpha[:, None] * q
        for basis_vector in q_basis:
            reorth_coeff = jnp.sum(basis_vector * z, axis=1)
            z = z - reorth_coeff[:, None] * basis_vector
        beta = _row_norm(z)
        alphas.append(alpha)
        if index < steps - 1:
            betas.append(beta)
        q_next = jnp.where(beta[:, None] > 1.0e-300, z / jnp.maximum(beta[:, None], 1.0e-300), 0.0)
        q_prev = q
        q = q_next
        beta_prev = beta

    alpha_np = np.asarray(jnp.stack(alphas, axis=1), dtype=np.float64)
    beta_np = np.asarray(jnp.stack(betas, axis=1), dtype=np.float64) if betas else np.zeros((alpha_np.shape[0], 0))
    fallback_lower_np = np.asarray(fallback_lower, dtype=np.float64)
    fallback_upper_np = np.asarray(fallback_upper, dtype=np.float64)
    raw_lower = np.empty((alpha_np.shape[0],), dtype=np.float64)
    raw_upper = np.empty((alpha_np.shape[0],), dtype=np.float64)
    lower = np.empty((alpha_np.shape[0],), dtype=np.float64)
    upper = np.empty((alpha_np.shape[0],), dtype=np.float64)
    for plane_index in range(alpha_np.shape[0]):
        matrix = np.diag(alpha_np[plane_index])
        if beta_np.shape[1]:
            offdiag = beta_np[plane_index]
            matrix += np.diag(offdiag, k=1) + np.diag(offdiag, k=-1)
        eigvals = np.linalg.eigvalsh(matrix)
        positive = eigvals[eigvals > 1.0e-12]
        if positive.size:
            raw_lower[plane_index] = float(np.min(positive))
            raw_upper[plane_index] = float(np.max(positive))
        else:
            raw_lower[plane_index] = float(fallback_lower_np[plane_index])
            raw_upper[plane_index] = float(fallback_upper_np[plane_index])
        lower[plane_index] = max(float(lower_safety) * raw_lower[plane_index], 1.0e-12)
        upper[plane_index] = max(float(upper_safety) * raw_upper[plane_index], lower[plane_index] * (1.0 + 1.0e-12))

    return {
        "lambda_lower": jnp.asarray(lower, dtype=jnp.float64),
        "lambda_upper": jnp.asarray(upper, dtype=jnp.float64),
        "ritz_lambda_lower_min": float(np.min(raw_lower)) if raw_lower.size else None,
        "ritz_lambda_upper_max": float(np.max(raw_upper)) if raw_upper.size else None,
    }


def _polynomial_smooth_inner(
    coeffs,
    rhs_inner,
    guess_inner,
    diag_inner,
    static,
    *,
    method: str,
    steps: int,
    damping: float,
    lambda_lower,
    lambda_upper,
):
    if method == "jacobi":
        return _jacobi_polynomial_inner(
            coeffs,
            rhs_inner,
            guess_inner,
            diag_inner,
            static,
            steps=int(steps),
            damping=float(damping),
            lambda_upper=lambda_upper,
        )
    if method == "chebyshev":
        return _chebyshev_polynomial_inner(
            coeffs,
            rhs_inner,
            guess_inner,
            diag_inner,
            static,
            steps=int(steps),
            damping=float(damping),
            lambda_lower=lambda_lower,
            lambda_upper=lambda_upper,
        )
    raise ValueError(f"unsupported polynomial method: {method!r}")


def _jacobi_polynomial_inner(coeffs, rhs_inner, guess_inner, diag_inner, static, *, steps: int, damping: float, lambda_upper):
    x = guess_inner
    tau = jnp.asarray(float(damping), dtype=jnp.float64) / jnp.maximum(lambda_upper, 1.0e-300)
    for _ in range(int(steps)):
        residual = rhs_inner - _field_inner_matvec(coeffs, x, static)
        x = x + tau[:, None] * _diag_solve(residual, diag_inner)
    return x


def _chebyshev_polynomial_inner(
    coeffs,
    rhs_inner,
    guess_inner,
    diag_inner,
    static,
    *,
    steps: int,
    damping: float,
    lambda_lower,
    lambda_upper,
):
    x = guess_inner
    center = 0.5 * (lambda_upper + lambda_lower)
    radius = 0.5 * (lambda_upper - lambda_lower)
    for index in range(int(steps)):
        angle = (2 * int(index) + 1) * np.pi / (2.0 * int(steps))
        tau = jnp.asarray(float(damping), dtype=jnp.float64) / jnp.maximum(
            center - radius * jnp.cos(jnp.asarray(angle, dtype=jnp.float64)),
            1.0e-300,
        )
        residual = rhs_inner - _field_inner_matvec(coeffs, x, static)
        x = x + tau[:, None] * _diag_solve(residual, diag_inner)
    return x


def _diag_solve(values, diag_inner):
    safe_diag = jnp.where(jnp.abs(diag_inner) > 1.0e-300, diag_inner, jnp.sign(diag_inner) + 1.0)
    return values / safe_diag


def _row_norm(values):
    return jnp.sqrt(jnp.sum(jnp.square(values), axis=1))


def _preconditioned_gershgorin_upper(coeffs, diag_inner):
    materialized = materialize_operator_coeffs(coeffs)
    if materialized.ndim == 2:
        materialized = jnp.broadcast_to(materialized, diag_inner.shape + materialized.shape[-1:])
    row_sum = jnp.sum(jnp.abs(materialized), axis=-1) / jnp.maximum(jnp.abs(diag_inner), 1.0e-300)
    return jnp.maximum(jnp.max(row_sum, axis=1), 1.0e-300)


def _relative_residual_summary(residual, rhs_inner) -> dict[str, float]:
    residual_np = np.asarray(residual, dtype=np.float64)
    rhs_np = np.asarray(rhs_inner, dtype=np.float64)
    values = []
    for plane_index in range(residual_np.shape[0]):
        values.append(
            float(
                np.linalg.norm(residual_np[plane_index])
                / max(float(np.linalg.norm(rhs_np[plane_index])), 1.0e-300)
            )
        )
    values_np = np.asarray(values, dtype=np.float64)
    return {
        "max_relative_residual": float(np.max(values_np)) if values_np.size else 0.0,
        "mean_relative_residual": float(np.mean(values_np)) if values_np.size else 0.0,
    }


def append_field_recycle_correction(
    history: list[np.ndarray],
    static_model,
    exact_field,
    guess_field,
    *,
    max_history: int,
    min_relative_norm: float = 1.0e-14,
) -> None:
    inner0 = static_model.field_static.field_solver_arrays["inner0"]
    exact_inner = np.asarray(exact_field, dtype=np.float64)[:, inner0]
    guess_inner = np.asarray(guess_field, dtype=np.float64)[:, inner0]
    correction = exact_inner - guess_inner
    correction_norm = float(np.linalg.norm(correction.ravel()))
    exact_norm = float(np.linalg.norm(exact_inner.ravel()))
    if correction_norm <= max(min_relative_norm * max(exact_norm, 1.0e-300), 1.0e-300):
        return
    history.append(correction)
    if len(history) > int(max_history):
        del history[: len(history) - int(max_history)]


def field_recycling_projection(
    static_model,
    distribution,
    guess_field,
    history: list[np.ndarray],
    *,
    equation: str,
    step: int,
    stage_index: int,
    stage_node: float,
    recycle_dim: int,
) -> dict[str, Any] | None:
    if int(recycle_dim) <= 0:
        return None
    basis = tuple(history[-max(0, int(recycle_dim)) :])
    if not basis:
        return None
    field_inputs = build_maxwell_field_inputs(distribution, static_model.field_inputs_static)
    requests = _field_equation_requests(equation, field_inputs, static_model)
    return _field_recycling_projection_from_requests(
        static_model,
        guess_field,
        basis,
        requests=requests,
        equation=equation,
        step=step,
        stage_index=stage_index,
        stage_node=stage_node,
    )


def ohm_recycling_projection(
    static_model,
    ohm_inputs,
    guess_field,
    history: list[np.ndarray],
    *,
    step: int,
    stage_index: int,
    stage_node: float,
    recycle_dim: int,
) -> dict[str, Any] | None:
    if int(recycle_dim) <= 0:
        return None
    basis = tuple(history[-max(0, int(recycle_dim)) :])
    if not basis:
        return None
    static = static_model.field_static
    requests = tuple(
        assemble_ohm_request(
            ohm_inputs.lambda_ohm[phi_index],
            ohm_inputs.b_ohm[phi_index],
            static,
            static_model.field_caches,
        )
        for phi_index in range(int(ohm_inputs.b_ohm.shape[0]))
    )
    return _field_recycling_projection_from_requests(
        static_model,
        guess_field,
        basis,
        requests=requests,
        equation="ohm",
        step=step,
        stage_index=stage_index,
        stage_node=stage_node,
    )


def _field_recycling_projection_from_requests(
    static_model,
    guess_field,
    basis: tuple[np.ndarray, ...],
    *,
    requests,
    equation: str,
    step: int,
    stage_index: int,
    stage_node: float,
) -> dict[str, Any]:
    static = static_model.field_static
    arrays = static.field_solver_arrays
    inner0 = arrays["inner0"]
    coeffs = _stack_request_values(tuple(request.coeffs for request in requests))
    rhs = jnp.stack([request.rhs for request in requests], axis=0)
    diag = jnp.stack([request.diag for request in requests], axis=0)
    level_operators = _stack_request_levels(requests)
    rhs_inner = _field_rhs_inner(coeffs, rhs, static)
    guess_inner = jnp.asarray(guess_field, dtype=jnp.float64)[:, inner0]
    initial_residual = rhs_inner - _field_inner_matvec(coeffs, guess_inner, static)

    basis_arrays = tuple(jnp.asarray(item, dtype=jnp.float64) for item in basis)
    basis_matvecs = tuple(_field_inner_matvec(coeffs, item, static) for item in basis_arrays)
    projected = _project_residual_onto_recycled_space(
        initial_residual,
        rhs_inner,
        basis_arrays,
        basis_matvecs,
    )
    projected_inner = guess_inner + jnp.asarray(projected["correction_inner"], dtype=jnp.float64)
    projected_field = _full_field_from_inner_batched(
        projected_inner,
        static,
        boundary_values=rhs[:, arrays["boundary0"]],
    )
    record = {
        "equation": str(equation),
        "step": int(step),
        "stage_index": int(stage_index),
        "stage_node": float(stage_node),
        "basis_dim": int(len(basis)),
        "initial_max_relative_residual": projected["initial_max_relative_residual"],
        "projected_max_relative_residual": projected["projected_max_relative_residual"],
        "initial_mean_relative_residual": projected["initial_mean_relative_residual"],
        "projected_mean_relative_residual": projected["projected_mean_relative_residual"],
        "max_reduction_factor": projected["max_reduction_factor"],
        "mean_reduction_factor": projected["mean_reduction_factor"],
    }
    return {
        "record": record,
        "projected_field": projected_field,
        "coeffs": coeffs,
        "rhs": rhs,
        "diag": diag,
        "level_operators": level_operators,
        "static": static,
    }


def _field_equation_requests(equation: str, field_inputs, static_model):
    static = static_model.field_static
    if equation == "ampere":
        return tuple(
            assemble_ampere_request(field_inputs.b_amps_law[phi_index], static, static_model.field_caches)
            for phi_index in range(int(field_inputs.b_amps_law.shape[0]))
        )
    if equation == "quasineutrality":
        return tuple(
            assemble_quasineutrality_request(
                field_inputs.co_qn[phi_index],
                field_inputs.b_qn[phi_index],
                static,
                static_model.field_caches,
            )
            for phi_index in range(int(field_inputs.b_qn.shape[0]))
        )
    raise ValueError(f"unsupported recycling equation: {equation!r}")


def ampere_gmg_iteration_record(projection, initial_guess, policy, *, predictor: str) -> dict[str, Any]:
    solution, info = solve_field_operator_gmg_batched(
        projection["coeffs"],
        projection["rhs"],
        projection["diag"],
        projection["static"],
        level_operators=projection["level_operators"],
        x0=jnp.asarray(initial_guess, dtype=jnp.float64),
        tol=float(policy.tol),
        atol=float(policy.atol),
        maxiter=int(policy.maxiter),
        preconditioner_precision=policy.preconditioner_precision,
        gmg_presweeps=policy.presweeps,
        gmg_postsweeps=policy.postsweeps,
        gmg_coarsest_sweeps=policy.coarsest_sweeps,
    )
    del solution
    base = projection["record"]
    return {
        "predictor": predictor,
        "step": int(base["step"]),
        "stage_index": int(base["stage_index"]),
        "stage_node": float(base["stage_node"]),
        "basis_dim": int(base["basis_dim"]),
        "iterations": int(np.asarray(info["iterations"])),
        "max_relative_residual": float(np.asarray(info["max_relative_residual"])),
        "max_residual_norm": float(np.asarray(info["max_residual_norm"])),
    }


def maxwell_gmg_iteration_record(qn_projection, ampere_projection, initial_guess, policy, *, predictor: str) -> dict[str, Any]:
    coeffs = _flatten_batch(
        _stack_system_values(qn_projection["coeffs"], ampere_projection["coeffs"]),
        batch_shape=(2, int(qn_projection["rhs"].shape[0])),
    )
    rhs = _flatten_batch(
        _stack_system_values(qn_projection["rhs"], ampere_projection["rhs"]),
        batch_shape=(2, int(qn_projection["rhs"].shape[0])),
    )
    diag = _flatten_batch(
        _stack_system_values(qn_projection["diag"], ampere_projection["diag"]),
        batch_shape=(2, int(qn_projection["rhs"].shape[0])),
    )
    level_operators = _flatten_level_operator_batch(
        _stack_level_operator_system_axis(qn_projection["level_operators"], ampere_projection["level_operators"]),
        batch_shape=(2, int(qn_projection["rhs"].shape[0])),
    )
    x0 = _flatten_batch(
        _stack_system_values(
            jnp.asarray(initial_guess.phi, dtype=jnp.float64),
            jnp.asarray(initial_guess.apar, dtype=jnp.float64),
        ),
        batch_shape=(2, int(qn_projection["rhs"].shape[0])),
    )
    solution, info = solve_field_operator_gmg_batched(
        coeffs,
        rhs,
        diag,
        qn_projection["static"],
        level_operators=level_operators,
        x0=x0,
        tol=float(policy.tol),
        atol=float(policy.atol),
        maxiter=int(policy.maxiter),
        preconditioner_precision=policy.preconditioner_precision,
        gmg_presweeps=policy.presweeps,
        gmg_postsweeps=policy.postsweeps,
        gmg_coarsest_sweeps=policy.coarsest_sweeps,
    )
    del solution
    base = qn_projection["record"]
    return {
        "predictor": predictor,
        "step": int(base["step"]),
        "stage_index": int(base["stage_index"]),
        "stage_node": float(base["stage_node"]),
        "basis_dim_quasineutrality": int(qn_projection["record"]["basis_dim"]),
        "basis_dim_ampere": int(ampere_projection["record"]["basis_dim"]),
        "iterations": int(np.asarray(info["iterations"])),
        "max_relative_residual": float(np.asarray(info["max_relative_residual"])),
        "max_residual_norm": float(np.asarray(info["max_residual_norm"])),
    }


def _field_rhs_inner(coeffs, rhs, static):
    arrays = static.field_solver_arrays
    zero_inner = jnp.zeros((rhs.shape[0], arrays["inner0"].shape[0]), dtype=rhs.dtype)
    boundary_field = _full_field_from_inner_batched(
        zero_inner,
        static,
        boundary_values=rhs[:, arrays["boundary0"]],
    )
    boundary_contribution = field_matvec_batched(coeffs, boundary_field, static)[:, arrays["inner0"]]
    return rhs[:, arrays["inner0"]] - boundary_contribution


def _field_inner_matvec(coeffs, inner_values, static):
    return field_matvec_batched(
        coeffs,
        _full_field_from_inner_batched(inner_values, static, boundary_values=None),
        static,
    )[:, static.field_solver_arrays["inner0"]]


def _full_field_from_inner_batched(inner_values, static, *, boundary_values):
    arrays = static.field_solver_arrays
    out = jnp.zeros((inner_values.shape[0], arrays["n_points"]), dtype=inner_values.dtype)
    out = out.at[:, arrays["inner0"]].set(inner_values, unique_indices=True)
    if boundary_values is not None:
        out = out.at[:, arrays["boundary0"]].set(boundary_values.astype(inner_values.dtype), unique_indices=True)
    if "ghost0" in arrays:
        ghost_targets = arrays["indices"][arrays["ghost_positions"]]
        out = out.at[:, arrays["ghost0"]].set(out[:, ghost_targets], unique_indices=True)
    return out


def _project_residual_onto_recycled_space(initial_residual, rhs_inner, _basis_arrays, basis_matvecs):
    residual = np.asarray(initial_residual, dtype=np.float64)
    rhs = np.asarray(rhs_inner, dtype=np.float64)
    basis = np.stack([np.asarray(item, dtype=np.float64) for item in _basis_arrays], axis=2)
    basis_action = np.stack([np.asarray(item, dtype=np.float64) for item in basis_matvecs], axis=2)

    initial_relative = []
    projected_relative = []
    correction_inner = np.zeros_like(residual)
    for plane_index in range(residual.shape[0]):
        rhs_norm = max(float(np.linalg.norm(rhs[plane_index])), 1.0e-300)
        action = basis_action[plane_index]
        active = np.linalg.norm(action, axis=0) > 1.0e-300
        if not np.any(active):
            projected = residual[plane_index]
        else:
            coefficients, *_ = np.linalg.lstsq(action[:, active], residual[plane_index], rcond=None)
            correction_inner[plane_index] = basis[plane_index][:, active] @ coefficients
            projected = residual[plane_index] - action[:, active] @ coefficients
        initial_relative.append(float(np.linalg.norm(residual[plane_index]) / rhs_norm))
        projected_relative.append(float(np.linalg.norm(projected) / rhs_norm))

    initial_values = np.asarray(initial_relative, dtype=np.float64)
    projected_values = np.asarray(projected_relative, dtype=np.float64)
    return {
        "initial_max_relative_residual": float(np.max(initial_values)) if initial_values.size else 0.0,
        "projected_max_relative_residual": float(np.max(projected_values)) if projected_values.size else 0.0,
        "initial_mean_relative_residual": float(np.mean(initial_values)) if initial_values.size else 0.0,
        "projected_mean_relative_residual": float(np.mean(projected_values)) if projected_values.size else 0.0,
        "max_reduction_factor": float(np.max(initial_values / np.maximum(projected_values, 1.0e-300)))
        if initial_values.size
        else 0.0,
        "mean_reduction_factor": float(np.mean(initial_values / np.maximum(projected_values, 1.0e-300)))
        if initial_values.size
        else 0.0,
        "correction_inner": correction_inner,
    }


def _stack_request_values(values: tuple[object, ...]):
    first = values[0]
    if isinstance(first, dict):
        return {key: _stack_request_values(tuple(value[key] for value in values)) for key in first}
    return jnp.stack(values, axis=0)


def _stack_system_values(first, second):
    if isinstance(first, dict):
        return {key: _stack_system_values(first[key], second[key]) for key in first}
    return jnp.stack([first, second], axis=0)


def _stack_level_operator_system_axis(first_levels, second_levels):
    return tuple(
        {
            key: _stack_system_values(first[key], second[key])
            for key in first
        }
        for first, second in zip(first_levels, second_levels, strict=True)
    )


def _flatten_batch(value, *, batch_shape: tuple[int, ...]):
    if isinstance(value, dict):
        return {key: _flatten_batch(item, batch_shape=batch_shape) for key, item in value.items()}
    return value.reshape((int(np.prod(batch_shape)),) + value.shape[len(batch_shape) :])


def _flatten_level_operator_batch(level_operators, *, batch_shape: tuple[int, ...]):
    return tuple(
        {key: _flatten_batch(value, batch_shape=batch_shape) for key, value in level.items()}
        for level in level_operators
    )


def _stack_request_levels(requests):
    return tuple(
        {
            key: _stack_request_values(tuple(request.level_operators[level_index][key] for request in requests))
            for key in requests[0].level_operators[level_index]
        }
        for level_index in range(len(requests[0].level_operators))
    )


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


def summarize_recycling_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {}
    initial_max = np.asarray([record["initial_max_relative_residual"] for record in records], dtype=np.float64)
    projected_max = np.asarray([record["projected_max_relative_residual"] for record in records], dtype=np.float64)
    initial_mean = np.asarray([record["initial_mean_relative_residual"] for record in records], dtype=np.float64)
    projected_mean = np.asarray([record["projected_mean_relative_residual"] for record in records], dtype=np.float64)
    mean_reduction = np.asarray([record["mean_reduction_factor"] for record in records], dtype=np.float64)
    basis_dim = np.asarray([record["basis_dim"] for record in records], dtype=np.float64)
    return {
        "count": int(len(records)),
        "basis_dim_min": int(np.min(basis_dim)),
        "basis_dim_max": int(np.max(basis_dim)),
        "basis_dim_mean": float(np.mean(basis_dim)),
        "initial_max_relative_residual_max": float(np.max(initial_max)),
        "projected_max_relative_residual_max": float(np.max(projected_max)),
        "initial_max_relative_residual_mean": float(np.mean(initial_max)),
        "projected_max_relative_residual_mean": float(np.mean(projected_max)),
        "initial_mean_relative_residual_mean": float(np.mean(initial_mean)),
        "projected_mean_relative_residual_mean": float(np.mean(projected_mean)),
        "mean_reduction_factor_mean": float(np.mean(mean_reduction)),
        "mean_reduction_factor_min": float(np.min(mean_reduction)),
        "mean_reduction_factor_max": float(np.max(mean_reduction)),
    }


def summarize_recycling_records_by_equation(records: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for equation in sorted({record.get("equation", "ampere") for record in records}):
        summary[equation] = summarize_recycling_records(
            [record for record in records if record.get("equation", "ampere") == equation]
        )
    return summary


def summarize_ampere_iteration_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for record in records:
        predictor_summary = summary.setdefault(
            record["predictor"],
            {
                "count": 0,
                "min_iterations": None,
                "max_iterations": 0,
                "sum_iterations": 0,
                "iterations": [],
                "max_relative_residuals": [],
            },
        )
        iterations = int(record["iterations"])
        predictor_summary["count"] += 1
        predictor_summary["sum_iterations"] += iterations
        predictor_summary["max_iterations"] = max(int(predictor_summary["max_iterations"]), iterations)
        predictor_summary["min_iterations"] = (
            iterations
            if predictor_summary["min_iterations"] is None
            else min(int(predictor_summary["min_iterations"]), iterations)
        )
        predictor_summary["iterations"].append(iterations)
        predictor_summary["max_relative_residuals"].append(float(record["max_relative_residual"]))
    finalized = {}
    for predictor, predictor_summary in summary.items():
        iterations = np.asarray(predictor_summary.pop("iterations"), dtype=np.float64)
        residuals = np.asarray(predictor_summary.pop("max_relative_residuals"), dtype=np.float64)
        count = int(predictor_summary["count"])
        finalized[predictor] = {
            **predictor_summary,
            "mean_iterations": float(predictor_summary["sum_iterations"] / count) if count else 0.0,
            "median_iterations": float(np.median(iterations)) if iterations.size else 0.0,
            "max_relative_residual_max": float(np.max(residuals)) if residuals.size else 0.0,
            "max_relative_residual_mean": float(np.mean(residuals)) if residuals.size else 0.0,
        }
    return finalized


def summarize_polynomial_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for record in records:
        key = (
            f"{record['method']}_{record.get('spectrum', 'unknown')}_"
            f"{record.get('coarse', 'none')}_steps_{record['polynomial_steps']}"
        )
        item = summary.setdefault(
            key,
            {
                "count": 0,
                "actual_deflate_rank_max": 0,
                "max_relative_residual_values": [],
                "mean_relative_residual_values": [],
                "max_reduction_values": [],
                "mean_reduction_values": [],
                "coarse_relative_residual_values": [],
                "coarse_reduction_values": [],
                "coarse_field_rel_l2_values": [],
                "field_rel_l2_values": [],
                "field_rel_max_values": [],
                "lambda_upper_values": [],
                "lambda_lower_values": [],
                "ritz_lambda_upper_values": [],
                "ritz_lambda_lower_values": [],
            },
        )
        item["count"] += 1
        item["actual_deflate_rank_max"] = max(
            int(item["actual_deflate_rank_max"]),
            int(record.get("actual_deflate_rank", 0)),
        )
        item["max_relative_residual_values"].append(float(record["max_relative_residual"]))
        item["mean_relative_residual_values"].append(float(record["mean_relative_residual"]))
        item["max_reduction_values"].append(float(record["max_reduction_factor"]))
        item["mean_reduction_values"].append(float(record["mean_reduction_factor"]))
        item["coarse_relative_residual_values"].append(float(record["coarse_max_relative_residual"]))
        item["coarse_reduction_values"].append(float(record["coarse_reduction_factor"]))
        item["coarse_field_rel_l2_values"].append(float(record["coarse_field_error"]["rel_l2"]))
        item["field_rel_l2_values"].append(float(record["field_error"]["rel_l2"]))
        item["field_rel_max_values"].append(float(record["field_error"]["rel_max"]))
        item["lambda_upper_values"].append(float(record["lambda_upper_max"]))
        item["lambda_lower_values"].append(float(record["lambda_lower_min"]))
        if record.get("ritz_lambda_upper_max") is not None:
            item["ritz_lambda_upper_values"].append(float(record["ritz_lambda_upper_max"]))
        if record.get("ritz_lambda_lower_min") is not None:
            item["ritz_lambda_lower_values"].append(float(record["ritz_lambda_lower_min"]))
    finalized = {}
    for key, item in summary.items():
        max_residual = np.asarray(item.pop("max_relative_residual_values"), dtype=np.float64)
        mean_residual = np.asarray(item.pop("mean_relative_residual_values"), dtype=np.float64)
        max_reduction = np.asarray(item.pop("max_reduction_values"), dtype=np.float64)
        mean_reduction = np.asarray(item.pop("mean_reduction_values"), dtype=np.float64)
        coarse_residual = np.asarray(item.pop("coarse_relative_residual_values"), dtype=np.float64)
        coarse_reduction = np.asarray(item.pop("coarse_reduction_values"), dtype=np.float64)
        coarse_rel_l2 = np.asarray(item.pop("coarse_field_rel_l2_values"), dtype=np.float64)
        rel_l2 = np.asarray(item.pop("field_rel_l2_values"), dtype=np.float64)
        rel_max = np.asarray(item.pop("field_rel_max_values"), dtype=np.float64)
        lambda_upper = np.asarray(item.pop("lambda_upper_values"), dtype=np.float64)
        lambda_lower = np.asarray(item.pop("lambda_lower_values"), dtype=np.float64)
        ritz_lambda_upper = np.asarray(item.pop("ritz_lambda_upper_values"), dtype=np.float64)
        ritz_lambda_lower = np.asarray(item.pop("ritz_lambda_lower_values"), dtype=np.float64)
        finalized[key] = {
            **item,
            "max_relative_residual_max": float(np.max(max_residual)) if max_residual.size else 0.0,
            "max_relative_residual_mean": float(np.mean(max_residual)) if max_residual.size else 0.0,
            "mean_relative_residual_mean": float(np.mean(mean_residual)) if mean_residual.size else 0.0,
            "max_reduction_factor_mean": float(np.mean(max_reduction)) if max_reduction.size else 0.0,
            "mean_reduction_factor_mean": float(np.mean(mean_reduction)) if mean_reduction.size else 0.0,
            "coarse_max_relative_residual_mean": float(np.mean(coarse_residual)) if coarse_residual.size else 0.0,
            "coarse_reduction_factor_mean": float(np.mean(coarse_reduction)) if coarse_reduction.size else 0.0,
            "coarse_field_rel_l2_mean": float(np.mean(coarse_rel_l2)) if coarse_rel_l2.size else 0.0,
            "field_rel_l2_max": float(np.max(rel_l2)) if rel_l2.size else 0.0,
            "field_rel_l2_mean": float(np.mean(rel_l2)) if rel_l2.size else 0.0,
            "field_rel_max_max": float(np.max(rel_max)) if rel_max.size else 0.0,
            "lambda_upper_max": float(np.max(lambda_upper)) if lambda_upper.size else 0.0,
            "lambda_lower_min": float(np.min(lambda_lower)) if lambda_lower.size else 0.0,
            "ritz_lambda_upper_max": float(np.max(ritz_lambda_upper)) if ritz_lambda_upper.size else None,
            "ritz_lambda_lower_min": float(np.min(ritz_lambda_lower)) if ritz_lambda_lower.size else None,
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
