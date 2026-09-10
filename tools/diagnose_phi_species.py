"""Controlled component profiling of the phi/species slowdown."""
import argparse
import json
import inspect
from dataclasses import replace
from pathlib import Path

import numpy as np
import jax.numpy as jnp

from genejax.workflows import RunRequest, build_static_model_from_request, build_step_context
from genejax.workflows.execution import runtime_context_for_request, runtime_layout_for_request, solve_initial_fields_for_runtime_state
from genejax.workflows.initial_state import allocate_initial_state_from_request
from genejax.timestep.profiled_runner import ProfiledFerk4Runner, ProfiledSectionedRk4Runner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("params", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--single", action="store_true")
    parser.add_argument("--phi", type=int, default=1)
    parser.add_argument("--sp", type=int, default=1)
    parser.add_argument("--scheme", choices=("rk4", "ferk4"), default=None)
    args = parser.parse_args()
    request = RunRequest.from_paths(
        args.params, sharding="single" if args.single else "phi_species",
        distributed_backend="local" if args.single else "jax",
        phi_partitions=args.phi, species_partitions=args.sp,
        time_stepping_scheme=args.scheme,
        iterative_tol=1.e-10, iterative_atol=1.e-12, iterative_maxiter=50,
    )
    model = build_static_model_from_request(request)
    context = runtime_context_for_request(request, model)
    state = allocate_initial_state_from_request(request, model, layout_builder=runtime_layout_for_request)
    state = solve_initial_fields_for_runtime_state(request, model, state, runtime_context=context)
    prepared = build_step_context(request, static_model=model, initial_state=state, runtime_context=context)
    runner_type = ProfiledFerk4Runner if args.scheme == "ferk4" else ProfiledSectionedRk4Runner
    runner = runner_type(prepared.plan.static_model, cached_collog=prepared.plan.cached_collision_logarithm, resources=prepared.plan.resources)
    plan = replace(prepared.plan, stepper=runner)
    solver_diagnostics = []
    for i in range(4):
        result = prepared.step_function(plan, state)
        state = result.state
        stages = []
        for stage in result.stage_diagnostics:
            stages.append({name: {
                key: np.asarray(getattr(getattr(stage.field_solve, name), key)).tolist()
                for key in ("iterations", "max_relative_residual")
            } for name in ("quasineutrality", "ampere", "ohm")})
        solver_diagnostics.append(stages)
        print(json.dumps(runner.profiler.records[-1]), flush=True)
    report = dict(
        params=str(args.params), mode=request.sharding, phi=args.phi, sp=args.sp,
        shape=list(state.distribution.shape), levels=request.run.mesh.n_levels,
        maxiter=request.iterative_maxiter, records=runner.profiler.records,
        solver_diagnostics=solver_diagnostics,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    # Capture the exact production executable after timing, for SPMD inspection.
    dump = args.output.with_suffix("")
    dump.mkdir(parents=True, exist_ok=True)
    pre = runner.pre_dynamic_kernel.__wrapped__
    inputs = (state.distribution, state.fields.phi, state.fields.apar,
              state.fields.bpar, jnp.asarray(state.time, dtype=jnp.float64))
    compiled = pre.lower(*inputs).compile()
    (dump / "pre_dynamic.hlo.txt").write_text(compiled.as_text())
    (dump / "maxwell_inputs.hlo.txt").write_text(
        runner.field_inputs_kernel.lower(state.distribution).compile().as_text()
    )
    maxwell = inspect.getclosurevars(runner.field_solver.__wrapped__).nonlocals["solve_maxwell"]
    sources = runner.field_inputs_kernel(state.distribution)
    (dump / "maxwell_solve.hlo.txt").write_text(
        maxwell.lower(*sources, state.fields.phi, state.fields.apar).compile().as_text()
    )


if __name__ == "__main__":
    main()
