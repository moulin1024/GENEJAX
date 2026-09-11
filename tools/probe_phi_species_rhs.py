"""Separate static and collision kernel timings at a frozen physical state."""
import argparse
import json
import os
import time
import ctypes
from pathlib import Path

import jax
import jax.numpy as jnp

from genejax.kinetic.terms.static_vlasov import build_static_vlasov_rhs
from genejax.kinetic.terms.collision import build_collision_rhs
from genejax.kinetic.types import KineticTermInputs
from genejax.workflows import RunRequest, build_static_model_from_request, build_step_context
from genejax.workflows.execution import runtime_context_for_request, runtime_layout_for_request, solve_initial_fields_for_runtime_state
from genejax.workflows.initial_state import allocate_initial_state_from_request


def main():
    p = argparse.ArgumentParser()
    p.add_argument("params", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--kernel", choices=("all", "static"), default="all")
    p.add_argument("--capture", action="store_true", help="Capture one warmed-up call with CUDA profiler start/stop")
    p.add_argument("--phi", type=int, default=1)
    p.add_argument("--sp", type=int, default=1)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    request = RunRequest.from_paths(args.params, sharding="phi_species", distributed_backend="jax", phi_partitions=args.phi, species_partitions=args.sp, iterative_tol=1.e-10, iterative_atol=1.e-12, iterative_maxiter=50)
    model = build_static_model_from_request(request)
    context = runtime_context_for_request(request, model)
    state = allocate_initial_state_from_request(request, model, layout_builder=runtime_layout_for_request)
    state = solve_initial_fields_for_runtime_state(request, model, state, runtime_context=context)
    prepared = build_step_context(request, static_model=model, initial_state=state, runtime_context=context)
    collision = {**model.kinetic_static_arrays["collision"], "collision_collog": prepared.plan.cached_collision_logarithm}

    @jax.jit
    def static(f, phi, apar, bpar, t):
        return build_static_vlasov_rhs(KineticTermInputs(f, {"phi": phi, "apar": apar, "bpar": bpar}, model.kinetic_static_arrays["static"]), plan=model.plans["static_vlasov"]).rhs

    @jax.jit
    def collide(f, phi, apar, bpar, t):
        return build_collision_rhs(KineticTermInputs(f, {}, {**collision, "collision_target": f}), plan=model.plans["collision"]).rhs

    inputs = (state.distribution, state.fields.phi, state.fields.apar, state.fields.bpar, jnp.asarray(0., dtype=jnp.float64))
    report = {"shape": list(state.distribution.shape), "map_axes": os.environ.get("GENEJAX_STATIC_LAX_MAP_AXES", "default"), "kernels": {}}
    for name, kernel in (("fused", prepared.plan.stepper.pre_dynamic_kernel), ("static", static), ("collision", collide)):
        if args.kernel != "all" and name != args.kernel:
            continue
        executable = kernel.lower(*inputs).compile()
        (args.output / f"{name}.hlo.txt").write_text(executable.as_text())
        samples = []
        for i in range(5):
            start = time.perf_counter()
            result = executable(*inputs)
            result.block_until_ready()
            samples.append(time.perf_counter() - start)
            del result
        report["kernels"][name] = {"seconds": samples, "memory": str(executable.memory_analysis())}
        print(name, samples, flush=True)
        if args.capture:
            cuda = ctypes.CDLL("libcudart.so")
            if cuda.cudaProfilerStart() != 0:
                raise RuntimeError("cudaProfilerStart failed")
            try:
                result = executable(*inputs)
                result.block_until_ready()
                del result
            finally:
                if cuda.cudaProfilerStop() != 0:
                    raise RuntimeError("cudaProfilerStop failed")
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
