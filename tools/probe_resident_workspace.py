"""Compile target-sized resident FFI kinetic kernels without allocating distribution f."""

import argparse
import json
import time

import jax
import jax.numpy as jnp

from genejax.backend.jax.owned_tiles import OwnedTileKernels
from genejax.timestep.lsrk54_runner import A, B
from genejax.workflows import RunRequest, build_static_model_from_request
from genejax.workflows.execution import runtime_context_for_request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("params")
    parser.add_argument("--kernels", choices=("all", "rhs", "ohm"), default="all")
    args = parser.parse_args()
    if jax.device_count() != 4 or jax.process_count() != 1:
        parser.error("requires one four-GPU process")
    request = RunRequest.from_paths(
        args.params,
        field_solver="hypre",
        sharding="phi_species",
        distributed_backend="jax",
        jax_mode="single_host",
        phi_partitions=2,
        species_partitions=2,
        time_stepping_scheme="fe-lsrk54",
        memory_mode="minimum",
        cache_endpoint_rhs=False,
    )
    model = build_static_model_from_request(request)
    layout = runtime_context_for_request(request, model).device_sharding
    shape = (
        int(model.mesh["n_phi"]),
        len(request.run.species),
        int(model.mesh["n_mesh"]),
        int(model.velocity_grid.vp.size),
        int(model.velocity_grid.mu.size),
    )
    f = jax.ShapeDtypeStruct(shape, jnp.float64, sharding=layout.distribution)
    field = jax.ShapeDtypeStruct((shape[0], shape[2]), jnp.float64, sharding=layout.fields)
    print(json.dumps({"phase": "abstract_shape", "shape": shape, "distribution_allocated": False}), flush=True)

    tiles = OwnedTileKernels(model, layout=layout, cached_collog=field, minimum_memory=True)
    tiles.enable_lsrk_host_residual()
    host = tiles.host_residual
    kernels = (
        ("host_first", host._stage_first, (f, field, field, field, field, field, A[0], B[0], 0.0004)),
        ("host_mid", host._stage_mid, (f, field, field, field, field, field, A[1], B[1], 0.0004)),
        ("ohm", tiles.ohm, (f, field, field, field, field)),
    )
    for name, kernel, values in kernels:
        if (args.kernels == "rhs" and name == "ohm") or (args.kernels == "ohm" and name != "ohm"):
            continue
        begin = time.perf_counter()
        compiled = kernel.lower(*values).compile()
        stats = compiled.memory_analysis()
        print(
            json.dumps(
                {
                    "phase": "workspace",
                    "kernel": name,
                    "compile_seconds": time.perf_counter() - begin,
                    **{
                        key: getattr(stats, key)
                        for key in (
                            "argument_size_in_bytes",
                            "output_size_in_bytes",
                            "alias_size_in_bytes",
                            "temp_size_in_bytes",
                        )
                    },
                }
            ),
            flush=True,
        )
        del compiled
    host.close()


if __name__ == "__main__":
    main()
