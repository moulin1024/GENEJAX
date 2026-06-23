"""Runtime-sharded implementation of ``genejax.run``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from genejax.io.params import read_run_config
from genejax.workflows.context import build_static_context_from_ref

from .materialize import materialize_runtime_state_for_output
from .options import (
    configure_jax_platform_env_from_gpu_offload,
    field_solve_distribution,
    gmg_preconditioner_precision,
    iterative_atol,
    resolve_runtime_sharding_from_params,
    rk4_substeps,
    spline_backend,
)
from .paths import RunPaths, resolve_run_paths
from .output import (
    append_diagnostics,
    checkpoint_path_for_step,
    part_dir_for_step,
    preflight_output_dir,
    prepare_output_dir,
    write_checkpoint,
)
from .reporting import (
    aggregate_run_all_finite,
    block_jax,
    jax_state_finite,
    run_primary_print,
    sync_global_run,
)


@dataclass(frozen=True)
class RunRequest:
    args: object
    paths: RunPaths
    run: object
    n_timesteps: int
    dt: float
    device_backend: str
    ohms_law_backend: str

    @classmethod
    def from_args(cls, args) -> "RunRequest":
        paths = resolve_run_paths(args)
        run = read_run_config(paths.params)
        n_timesteps = int(run.time_loop.n_timesteps)
        dt = float(run.time_loop.dt)
        scheme = str(run.time_loop.time_stepping_scheme).lower()
        if scheme != "rk4":
            raise SystemExit(f"unsupported time_stepping_scheme={scheme!r}; only rk4 is implemented")
        if n_timesteps < 0:
            raise SystemExit("params_time_loop.n_timesteps must be non-negative")
        return cls(
            args=args,
            paths=paths,
            run=run,
            n_timesteps=n_timesteps,
            dt=dt,
            device_backend=configure_jax_platform_env_from_gpu_offload(run),
            ohms_law_backend=str(args.field_solver),
        )


def run_runtime_sharded(request: RunRequest) -> int:
    return _run_runtime_sharded(
        request.args,
        params_path=request.paths.params,
        mesh_path=request.paths.mesh,
        equilibrium_path=request.paths.equilibrium,
        output_dir=request.paths.output_dir,
        run=request.run,
        n_timesteps=request.n_timesteps,
        dt=request.dt,
        device_backend=request.device_backend,
        ohms_law_backend=request.ohms_law_backend,
    )


def _run_runtime_sharded(
    args: object,
    *,
    params_path: Path,
    mesh_path: Path,
    equilibrium_path: Path,
    output_dir: Path,
    run,
    n_timesteps: int,
    dt: float,
    device_backend: str,
    ohms_law_backend: str,
) -> int:
    sharding_config = resolve_runtime_sharding_from_params(params_path)
    steps_diagnostics = int(run.time_loop.steps_diagnostics)
    steps_checkpoint = int(run.time_loop.steps_checkpoint)
    distributed_initialized = False
    distributed_config = None
    shutdown_jax_distributed = None
    if int(sharding_config.size) > 1 and bool(args.jax_distributed):
        from genejax.jax.distributed import (
            initialize_jax_distributed_from_environment,
            shutdown_jax_distributed,
        )

        distributed_config = initialize_jax_distributed_from_environment(coordinator_port=args.coordinator_port)
        distributed_initialized = True

    try:
        import jax

        from genejax.jax.distributed import (
            make_runtime_mesh,
            process_summary,
            validate_runtime_sharding_ready,
        )
        from genejax.jax.integrator import (
            make_sectioned_sharded_runner,
            make_solver_state,
            prepare_cached_coulomb_logarithm,
            solve_fields_for_state_sharded_spmd,
        )
        from genejax.jax.sharding import make_runtime_layout
        from genejax.workflows.jax_runtime import (
            build_jax_static_context,
            from_jax_state,
            make_runtime_sharded_initial_jax_state,
            make_sharded_initial_jax_state_from_context,
        )

        process_index = int(jax.process_index())
        is_primary = process_index == 0

        run_primary_print(
            is_primary,
            "[run] start "
            f"params={params_path} output={output_dir} steps={n_timesteps} dt={dt} "
            f"diagnostics_every={steps_diagnostics} checkpoint_every={steps_checkpoint}",
        )
        run_primary_print(
            is_primary,
            "[run] backend "
            f"device={device_backend} jax={jax.default_backend()} solver={args.field_solver}",
        )
        if distributed_config is not None:
            run_primary_print(is_primary, f"[run] distributed process={process_summary()}")

        preflight_output_dir(output_dir, params_path=params_path)
        if is_primary:
            prepare_output_dir(output_dir, params_path=params_path)
        sync_global_run("genejax_run_runtime_sharded_output_ready")
        context = build_static_context_from_ref(
            params_path=params_path,
            mesh_path=mesh_path,
            equilibrium_path=equilibrium_path,
            spline_backend=spline_backend(args),
            rk4_substeps=rk4_substeps(args),
        )
        static = build_jax_static_context(context, n_phi=int(context.run.mesh.n_points_phi))
        runtime_mesh = make_runtime_mesh(sharding_config)
        runtime_layout = make_runtime_layout(sharding_config, runtime_mesh)
        start_from_checkpoint = bool(context.run.time_loop.start_from_checkpoint)
        if start_from_checkpoint:
            if args.sharded_restart_dir is None:
                raise SystemExit(
                    "params_time_loop.start_from_checkpoint=.true. requires --sharded-restart-dir for sharded runs"
                )
            initial_state_source = "sharded_restart"
            state = make_runtime_sharded_initial_jax_state(args.sharded_restart_dir, context, runtime_mesh)
        else:
            initial_state_source = "in_memory_initial_condition"
            state = make_sharded_initial_jax_state_from_context(context, runtime_mesh, sharding_config)
        validate_runtime_sharding_ready(state, sharding_config)
        cached_collog = prepare_cached_coulomb_logarithm(state, static, layout=runtime_layout)
        if cached_collog is not None:
            block_jax(cached_collog)
        solver_state = make_solver_state(
            field_solver=str(args.field_solver),
            ohms_law_backend=ohms_law_backend,
            iterative_tol=float(args.iterative_tol),
            iterative_atol=iterative_atol(context.run, float(args.iterative_tol)),
            iterative_maxiter=int(context.run.field_solve.maxiter),
            gmg_preconditioner_precision=gmg_preconditioner_precision(args),
            field_solve_distribution=field_solve_distribution(args),
            cached_collog=cached_collog,
        )
        runner = make_sectioned_sharded_runner(
            static,
            runtime_layout,
            solver_state=solver_state,
            block_between_sections=False,
        )
        run_primary_print(
            is_primary,
            "[run] runtime "
            f"sharding={sharding_config.to_parallelization_dict()} "
            f"state={initial_state_source} "
            f"f={tuple(int(x) for x in state.f.shape)} "
            f"local_f={tuple(int(x) for x in state.f.addressable_shards[0].data.shape)} "
        )

        sync_global_run("genejax_run_runtime_initial_field_solve_compile_start")
        run_primary_print(is_primary, "[run] initial field solve")
        initial_field_solve = jax.jit(
            lambda state_arg: solve_fields_for_state_sharded_spmd(
                state_arg,
                static,
                solver_state,
                runtime_layout,
            )
        ).lower(state).compile()
        sync_global_run("genejax_run_runtime_initial_field_solve_compile_done")

        sync_global_run("genejax_run_runtime_initial_field_solve_execute_start")
        state, _initial_solve_diag = initial_field_solve(state)
        block_jax(state)
        initial_output_state = materialize_runtime_state_for_output(state, context, from_jax_state=from_jax_state)
        if is_primary:
            write_checkpoint(output_dir / "part_1" / "checkpoint_1.nc", initial_output_state, context)
            if steps_diagnostics > 0:
                append_diagnostics(output_dir / "part_1", initial_output_state, context)
        run_primary_print(is_primary, "[run] wrote initial output part_1")
        sync_global_run("genejax_run_runtime_initial_output_done")

        sync_global_run("genejax_run_runtime_precompile_start")
        run_primary_print(is_primary, "[run] precompile runtime kernels")
        runner.precompile(state)
        sync_global_run("genejax_run_runtime_precompile_done")

        while int(np.asarray(state.step_index)) < int(n_timesteps):
            step = int(np.asarray(state.step_index)) + 1
            sync_global_run(f"genejax_run_runtime_step_{step}_start")
            state, _diagnostics = runner(state, n_steps=1)
            block_jax(state)
            current_step = int(np.asarray(state.step_index))
            wrote_diagnostics = bool(steps_diagnostics > 0 and current_step % steps_diagnostics == 0)
            wrote_checkpoint = bool(steps_checkpoint > 0 and current_step % steps_checkpoint == 0)
            if wrote_diagnostics or wrote_checkpoint:
                output_state = materialize_runtime_state_for_output(state, context, from_jax_state=from_jax_state)
                if is_primary:
                    if wrote_diagnostics:
                        append_diagnostics(part_dir_for_step(output_dir, current_step, steps_checkpoint), output_state, context)
                    if wrote_checkpoint:
                        write_checkpoint(checkpoint_path_for_step(output_dir, current_step, steps_checkpoint), output_state, context)
                sync_global_run(f"genejax_run_runtime_step_{current_step}_output_done")
                if is_primary:
                    outputs = ",".join(
                        item
                        for item, written in (
                            ("diagnostics", wrote_diagnostics),
                            ("checkpoint", wrote_checkpoint),
                        )
                        if written
                    )
                    print(
                        f"[run] step {current_step}/{n_timesteps} t={float(np.asarray(state.time)):.12g} wrote={outputs}",
                        flush=True,
                    )

        all_finite = jax_state_finite(state)
        all_finite = aggregate_run_all_finite(all_finite)
        if is_primary:
            print(
                f"[run] runtime-sharded done final_step={int(np.asarray(state.step_index))} "
                f"final_time={float(np.asarray(state.time)):.12g}",
                flush=True,
            )
        return 0 if all_finite else 1
    finally:
        if distributed_initialized and shutdown_jax_distributed is not None:
            shutdown_jax_distributed(barrier_name="genejax_run_runtime_sharded_done")
