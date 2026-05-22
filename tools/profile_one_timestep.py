"""Profile one complete Vlasov RK4 timestep by substep."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vlasov.initialization import load_config, load_device_restart_h5
from vlasov.timestep.boundary import apply_boundary_conditions
from vlasov.timestep.dynamic import compute_dynamic_rhs, compute_ohms_law_moments
from vlasov.timestep.field_eq import (
    CpuFieldEquationSolver,
    GpuFieldEquationSolver,
    build_quasineutrality_system,
    solve_b_parallel,
)
from paccx_py.amgx_backend import shutdown_amgx
from vlasov.timestep.moments import compute_ampere_rhs, compute_b_parallel_rhs, compute_density_and_charge
from vlasov.timestep.static_rhs import compute_full_genex_static_rhs, recompute_moments
from vlasov.timestep.timestep import (
    JaxState,
    _load_timestep_config,
    _state_add,
    _state_lin_comb,
    _timestep_dt,
    _to_jax_state,
    _velocity_weights,
    build_runtime_context,
    rk4_step,
)


def _block(value: Any) -> None:
    if hasattr(value, "block_until_ready"):
        value.block_until_ready()
        return
    if is_dataclass(value):
        for item in fields(value):
            _block(getattr(value, item.name))
        return
    if isinstance(value, dict):
        for item in value.values():
            _block(item)
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            _block(item)


def _time_block(label: str, timings: list[tuple[str, float]], fn):
    t0 = time.perf_counter()
    value = fn()
    _block(value)
    elapsed = time.perf_counter() - t0
    timings.append((label, elapsed))
    return value


def _record_iterations(label: str, values: tuple[int, ...], iteration_rows: list[tuple[str, int, float, int]]) -> None:
    if not values:
        return
    arr = np.asarray(values, dtype=np.int64)
    iteration_rows.append((label, int(np.min(arr)), float(np.mean(arr)), int(np.max(arr))))


def _profile_step_finish(
    label: str,
    state: JaxState,
    initial: JaxState,
    context: Any,
    solver: Any,
    init: Any,
    timings: list[tuple[str, float]],
    iteration_rows: list[tuple[str, int, float, int]],
) -> JaxState:
    state = _time_block(f"{label}.boundary_pre", timings, lambda: apply_boundary_conditions(state, initial, context))
    t0 = time.perf_counter()
    state, solver_elapsed = _profile_solve_fields(label, init, state, context, solver, timings, iteration_rows)
    _block(state)
    elapsed = time.perf_counter() - t0
    timings.append((f"{label}.field_solve_wall", elapsed))
    timings.append((f"{label}.field_solve_solver", float(solver_elapsed)))
    state = _time_block(f"{label}.boundary_post", timings, lambda: apply_boundary_conditions(state, initial, context))
    return state


def _profile_solve_fields(
    label: str,
    init: Any,
    state: JaxState,
    context: Any,
    solver: Any,
    timings: list[tuple[str, float]],
    iteration_rows: list[tuple[str, int, float, int]],
) -> tuple[JaxState, float]:
    vp_weights, mu_weights = _velocity_weights(init)
    density, charge_density = _time_block(
        f"{label}.field.density_charge_moments",
        timings,
        lambda: compute_density_and_charge(
            distribution=state.distribution,
            mesh=init.mesh,
            config=init.config,
            context=context,
            vp_weights=vp_weights,
            mu_weights=mu_weights,
        ),
    )
    qn = _time_block(
        f"{label}.field.qn_system",
        timings,
        lambda: build_quasineutrality_system(
            distribution=state.distribution,
            charge_density=charge_density,
            mesh=init.mesh,
            config=init.config,
            paccx_mesh=solver.mesh,
            context=context,
            vp_weights=vp_weights,
            mu_weights=mu_weights,
        ),
    )
    t0 = time.perf_counter()
    result = solver.solve(
        np.asarray(qn.rhs),
        co_by_phi=np.asarray(qn.co),
        xi=qn.xi,
        lambda_=qn.lambda_,
    )
    qn_solve_elapsed = time.perf_counter() - t0
    timings.append((f"{label}.field.qn_solve", qn_solve_elapsed))
    _record_iterations(f"{label}.quasineutrality", solver.last_quasineutrality_iterations, iteration_rows)
    solver_elapsed = result.elapsed_s

    if init.config.static_rhs.with_em_flutter:
        ampere_rhs = _time_block(
            f"{label}.field.ampere_rhs_moment",
            timings,
            lambda: compute_ampere_rhs(
                distribution=state.distribution,
                mesh=init.mesh,
                config=init.config,
                context=context,
                vp_weights=vp_weights,
                mu_weights=mu_weights,
            ),
        )
        t0 = time.perf_counter()
        ampere = solver.solve_ampere(np.asarray(ampere_rhs))
        ampere_solve_elapsed = time.perf_counter() - t0
        timings.append((f"{label}.field.ampere_solve", ampere_solve_elapsed))
        _record_iterations(f"{label}.ampere", solver.last_ampere_iterations, iteration_rows)
        apar = jnp.asarray(ampere.parallel_vector_potential)
        solver_elapsed += ampere.elapsed_s
    else:
        apar = state.parallel_vector_potential

    if init.config.static_rhs.with_bpar:
        bpar_rhs = _time_block(
            f"{label}.field.bpar_rhs_moment",
            timings,
            lambda: compute_b_parallel_rhs(
                distribution=state.distribution,
                mesh=init.mesh,
                config=init.config,
                context=context,
                vp_weights=vp_weights,
                mu_weights=mu_weights,
            ),
        )
        bpar = _time_block(f"{label}.field.bpar_solve", timings, lambda: solve_b_parallel(bpar_rhs))
    else:
        bpar = jnp.zeros_like(state.parallel_magnetic_perturbation)

    return (
        JaxState(
            distribution=state.distribution,
            density=density,
            temperature=state.temperature,
            electrostatic_potential=jnp.asarray(result.potential),
            parallel_vector_potential=apar,
            parallel_magnetic_perturbation=bpar,
            parallel_electric_field=state.parallel_electric_field,
        ),
        float(solver_elapsed),
    )


def _profile_step_evolve(
    label: str,
    init: Any,
    state: JaxState,
    context: Any,
    solver: Any,
    vp_weights: jax.Array,
    mu_weights: jax.Array,
    timings: list[tuple[str, float]],
    iteration_rows: list[tuple[str, int, float, int]],
) -> JaxState:
    static_rhs = _time_block(
        f"{label}.static_rhs",
        timings,
        lambda: compute_full_genex_static_rhs(
            init=init,
            state=state,
            context=context,
            state_factory=JaxState,
            vp_weights=vp_weights,
            mu_weights=mu_weights,
        ),
    )
    if not init.config.static_rhs.with_em_flutter:
        return static_rhs

    lambda_ohms, b_ohms = _time_block(
        f"{label}.ohm_moments",
        timings,
        lambda: compute_ohms_law_moments(
            distribution=state.distribution,
            static_rhs_distribution=static_rhs.distribution,
            mesh=init.mesh,
            config=init.config,
            context=context,
            vp_weights=vp_weights,
            mu_weights=mu_weights,
        ),
    )

    t0 = time.perf_counter()
    ohms = solver.solve_ohms_law(np.asarray(lambda_ohms), np.asarray(b_ohms), init)
    timings.append((f"{label}.ohm_solve", time.perf_counter() - t0))
    _record_iterations(f"{label}.ohm", solver.last_ohms_iterations, iteration_rows)

    dynamic_distribution = _time_block(
        f"{label}.dynamic_rhs",
        timings,
        lambda: compute_dynamic_rhs(
            distribution=state.distribution,
            e_parallel=jnp.asarray(ohms.parallel_electric_field),
            config=init.config,
            context=context,
        ),
    )

    rhs_distribution = _time_block(
        f"{label}.rhs_sum",
        timings,
        lambda: static_rhs.distribution + dynamic_distribution,
    )
    rhs_density, rhs_temperature = _time_block(
        f"{label}.rhs_moments",
        timings,
        lambda: recompute_moments(rhs_distribution, mu_weights, vp_weights),
    )
    return JaxState(
        distribution=rhs_distribution,
        density=rhs_density,
        temperature=rhs_temperature,
        electrostatic_potential=static_rhs.electrostatic_potential,
        parallel_vector_potential=static_rhs.parallel_vector_potential,
        parallel_magnetic_perturbation=static_rhs.parallel_magnetic_perturbation,
        parallel_electric_field=jnp.zeros_like(state.parallel_electric_field),
    )


def run(args: argparse.Namespace) -> int:
    raw = json.loads(args.config.read_text(encoding="utf-8"))
    init_config = load_config(args.config)
    step_config = _load_timestep_config(raw, base=args.config.parent)
    restart_path = args.restart or init_config.output_h5
    if not restart_path.is_absolute() and not restart_path.exists():
        restart_path = args.config.parent / restart_path

    t_total = time.perf_counter()
    timings: list[tuple[str, float]] = []
    iteration_rows: list[tuple[str, int, float, int]] = []
    init = _time_block("load_restart", timings, lambda: load_device_restart_h5(restart_path, init_config))
    state = _time_block("to_jax_state", timings, lambda: _to_jax_state(init))
    initial = state
    context = _time_block("build_runtime_context", timings, lambda: build_runtime_context(init, step_config.boundary_condition))
    backend = str(getattr(step_config.field_solve, "backend", "cpu-pyamg"))
    if backend == "cpu-pyamg":
        solver = _time_block("build_cpu_field_solver", timings, lambda: CpuFieldEquationSolver(init, step_config.field_solve))
    elif backend == "gpu-amgx":
        solver = _time_block("build_gpu_field_solver", timings, lambda: GpuFieldEquationSolver(init, step_config.field_solve))
    else:
        raise ValueError("field_solve.backend must be 'cpu-pyamg' or 'gpu-amgx'")
    try:
        vp_weights, mu_weights = _velocity_weights(init)
        dt = _timestep_dt(init)

        state = _profile_step_finish("initial_finish", state, initial, context, solver, init, timings, iteration_rows)
        for warmup in range(int(args.warmup_steps)):
            t0 = time.perf_counter()
            state, _ = rk4_step(state, init, context, solver)
            _block(state)
            timings.append((f"warmup_step_{warmup + 1}", time.perf_counter() - t0))
        initial = state

        solver.clear_timestep_preconditioners()
        k1 = _profile_step_evolve("rk1", init, initial, context, solver, vp_weights, mu_weights, timings, iteration_rows)
        state_out = _time_block("rk1.accumulate", timings, lambda: _state_add(initial, dt / 6.0, k1))

        inc = _time_block("rk2.build_inc", timings, lambda: _state_lin_comb(1.0, initial, 0.5 * dt, k1))
        inc = _profile_step_finish("rk2.finish", inc, initial, context, solver, init, timings, iteration_rows)
        k2 = _profile_step_evolve("rk2", init, inc, context, solver, vp_weights, mu_weights, timings, iteration_rows)
        state_out = _time_block("rk2.accumulate", timings, lambda: _state_add(state_out, dt / 3.0, k2))

        inc = _time_block("rk3.build_inc", timings, lambda: _state_lin_comb(1.0, initial, 0.5 * dt, k2))
        inc = _profile_step_finish("rk3.finish", inc, initial, context, solver, init, timings, iteration_rows)
        k3 = _profile_step_evolve("rk3", init, inc, context, solver, vp_weights, mu_weights, timings, iteration_rows)
        state_out = _time_block("rk3.accumulate", timings, lambda: _state_add(state_out, dt / 3.0, k3))

        inc = _time_block("rk4.build_inc", timings, lambda: _state_lin_comb(1.0, initial, dt, k3))
        inc = _profile_step_finish("rk4.finish", inc, initial, context, solver, init, timings, iteration_rows)
        k4 = _profile_step_evolve("rk4", init, inc, context, solver, vp_weights, mu_weights, timings, iteration_rows)
        state_out = _time_block("rk4.accumulate", timings, lambda: _state_add(state_out, dt / 6.0, k4))

        state_out = _profile_step_finish("final_finish", state_out, initial, context, solver, init, timings, iteration_rows)
        _block(state_out)
        total = time.perf_counter() - t_total
    finally:
        close = getattr(solver, "close", None)
        if callable(close):
            close()
        if backend == "gpu-amgx":
            shutdown_amgx()

    print("One-step Vlasov RK4 profile")
    print(f"  backend: {jax.default_backend()}")
    print(f"  devices: {', '.join(str(device) for device in jax.devices())}")
    print(f"  restart: {restart_path}")
    print(f"  warmup steps: {args.warmup_steps}")
    print(f"  state shape: {tuple(state_out.distribution.shape)}")
    print("")
    print(f"{'substep':42s} {'seconds':>12s}")
    print("-" * 57)
    for name, elapsed in timings:
        print(f"{name:42s} {elapsed:12.6f}")
    print("-" * 57)
    print(f"{'total':42s} {total:12.6f}")
    print("")
    print(f"{'solver call':34s} {'min':>6s} {'mean':>8s} {'max':>6s}")
    print("-" * 57)
    for name, min_iter, mean_iter, max_iter in iteration_rows:
        print(f"{name:34s} {min_iter:6d} {mean_iter:8.2f} {max_iter:6d}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("case/tcv-21/vlasov_config.json"))
    parser.add_argument("--restart", type=Path, default=None)
    parser.add_argument("--warmup-steps", type=int, default=0)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
