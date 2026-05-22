"""JAX-first RK4 pipeline."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..types import SimulationState, StaticContext
from .adapters import from_jax_state, replace_jax_fields, to_jax_state
from .field_assembly import solve_assembled_jax_direct
from .operators import collision_moments_jax, coulomb_logarithm_jax, field_inputs_jax
from .stage import (
    compute_ohm_buffers_jax,
    compute_pre_dynamic_rhs_jax,
    field_systems_for_stage_jax,
    finish_rhs_with_epar_jax,
    ohm_system_for_stage_jax,
)
from .types import JaxFieldInputs, JaxSolverState, JaxState, JaxStaticContext


def make_solver_state(
    host_context: StaticContext,
    *,
    field_solver: str = "jax_direct",
    ohms_law_backend: str = "jax_direct",
) -> JaxSolverState:
    """Create solver state for the JAX runtime."""

    _require_jax_direct(field_solver, name="field_solver")
    _require_jax_direct(ohms_law_backend, name="ohms_law_backend")
    return JaxSolverState(
        host_context=host_context,
        field_solver=field_solver,
        ohms_law_backend=ohms_law_backend,
    )


def rk4_step_jax(
    state: JaxState,
    static: JaxStaticContext,
    solver_state: JaxSolverState,
) -> tuple[JaxState, JaxSolverState, dict[str, Any]]:
    """Advance one GENEX-style RK4 step with JAX arrays throughout."""

    import jax.numpy as jnp

    _require_jax_direct(solver_state.field_solver, name="field_solver")
    _require_jax_direct(solver_state.ohms_law_backend, name="ohms_law_backend")

    dt = static.config["dt"]
    nodes = (0.0, 0.5, 0.5, 1.0)
    weights = (1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0)
    initial = state
    accumulated = state
    previous_df = None
    stage_metrics = []
    collog = None
    if static.config["coll_type"] == "bgk":
        collog = coulomb_logarithm_jax(collision_moments_jax(initial.f, static), static)

    for stage_index, (node, weight) in enumerate(zip(nodes, weights, strict=True), start=1):
        if stage_index == 1:
            stage_state = initial
        else:
            if previous_df is None:
                raise RuntimeError("RK4 previous stage derivative is missing")
            stage_state = _state_plus_df(
                initial,
                previous_df,
                scale=jnp.asarray(node, dtype=jnp.float64) * dt,
                time=initial.time + jnp.asarray(node, dtype=jnp.float64) * dt,
                step_index=initial.step_index,
            )

        stage_df, metrics = _evolve_stage_jax(
            stage_state,
            static,
            solve_fields_before_rhs=stage_index != 1,
            collog=collog,
        )
        accumulated = _state_plus_df(
            accumulated,
            stage_df,
            scale=jnp.asarray(weight, dtype=jnp.float64) * dt,
            time=initial.time,
            step_index=initial.step_index,
        )
        previous_df = stage_df
        stage_metrics.append({"stage": stage_index, **metrics})

    finished_input = accumulated._replace(
        time=initial.time + dt,
        step_index=initial.step_index + 1,
    )
    final_inputs = field_inputs_jax(finished_input.f, static)
    phi, apar, bpar, final_info = _solve_fields_jax_direct(
        finished_input,
        static,
        final_inputs,
    )
    finished = replace_jax_fields(finished_input, phi=phi, apar=apar, bpar=bpar)
    diagnostics = {
        "schema": "genejax.refactor.runtime.jax_backend.rk4_step.v2",
        "dt": dt,
        "stages": stage_metrics,
        "final_field_solve": final_info,
        "rhs_max_abs": jnp.max(jnp.abs(previous_df)) if previous_df is not None else 0.0,
    }
    return finished, solver_state, _host_diagnostics(diagnostics)


def run_steps_jax(
    state: JaxState,
    static: JaxStaticContext,
    solver_state: JaxSolverState,
    *,
    n_steps: int,
) -> tuple[JaxState, JaxSolverState, list[dict[str, Any]]]:
    """Run multiple RK4 steps through the JAX backend."""

    diagnostics = []
    current = state
    current_solver = solver_state
    for _ in range(int(n_steps)):
        current, current_solver, info = rk4_step_jax(current, static, current_solver)
        diagnostics.append(info)
    return current, current_solver, diagnostics


def step_jax_first(
    state: SimulationState,
    host_context: StaticContext,
    static: JaxStaticContext,
    *,
    field_solver: str = "jax_direct",
    ohms_law_backend: str = "jax_direct",
) -> tuple[SimulationState, dict[str, Any]]:
    """Compatibility boundary: host state in/out, JAX runtime inside."""

    jax_state = to_jax_state(state, host_context)
    solver_state = make_solver_state(
        host_context,
        field_solver=field_solver,
        ohms_law_backend=ohms_law_backend,
    )
    out, _, diagnostics = rk4_step_jax(jax_state, static, solver_state)
    return from_jax_state(out, host_context), diagnostics


def solve_fields_for_state_jax(
    state: JaxState,
    static: JaxStaticContext,
    solver_state: JaxSolverState,
) -> tuple[JaxState, dict[str, Any]]:
    """Return ``state`` with Maxwell fields solved through JAX sparse solve."""

    _require_jax_direct(solver_state.field_solver, name="field_solver")
    field_inputs = field_inputs_jax(state.f, static)
    phi, apar, bpar, info = _solve_fields_jax_direct(state, static, field_inputs)
    return replace_jax_fields(state, phi=phi, apar=apar, bpar=bpar), info


def _evolve_stage_jax(
    stage_state: JaxState,
    static: JaxStaticContext,
    *,
    solve_fields_before_rhs: bool,
    collog,
):
    field_inputs = field_inputs_jax(stage_state.f, static)
    phi, apar, bpar, field_info = _solve_fields_jax_direct(stage_state, static, field_inputs)
    if solve_fields_before_rhs:
        stage_state = replace_jax_fields(stage_state, phi=phi, apar=apar, bpar=bpar)

    pre_dynamic_df, pre_dynamic_metrics = compute_pre_dynamic_rhs_jax(
        stage_state,
        static,
        collog,
        collect_metrics=False,
    )
    lambda_ohm, b_ohm, dfdvp = compute_ohm_buffers_jax(
        stage_state,
        pre_dynamic_df,
        static,
    )
    e_parallel, ohms_info = _solve_ohms_jax_direct(
        stage_state,
        static,
        lambda_ohm,
        b_ohm,
    )
    rhs, finish_metrics = finish_rhs_with_epar_jax(
        stage_state,
        pre_dynamic_df,
        e_parallel,
        static,
        dfdvp=dfdvp,
        collect_metrics=False,
    )
    return rhs, {
        "field_solve": field_info,
        "ohms_law": ohms_info,
        **pre_dynamic_metrics,
        **finish_metrics,
    }


def _solve_fields_jax_direct(
    state: JaxState,
    static: JaxStaticContext,
    field_inputs: JaxFieldInputs,
):
    import jax.numpy as jnp

    phi_planes = []
    apar_planes = []
    bpar_planes = []
    infos = []
    n_phi = int(state.f.shape[0])
    for phi_index in range(n_phi):
        qn_data, qn_rhs, amp_data, amp_rhs = field_systems_for_stage_jax(
            field_inputs,
            static,
            phi_index,
        )
        phi, qn_info = solve_assembled_jax_direct(
            qn_data,
            qn_rhs,
            static,
            equation="quasineutrality",
        )
        apar, amp_info = solve_assembled_jax_direct(
            amp_data,
            amp_rhs,
            static,
            equation="ampere",
        )
        if static.config["with_bpar"]:
            bpar = field_inputs.b_bpar[phi_index]
            bpar_info = {"solver": "copy_b_bpar", "max_abs": jnp.max(jnp.abs(bpar))}
        else:
            bpar = jnp.zeros_like(field_inputs.b_bpar[phi_index])
            bpar_info = {"solver": "disabled_by_with_bpar", "max_abs": 0.0}
        phi_planes.append(phi)
        apar_planes.append(apar)
        bpar_planes.append(bpar)
        infos.append(
            {
                "schema": "genejax.refactor.runtime.field_solve.jax_direct.v1",
                "quasineutrality": qn_info,
                "ampere": amp_info,
                "bpar": bpar_info,
            }
        )
    return (
        jnp.stack(phi_planes, axis=0),
        jnp.stack(apar_planes, axis=0),
        jnp.stack(bpar_planes, axis=0),
        _compact_solver_info_jax(infos),
    )


def _solve_ohms_jax_direct(
    state: JaxState,
    static: JaxStaticContext,
    lambda_ohm,
    b_ohm,
):
    import jax.numpy as jnp

    epar_planes = []
    infos = []
    n_phi = int(state.f.shape[0])
    for phi_index in range(n_phi):
        data, rhs = ohm_system_for_stage_jax(lambda_ohm, b_ohm, static, phi_index)
        epar, solver_info = solve_assembled_jax_direct(
            data,
            rhs,
            static,
            equation="ohms_law",
        )
        epar_planes.append(epar)
        infos.append(
            {
                "lambda_max_abs": jnp.max(jnp.abs(lambda_ohm[phi_index])),
                "b_max_abs": jnp.max(jnp.abs(b_ohm[phi_index])),
                "solver": solver_info,
            }
        )
    return jnp.stack(epar_planes, axis=0), _compact_solver_info_jax(infos)


def _compact_solver_info_jax(infos: list[dict[str, Any]]) -> dict[str, Any]:
    import jax.numpy as jnp

    return {
        "n_planes": len(infos),
        "max_residual_norm": jnp.max(jnp.stack([_nested_jax_scalar(info, "residual_norm") for info in infos])),
        "max_relative_residual": jnp.max(
            jnp.stack([_nested_jax_scalar(info, "relative_residual") for info in infos])
        ),
        "raw": infos,
    }


def _nested_jax_scalar(value: Any, key: str):
    import jax.numpy as jnp

    if isinstance(value, dict):
        matches = [
            _nested_jax_scalar(item, key)
            for item in value.values()
            if isinstance(item, dict)
        ]
        if key in value:
            matches.append(jnp.asarray(value[key], dtype=jnp.float64))
        if matches:
            return jnp.max(jnp.stack(matches))
    return jnp.asarray(0.0, dtype=jnp.float64)


def _state_plus_df(state: JaxState, df, *, scale, time, step_index) -> JaxState:
    return state._replace(
        time=time,
        step_index=step_index,
        f=state.f + scale * df,
    )


def _host_diagnostics(value):
    if isinstance(value, dict):
        return {key: _host_diagnostics(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_host_diagnostics(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_host_diagnostics(item) for item in value)
    if hasattr(value, "shape"):
        arr = np.asarray(value)
        if arr.shape == ():
            return arr.item()
        return arr
    return value


def _require_jax_direct(value: str, *, name: str) -> None:
    if value != "jax_direct":
        raise ValueError(f"{name}={value!r} is no longer supported; use 'jax_direct'.")
