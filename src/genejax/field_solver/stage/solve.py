"""Orchestrate field-equation request assembly and solves for one stage."""

from __future__ import annotations

from math import prod

import jax
import jax.numpy as jnp

from genejax.field_solver.equations import (
    FieldEquationRequest,
    FieldEquationStaticCaches,
    assemble_ampere_request,
    assemble_ohm_request,
    assemble_quasineutrality_request,
)
from genejax.field_solver.gmg import solve_field_operator_gmg_batched
from genejax.field_solver.inputs import MaxwellFieldInputs, OhmInputs
from genejax.field_solver.placement import FieldSolverPlacement
from genejax.field_solver.stage.policies import GMGPolicy
from genejax.field_solver.stage.types import (
    EquationSolveDiagnostics,
    FieldInitialGuess,
    FieldSolveDiagnostics,
    FieldSolveOutputs,
)


def solve_field_stage(
    field_inputs: MaxwellFieldInputs,
    static,
    caches: FieldEquationStaticCaches,
    *,
    ohm_inputs: OhmInputs | None = None,
    policy: GMGPolicy | None = None,
    initial_guess: FieldInitialGuess | None = None,
    placement: FieldSolverPlacement | None = None,
    equation_sharding=None,
) -> FieldSolveOutputs:
    """Solve Maxwell fields and optional Ohm field for one stage."""

    policy = GMGPolicy() if policy is None else policy
    initial_guess = FieldInitialGuess() if initial_guess is None else initial_guess
    placement = FieldSolverPlacement() if placement is None else placement
    phi, apar, bpar, maxwell_diagnostics = solve_maxwell_fields(
        field_inputs,
        static,
        caches,
        policy=policy,
        initial_guess=initial_guess,
        equation_sharding=equation_sharding,
    )
    epar = None
    ohm_diagnostics = None
    if ohm_inputs is not None:
        epar, ohm_diagnostics = solve_ohm_field(
            ohm_inputs,
            static,
            caches,
            policy=policy,
            initial_guess=None if initial_guess.epar is None else initial_guess.epar,
        )
    return FieldSolveOutputs(
        phi=phi,
        apar=apar,
        bpar=bpar,
        epar=epar,
        diagnostics=FieldSolveDiagnostics(
            quasineutrality=maxwell_diagnostics.quasineutrality,
            ampere=maxwell_diagnostics.ampere,
            ohm=ohm_diagnostics,
            placement=placement,
        ),
    )


def solve_maxwell_fields(
    field_inputs: MaxwellFieldInputs,
    static,
    caches: FieldEquationStaticCaches,
    *,
    policy: GMGPolicy | None = None,
    initial_guess: FieldInitialGuess | None = None,
    equation_sharding=None,
):
    """Solve quasineutrality and Ampere requests for all planes."""

    policy = GMGPolicy() if policy is None else policy
    initial_guess = FieldInitialGuess() if initial_guess is None else initial_guess
    n_phi = int(field_inputs.co_qn.shape[0])
    qn_requests = tuple(
        assemble_quasineutrality_request(
            field_inputs.co_qn[phi_index],
            field_inputs.b_qn[phi_index],
            static,
            caches,
        )
        for phi_index in range(n_phi)
    )
    amp_requests = tuple(
        assemble_ampere_request(field_inputs.b_amps_law[phi_index], static, caches)
        for phi_index in range(n_phi)
    )
    qn_batch = _stack_requests(qn_requests)
    amp_batch = _stack_requests(amp_requests)
    batch_shape = (2, n_phi)
    x0 = _stack_maxwell_initial_guess(initial_guess, qn_batch["rhs"], amp_batch["rhs"])

    def place(value):
        if equation_sharding is None or value is None:
            return value
        # Equation axis: QN on species group 0, Ampere on group 1.
        # Preserve phi ownership throughout the batched GMG/Krylov solve.
        return jax.tree.map(lambda a: jax.lax.with_sharding_constraint(a, equation_sharding), value)

    solution, info = _solve_batched_field_system(
        place(_stack_system_axis(qn_batch["coeffs"], amp_batch["coeffs"])),
        place(_stack_system_axis(qn_batch["rhs"], amp_batch["rhs"])),
        place(_stack_system_axis(qn_batch["diag"], amp_batch["diag"])),
        static,
        policy=policy,
        level_operators=place(_stack_level_operator_system_axis(qn_batch["level_operators"], amp_batch["level_operators"])),
        x0=place(x0),
        batch_shape=batch_shape,
    )
    phi_values = solution[0]
    apar_values = solution[1]

    if policy.bpar_mode == "source":
        bpar = field_inputs.b_bpar
    elif policy.bpar_mode == "zero":
        bpar = jnp.zeros_like(field_inputs.b_bpar)
    else:
        raise ValueError(f"unsupported bpar_mode: {policy.bpar_mode!r}")

    return (
        phi_values,
        apar_values,
        bpar,
        FieldSolveDiagnostics(
            quasineutrality=_equation_diagnostics_from_info(info),
            ampere=_equation_diagnostics_from_info(info),
        ),
    )


def solve_ohm_field(
    ohm_inputs: OhmInputs,
    static,
    caches: FieldEquationStaticCaches,
    *,
    policy: GMGPolicy | None = None,
    initial_guess=None,
):
    """Solve Ohm-law requests for all planes."""

    policy = GMGPolicy() if policy is None else policy
    n_phi = int(ohm_inputs.lambda_ohm.shape[0])
    requests = tuple(
        assemble_ohm_request(
            ohm_inputs.lambda_ohm[phi_index],
            ohm_inputs.b_ohm[phi_index],
            static,
            caches,
        )
        for phi_index in range(n_phi)
    )
    batch = _stack_requests(requests)
    solution, info = _solve_batched_field_system(
        batch["coeffs"],
        batch["rhs"],
        batch["diag"],
        static,
        policy=policy,
        level_operators=batch["level_operators"],
        x0=None if initial_guess is None else jnp.asarray(initial_guess, dtype=jnp.float64),
        batch_shape=(n_phi,),
    )
    return solution, _equation_diagnostics_from_info(info)


def solve_field_request(
    request: FieldEquationRequest,
    static,
    *,
    policy: GMGPolicy,
    x0=None,
):
    """Solve one unbatched field-equation request with the configured policy."""

    solution, info = solve_field_operator_gmg_batched(
        _batch_value(request.coeffs),
        request.rhs[None, ...],
        request.diag[None, ...],
        static,
        level_operators=_batch_level_operators(request.level_operators),
        x0=None if x0 is None else x0[None, ...],
        tol=policy.tol,
        atol=policy.atol,
        maxiter=policy.maxiter,
        preconditioner_precision=policy.preconditioner_precision,
        gmg_presweeps=policy.presweeps,
        gmg_postsweeps=policy.postsweeps,
        gmg_coarsest_sweeps=policy.coarsest_sweeps,
        smoother_unroll=policy.smoother_unroll,
    )
    return solution[0], info


def _batch_level_operators(level_operators: tuple[dict[str, object], ...]) -> tuple[dict[str, object], ...]:
    return tuple(
        {key: _batch_value(value, key=key) for key, value in level.items()}
        for level in level_operators
    )


def _stack_requests(requests: tuple[FieldEquationRequest, ...]) -> dict[str, object]:
    return {
        "coeffs": _stack_values(tuple(request.coeffs for request in requests)),
        "rhs": jnp.stack([request.rhs for request in requests], axis=0),
        "diag": jnp.stack([request.diag for request in requests], axis=0),
        "level_operators": tuple(
            _stack_level_entries(tuple(request.level_operators[level_index] for request in requests))
            for level_index in range(len(requests[0].level_operators))
        ),
    }


def _stack_system_axis(first, second):
    return jnp.stack([first, second], axis=0)


def _stack_level_operator_system_axis(first_levels, second_levels):
    return tuple(
        {
            "coeffs": _stack_system_axis(first["coeffs"], second["coeffs"]),
            "diag": _stack_system_axis(first["diag"], second["diag"]),
        }
        for first, second in zip(first_levels, second_levels, strict=True)
    )


def _stack_maxwell_initial_guess(initial_guess: FieldInitialGuess, qn_rhs, amp_rhs):
    if initial_guess.phi is None and initial_guess.apar is None:
        return None
    phi = jnp.zeros_like(qn_rhs) if initial_guess.phi is None else jnp.asarray(initial_guess.phi, dtype=jnp.float64)
    apar = jnp.zeros_like(amp_rhs) if initial_guess.apar is None else jnp.asarray(initial_guess.apar, dtype=jnp.float64)
    return _stack_system_axis(phi, apar)


def _solve_batched_field_system(
    coeffs,
    rhs,
    diag,
    static,
    *,
    policy: GMGPolicy,
    level_operators,
    x0,
    batch_shape: tuple[int, ...],
):
    solution, info = solve_field_operator_gmg_batched(
        _flatten_batch(coeffs, batch_shape),
        _flatten_batch(rhs, batch_shape),
        _flatten_batch(diag, batch_shape),
        static,
        level_operators=_flatten_level_operator_batch(level_operators, batch_shape),
        x0=None if x0 is None else _flatten_batch(x0, batch_shape),
        tol=policy.tol,
        atol=policy.atol,
        maxiter=policy.maxiter,
        preconditioner_precision=policy.preconditioner_precision,
        gmg_presweeps=policy.presweeps,
        gmg_postsweeps=policy.postsweeps,
        gmg_coarsest_sweeps=policy.coarsest_sweeps,
        smoother_unroll=policy.smoother_unroll,
    )
    return _unflatten_batch(solution, batch_shape), info


def _flatten_batch(value, batch_shape: tuple[int, ...], *, key: str | None = None):
    if isinstance(value, dict):
        return {item_key: _flatten_batch(item, batch_shape, key=item_key) for item_key, item in value.items()}
    if _is_static_operator_key(key):
        return value
    return value.reshape((int(prod(batch_shape)),) + value.shape[len(batch_shape) :])


def _unflatten_batch(value, batch_shape: tuple[int, ...]):
    return value.reshape(tuple(batch_shape) + value.shape[1:])


def _flatten_level_operator_batch(level_operators, batch_shape: tuple[int, ...]):
    return tuple(
        {key: _flatten_batch(value, batch_shape, key=key) for key, value in level.items()}
        for level in level_operators
    )


def _batch_value(value, *, key: str | None = None):
    if isinstance(value, dict):
        return {item_key: _batch_value(item, key=item_key) for item_key, item in value.items()}
    if _is_static_operator_key(key):
        return value
    return value[None, ...]


def _stack_values(values: tuple[object, ...], *, key: str | None = None):
    first = values[0]
    if isinstance(first, dict):
        return {item_key: _stack_values(tuple(value[item_key] for value in values), key=item_key) for item_key in first}
    if _is_static_operator_key(key):
        return first
    return jnp.stack(values, axis=0)


def _stack_level_entries(levels: tuple[dict[str, object], ...]) -> dict[str, object]:
    return {key: _stack_values(tuple(level[key] for level in levels), key=key) for key in levels[0]}


def _is_static_operator_key(key: str | None) -> bool:
    return key is not None and key.endswith("_base")


def _equation_diagnostics_from_info(info: dict[str, object]) -> EquationSolveDiagnostics:
    return EquationSolveDiagnostics(
        max_residual_norm=info["max_residual_norm"],
        max_relative_residual=info["max_relative_residual"],
        iterations=info["iterations"],
    )


def _stack_diagnostics(infos: list[dict[str, object]]) -> EquationSolveDiagnostics:
    return EquationSolveDiagnostics(
        max_residual_norm=jnp.stack([info["max_residual_norm"] for info in infos], axis=0),
        max_relative_residual=jnp.stack([info["max_relative_residual"] for info in infos], axis=0),
        iterations=jnp.stack([info["iterations"] for info in infos], axis=0),
    )
