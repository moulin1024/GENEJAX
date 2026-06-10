"""Orchestrate field-equation request assembly and solves for one stage."""

from __future__ import annotations

import jax.numpy as jnp

from genejax_refactor.field_solver.equations import (
    FieldEquationRequest,
    FieldEquationStaticCaches,
    assemble_ampere_request,
    assemble_ohm_request,
    assemble_quasineutrality_request,
)
from genejax_refactor.field_solver.gmg import solve_field_operator_gmg_batched
from genejax_refactor.field_solver.inputs import MaxwellFieldInputs, OhmInputs
from genejax_refactor.field_solver.placement import FieldSolverPlacement
from genejax_refactor.field_solver.stage.policies import GMGPolicy
from genejax_refactor.field_solver.stage.types import (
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
):
    """Solve quasineutrality and Ampere requests for all planes."""

    policy = GMGPolicy() if policy is None else policy
    initial_guess = FieldInitialGuess() if initial_guess is None else initial_guess
    n_phi = int(field_inputs.co_qn.shape[0])
    phi_values = []
    apar_values = []
    qn_infos = []
    amp_infos = []
    for phi_index in range(n_phi):
        qn_request = assemble_quasineutrality_request(
            field_inputs.co_qn[phi_index],
            field_inputs.b_qn[phi_index],
            static,
            caches,
        )
        amp_request = assemble_ampere_request(field_inputs.b_amps_law[phi_index], static, caches)
        phi_solution, qn_info = solve_field_request(
            qn_request,
            static,
            policy=policy,
            x0=None if initial_guess.phi is None else initial_guess.phi[phi_index],
        )
        apar_solution, amp_info = solve_field_request(
            amp_request,
            static,
            policy=policy,
            x0=None if initial_guess.apar is None else initial_guess.apar[phi_index],
        )
        phi_values.append(phi_solution)
        apar_values.append(apar_solution)
        qn_infos.append(qn_info)
        amp_infos.append(amp_info)

    if policy.bpar_mode == "source":
        bpar = field_inputs.b_bpar
    elif policy.bpar_mode == "zero":
        bpar = jnp.zeros_like(field_inputs.b_bpar)
    else:
        raise ValueError(f"unsupported bpar_mode: {policy.bpar_mode!r}")

    return (
        jnp.stack(phi_values, axis=0),
        jnp.stack(apar_values, axis=0),
        bpar,
        FieldSolveDiagnostics(
            quasineutrality=_stack_diagnostics(qn_infos),
            ampere=_stack_diagnostics(amp_infos),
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
    epar_values = []
    infos = []
    for phi_index in range(n_phi):
        request = assemble_ohm_request(
            ohm_inputs.lambda_ohm[phi_index],
            ohm_inputs.b_ohm[phi_index],
            static,
            caches,
        )
        solution, info = solve_field_request(
            request,
            static,
            policy=policy,
            x0=None if initial_guess is None else initial_guess[phi_index],
        )
        epar_values.append(solution)
        infos.append(info)
    return jnp.stack(epar_values, axis=0), _stack_diagnostics(infos)


def solve_field_request(
    request: FieldEquationRequest,
    static,
    *,
    policy: GMGPolicy,
    x0=None,
):
    """Solve one unbatched field-equation request with the configured policy."""

    solution, info = solve_field_operator_gmg_batched(
        request.coeffs[None, ...],
        request.rhs[None, ...],
        request.diag[None, ...],
        static,
        level_operators=_batch_level_operators(request.level_operators),
        x0=None if x0 is None else x0[None, ...],
        tol=policy.tol,
        atol=policy.atol,
        maxiter=policy.maxiter,
        gmg_presweeps=policy.presweeps,
        gmg_postsweeps=policy.postsweeps,
        gmg_coarsest_sweeps=policy.coarsest_sweeps,
    )
    return solution[0], info


def _batch_level_operators(level_operators: tuple[dict[str, object], ...]) -> tuple[dict[str, object], ...]:
    return tuple(
        {
            "coeffs": level["coeffs"][None, ...],
            "diag": level["diag"][None, ...],
        }
        for level in level_operators
    )


def _stack_diagnostics(infos: list[dict[str, object]]) -> EquationSolveDiagnostics:
    return EquationSolveDiagnostics(
        max_residual_norm=jnp.stack([info["max_residual_norm"] for info in infos], axis=0),
        max_relative_residual=jnp.stack([info["max_relative_residual"] for info in infos], axis=0),
        iterations=jnp.stack([info["iterations"] for info in infos], axis=0),
    )
