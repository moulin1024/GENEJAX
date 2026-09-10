"""JIT runners for production field-stage solves."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp

from genejax.field_solver.inputs import MaxwellFieldInputs, OhmInputs
from genejax.field_solver.placement import FieldSolverPlacement
from genejax.field_solver.stage.policies import GMGPolicy
from genejax.field_solver.stage.solve import solve_field_stage, solve_ohm_field
from genejax.field_solver.stage.types import (
    EquationSolveDiagnostics,
    FieldInitialGuess,
    FieldSolveDiagnostics,
    FieldSolveOutputs,
)


def build_jitted_gmg_field_stage_runner(
    static, caches, policy: GMGPolicy, *, equation_mesh=None,
) -> Callable[..., FieldSolveOutputs]:
    """Build a model-specialized JIT runner for GMG field stages."""

    equation_sharding = None
    if equation_mesh is not None:
        from jax.sharding import NamedSharding, PartitionSpec

        if equation_mesh.shape.get("species") != 2:
            raise ValueError("concurrent Maxwell equations require exactly two species partitions")
        equation_sharding = NamedSharding(equation_mesh, PartitionSpec("species", "phi"))

    @jax.jit
    def solve_maxwell(co_qn, b_qn, b_amps_law, b_bpar, guess_phi, guess_apar):
        outputs = solve_field_stage(
            MaxwellFieldInputs(
                co_qn=co_qn,
                b_qn=b_qn,
                b_amps_law=b_amps_law,
                b_bpar=b_bpar,
            ),
            static,
            caches,
            policy=policy,
            initial_guess=FieldInitialGuess(phi=guess_phi, apar=guess_apar),
            equation_sharding=equation_sharding,
        )
        return (
            outputs.phi,
            outputs.apar,
            outputs.bpar,
            outputs.diagnostics.quasineutrality.max_residual_norm,
            outputs.diagnostics.quasineutrality.max_relative_residual,
            outputs.diagnostics.quasineutrality.iterations,
            outputs.diagnostics.ampere.max_residual_norm,
            outputs.diagnostics.ampere.max_relative_residual,
            outputs.diagnostics.ampere.iterations,
        )

    @jax.jit
    def solve_maxwell_ohm(co_qn, b_qn, b_amps_law, b_bpar, lambda_ohm, b_ohm, guess_phi, guess_apar, guess_epar):
        outputs = solve_field_stage(
            MaxwellFieldInputs(
                co_qn=co_qn,
                b_qn=b_qn,
                b_amps_law=b_amps_law,
                b_bpar=b_bpar,
            ),
            static,
            caches,
            ohm_inputs=OhmInputs(lambda_ohm=lambda_ohm, b_ohm=b_ohm),
            policy=policy,
            initial_guess=FieldInitialGuess(phi=guess_phi, apar=guess_apar, epar=guess_epar),
            equation_sharding=equation_sharding,
        )
        return (
            outputs.phi,
            outputs.apar,
            outputs.bpar,
            outputs.epar,
            outputs.diagnostics.quasineutrality.max_residual_norm,
            outputs.diagnostics.quasineutrality.max_relative_residual,
            outputs.diagnostics.quasineutrality.iterations,
            outputs.diagnostics.ampere.max_residual_norm,
            outputs.diagnostics.ampere.max_relative_residual,
            outputs.diagnostics.ampere.iterations,
            outputs.diagnostics.ohm.max_residual_norm,
            outputs.diagnostics.ohm.max_relative_residual,
            outputs.diagnostics.ohm.iterations,
        )

    def run(
        field_inputs: MaxwellFieldInputs,
        field_static,
        field_caches,
        **kwargs,
    ) -> FieldSolveOutputs:
        if field_static is not static or field_caches is not caches:
            raise ValueError("jitted GMG field runner is bound to one static/caches pair")
        kwargs.pop("policy", None)
        placement = kwargs.get("placement") or FieldSolverPlacement()
        initial_guess = kwargs.get("initial_guess") or FieldInitialGuess()
        guess_phi = _guess_or_zeros(initial_guess.phi, field_inputs.b_qn)
        guess_apar = _guess_or_zeros(initial_guess.apar, field_inputs.b_amps_law)
        ohm_inputs = kwargs.get("ohm_inputs")
        if ohm_inputs is None:
            phi, apar, bpar, qn_res, qn_rel, qn_iter, amp_res, amp_rel, amp_iter = solve_maxwell(
                field_inputs.co_qn,
                field_inputs.b_qn,
                field_inputs.b_amps_law,
                field_inputs.b_bpar,
                guess_phi,
                guess_apar,
            )
            return FieldSolveOutputs(
                phi=phi,
                apar=apar,
                bpar=bpar,
                epar=None,
                diagnostics=FieldSolveDiagnostics(
                    quasineutrality=EquationSolveDiagnostics(qn_res, qn_rel, qn_iter),
                    ampere=EquationSolveDiagnostics(amp_res, amp_rel, amp_iter),
                    placement=placement,
                ),
            )

        guess_epar = _guess_or_zeros(initial_guess.epar, ohm_inputs.b_ohm)
        (
            phi,
            apar,
            bpar,
            epar,
            qn_res,
            qn_rel,
            qn_iter,
            amp_res,
            amp_rel,
            amp_iter,
            ohm_res,
            ohm_rel,
            ohm_iter,
        ) = solve_maxwell_ohm(
            field_inputs.co_qn,
            field_inputs.b_qn,
            field_inputs.b_amps_law,
            field_inputs.b_bpar,
            ohm_inputs.lambda_ohm,
            ohm_inputs.b_ohm,
            guess_phi,
            guess_apar,
            guess_epar,
        )
        return FieldSolveOutputs(
            phi=phi,
            apar=apar,
            bpar=bpar,
            epar=epar,
            diagnostics=FieldSolveDiagnostics(
                quasineutrality=EquationSolveDiagnostics(qn_res, qn_rel, qn_iter),
                ampere=EquationSolveDiagnostics(amp_res, amp_rel, amp_iter),
                ohm=EquationSolveDiagnostics(ohm_res, ohm_rel, ohm_iter),
                placement=placement,
            ),
        )

    return run


def build_jitted_gmg_ohm_solve_runner(static, caches, policy: GMGPolicy) -> Callable[..., tuple[object, EquationSolveDiagnostics]]:
    """Build a model-specialized JIT runner for Ohm-only GMG solves."""

    @jax.jit
    def solve_ohm(lambda_ohm, b_ohm, guess_epar):
        epar, diagnostics = solve_ohm_field(
            OhmInputs(lambda_ohm=lambda_ohm, b_ohm=b_ohm),
            static,
            caches,
            policy=policy,
            initial_guess=guess_epar,
        )
        return (
            epar,
            diagnostics.max_residual_norm,
            diagnostics.max_relative_residual,
            diagnostics.iterations,
        )

    def run(ohm_inputs: OhmInputs, initial_guess=None):
        guess_epar = _guess_or_zeros(initial_guess, ohm_inputs.b_ohm)
        epar, residual, relative, iterations = solve_ohm(
            ohm_inputs.lambda_ohm,
            ohm_inputs.b_ohm,
            guess_epar,
        )
        return epar, EquationSolveDiagnostics(residual, relative, iterations)

    return run


def _guess_or_zeros(value: Any | None, template):
    if value is None:
        return jnp.zeros_like(template)
    return jnp.asarray(value, dtype=jnp.float64)
