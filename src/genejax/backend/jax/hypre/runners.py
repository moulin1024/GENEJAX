"""Model-specialized HYPRE XLA FFI runners for Maxwell, Ohm, and general elliptic solves."""

from __future__ import annotations

from typing import Any

import jax
import jax.ffi
import jax.numpy as jnp
import numpy as np

from genejax.backend.jax._cuda_build import c_layout
from genejax.backend.jax.hypre.runtime import ffi_target_name, register_local_model
from genejax.field_solver.inputs import MaxwellFieldInputs, OhmInputs
from genejax.field_solver.placement import FieldSolverPlacement
from genejax.field_solver.stage.policies import FieldSolvePolicy
from genejax.field_solver.stage.solve import FieldSolverBackend
from genejax.field_solver.stage.types import (
    EquationSolveDiagnostics,
    FieldInitialGuess,
    FieldSolveDiagnostics,
    FieldSolveOutputs,
)
from genejax.model.policies import HyprePolicy, resolve_execution_policies


def _guess_or_zeros(value: Any | None, template: Any) -> jax.Array:
    if value is None:
        return jnp.zeros_like(template, dtype=jnp.float64)
    return jnp.asarray(value, dtype=jnp.float64)


def build_jitted_hypre_field_stage_runner(
    static: Any,
    caches: Any,
    policy: FieldSolvePolicy,
    *,
    hypre_policy: HyprePolicy | None = None,
):
    """Build a model-specialized HYPRE XLA FFI runner for Maxwell (+ optional Ohm) solves."""
    exec_policies = resolve_execution_policies()
    resolved_hypre = exec_policies.hypre if hypre_policy is None else hypre_policy
    reg, mode = register_local_model(
        static, caches, policy, resolved_hypre, observability=exec_policies.observability,
    )
    model_id = int(reg.model_id)
    maxwell_target = ffi_target_name("genejax_hypre_solve_maxwell", mode)
    ohm_target = ffi_target_name("genejax_hypre_solve_ohm", mode)

    def _call_maxwell(co_qn, b_qn, b_amp, guess_phi, guess_apar):
        co_qn = jnp.asarray(co_qn, dtype=jnp.float64)
        b_qn = jnp.asarray(b_qn, dtype=jnp.float64)
        b_amp = jnp.asarray(b_amp, dtype=jnp.float64)
        guess_phi = jnp.asarray(guess_phi, dtype=jnp.float64)
        guess_apar = jnp.asarray(guess_apar, dtype=jnp.float64)
        out_types = (
            jax.ShapeDtypeStruct(guess_phi.shape, jnp.float64),
            jax.ShapeDtypeStruct(guess_apar.shape, jnp.float64),
            jax.ShapeDtypeStruct((2, 3), jnp.float64),
        )
        call = jax.ffi.ffi_call(
            maxwell_target,
            out_types,
            input_layouts=(c_layout(2),) * 5,
            output_layouts=(c_layout(2), c_layout(2), c_layout(2)),
        )
        return call(co_qn, b_qn, b_amp, guess_phi, guess_apar, model_id=np.int64(model_id))

    def _call_ohm(lam_ohm, b_ohm, guess_epar):
        lam_ohm = jnp.asarray(lam_ohm, dtype=jnp.float64)
        b_ohm = jnp.asarray(b_ohm, dtype=jnp.float64)
        guess_epar = jnp.asarray(guess_epar, dtype=jnp.float64)
        out_types = (
            jax.ShapeDtypeStruct(guess_epar.shape, jnp.float64),
            jax.ShapeDtypeStruct((3,), jnp.float64),
        )
        call = jax.ffi.ffi_call(
            ohm_target,
            out_types,
            input_layouts=(c_layout(2),) * 3,
            output_layouts=(c_layout(2), c_layout(1)),
        )
        return call(lam_ohm, b_ohm, guess_epar, model_id=np.int64(model_id))

    def run(
        field_inputs: MaxwellFieldInputs,
        field_static: Any,
        field_caches: Any,
        **kwargs: Any,
    ) -> FieldSolveOutputs:
        if field_static is not static or field_caches is not caches:
            raise ValueError("HYPRE field runner is bound to one static/caches pair")
        kwargs.pop("policy", None)
        placement = kwargs.get("placement") or FieldSolverPlacement()
        initial_guess = kwargs.get("initial_guess") or FieldInitialGuess()
        guess_phi = _guess_or_zeros(initial_guess.phi, field_inputs.b_qn)
        guess_apar = _guess_or_zeros(initial_guess.apar, field_inputs.b_amps_law)
        phi, apar, ds = _call_maxwell(
            field_inputs.co_qn,
            field_inputs.b_qn,
            field_inputs.b_amps_law,
            guess_phi,
            guess_apar,
        )
        if policy.bpar_mode == "source":
            bpar = field_inputs.b_bpar
        elif policy.bpar_mode == "zero":
            bpar = jnp.zeros_like(field_inputs.b_bpar)
        else:
            raise ValueError(f"unsupported bpar_mode: {policy.bpar_mode!r}")

        qn_diag = EquationSolveDiagnostics(ds[0, 0], ds[0, 1], ds[0, 2])
        amp_diag = EquationSolveDiagnostics(ds[1, 0], ds[1, 1], ds[1, 2])
        ohm_inputs = kwargs.get("ohm_inputs")
        if ohm_inputs is None:
            return FieldSolveOutputs(
                phi=phi,
                apar=apar,
                bpar=bpar,
                epar=None,
                diagnostics=FieldSolveDiagnostics(
                    quasineutrality=qn_diag,
                    ampere=amp_diag,
                    placement=placement,
                ),
            )
        guess_epar = _guess_or_zeros(initial_guess.epar, ohm_inputs.b_ohm)
        epar, ods = _call_ohm(ohm_inputs.lambda_ohm, ohm_inputs.b_ohm, guess_epar)
        return FieldSolveOutputs(
            phi=phi,
            apar=apar,
            bpar=bpar,
            epar=epar,
            diagnostics=FieldSolveDiagnostics(
                quasineutrality=qn_diag,
                ampere=amp_diag,
                ohm=EquationSolveDiagnostics(ods[0], ods[1], ods[2]),
                placement=placement,
            ),
        )

    run._hypre_registration = reg  # type: ignore[attr-defined]
    return run


def build_jitted_hypre_ohm_solve_runner(
    static: Any,
    caches: Any,
    policy: FieldSolvePolicy,
    *,
    hypre_policy: HyprePolicy | None = None,
):
    """Build a model-specialized HYPRE XLA FFI runner for Ohm-only solves."""
    exec_policies = resolve_execution_policies()
    resolved_hypre = exec_policies.hypre if hypre_policy is None else hypre_policy
    reg, mode = register_local_model(
        static, caches, policy, resolved_hypre, observability=exec_policies.observability,
    )
    model_id = int(reg.model_id)
    ohm_target = ffi_target_name("genejax_hypre_solve_ohm", mode)

    def run(ohm_inputs: OhmInputs, initial_guess: Any = None):
        lam_ohm = jnp.asarray(ohm_inputs.lambda_ohm, dtype=jnp.float64)
        b_ohm = jnp.asarray(ohm_inputs.b_ohm, dtype=jnp.float64)
        guess_epar = _guess_or_zeros(initial_guess, b_ohm)
        out_types = (
            jax.ShapeDtypeStruct(guess_epar.shape, jnp.float64),
            jax.ShapeDtypeStruct((3,), jnp.float64),
        )
        call = jax.ffi.ffi_call(
            ohm_target,
            out_types,
            input_layouts=(c_layout(2),) * 3,
            output_layouts=(c_layout(2), c_layout(1)),
        )
        epar, ds = call(lam_ohm, b_ohm, guess_epar, model_id=np.int64(model_id))
        return epar, EquationSolveDiagnostics(ds[0], ds[1], ds[2])

    run._hypre_registration = reg  # type: ignore[attr-defined]
    return run


def solve_field_operator_hypre(
    co: Any,
    xi: Any,
    lam: Any,
    rhs: Any,
    static: Any,
    *,
    x0: Any = None,
    tol: float = 1.0e-10,
    atol: float = 1.0e-12,
    maxiter: int = 100,
    hypre_policy: HyprePolicy | None = None,
):
    """Solve a batched general 5-point elliptic system via HYPRE XLA FFI (e.g. MMS)."""
    exec_policies = resolve_execution_policies()
    resolved_hypre = exec_policies.hypre if hypre_policy is None else hypre_policy
    solve_policy = FieldSolvePolicy(tol=float(tol), atol=float(atol), maxiter=int(maxiter))

    co_arr = jnp.asarray(co, dtype=jnp.float64)
    xi_arr = jnp.asarray(xi, dtype=jnp.float64)
    lam_arr = jnp.asarray(lam, dtype=jnp.float64)
    rhs_arr = jnp.asarray(rhs, dtype=jnp.float64)
    if co_arr.ndim == 1:
        co_arr = co_arr[None, :]
    if lam_arr.ndim == 1:
        lam_arr = jnp.broadcast_to(lam_arr[None, :], (co_arr.shape[0], lam_arr.shape[0]))
    if rhs_arr.ndim == 1:
        rhs_arr = rhs_arr[None, :]
    guess_arr = _guess_or_zeros(x0, rhs_arr)
    if guess_arr.ndim == 1:
        guess_arr = guess_arr[None, :]

    reg, mode = register_local_model(
        static,
        None,
        solve_policy,
        resolved_hypre,
        observability=exec_policies.observability,
        xi_override=np.asarray(xi_arr, dtype=np.float64),
    )
    target = ffi_target_name("genejax_hypre_solve_general", mode)
    out_types = (
        jax.ShapeDtypeStruct(guess_arr.shape, jnp.float64),
        jax.ShapeDtypeStruct((3,), jnp.float64),
    )
    call = jax.ffi.ffi_call(
        target,
        out_types,
        input_layouts=(c_layout(2), c_layout(1), c_layout(2), c_layout(2), c_layout(2)),
        output_layouts=(c_layout(2), c_layout(1)),
    )
    sol, ds = call(co_arr, xi_arr, lam_arr, rhs_arr, guess_arr, model_id=np.int64(reg.model_id))
    # Keep reg alive until the synchronous FFI output is ready.
    jax.block_until_ready(ds)
    return sol, {
        "max_residual_norm": ds[0],
        "max_relative_residual": ds[1],
        "iterations": ds[2],
    }


def _build_stage_runner_for_model(static_model: Any):
    policy = static_model.policies["field"]["policy"]
    hypre_policy = resolve_execution_policies(model=static_model).hypre
    return build_jitted_hypre_field_stage_runner(
        static_model.field_static,
        static_model.field_caches,
        policy,
        hypre_policy=hypre_policy,
    )


def _build_ohm_runner_for_model(static_model: Any):
    policy = static_model.policies["field"]["policy"]
    hypre_policy = resolve_execution_policies(model=static_model).hypre
    return build_jitted_hypre_ohm_solve_runner(
        static_model.field_static,
        static_model.field_caches,
        policy,
        hypre_policy=hypre_policy,
    )


def get_hypre_backend() -> FieldSolverBackend:
    """Return the unified HYPRE backend contract registered with ``field_solver``."""
    return FieldSolverBackend(
        build_maxwell_runner=build_jitted_hypre_field_stage_runner,
        build_ohm_runner=build_jitted_hypre_ohm_solve_runner,
        build_model_maxwell_runner=_build_stage_runner_for_model,
        build_model_ohm_runner=_build_ohm_runner_for_model,
        solve_operator=solve_field_operator_hypre,
    )
