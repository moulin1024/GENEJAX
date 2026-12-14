"""Orchestrate field-equation stage solves via the lazily registered HYPRE backend."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from genejax.field_solver.equations import FieldEquationStaticCaches
from genejax.field_solver.inputs import MaxwellFieldInputs, OhmInputs
from genejax.field_solver.placement import FieldSolverPlacement
from genejax.field_solver.stage.policies import FieldSolvePolicy
from genejax.field_solver.stage.types import (
    EquationSolveDiagnostics,
    FieldInitialGuess,
    FieldSolveDiagnostics,
    FieldSolveOutputs,
)


@dataclass(frozen=True)
class FieldSolverBackend:
    """Backend-lowering contract consumed by ``field_solver`` and ``timestep``."""

    build_maxwell_runner: Callable[..., Any]
    build_ohm_runner: Callable[..., Any]
    build_model_maxwell_runner: Callable[[Any], Any]
    build_model_ohm_runner: Callable[[Any], Any]
    solve_operator: Callable[..., Any]


_BACKEND: FieldSolverBackend | None = None
_BACKEND_LOADER: Callable[[], FieldSolverBackend] | None = None


def register_field_solver_backend(backend: FieldSolverBackend) -> None:
    """Register a concrete field-solver backend directly."""
    global _BACKEND
    _BACKEND = backend


def register_field_solver_backend_loader(loader: Callable[[], FieldSolverBackend]) -> None:
    """Register a lazy loader invoked on first field solve (avoids import-time JAX init)."""
    global _BACKEND_LOADER
    _BACKEND_LOADER = loader


def get_field_solver_backend() -> FieldSolverBackend:
    """Return the active HYPRE field-solver backend, loading it lazily if needed."""
    global _BACKEND
    if _BACKEND is None and _BACKEND_LOADER is not None:
        _BACKEND = _BACKEND_LOADER()
    if _BACKEND is None:
        raise RuntimeError(
            "HYPRE field-solver backend is not registered. "
            "Import genejax or register a backend via register_field_solver_backend()."
        )
    return _BACKEND


def solve_field_stage(
    field_inputs: MaxwellFieldInputs,
    static,
    caches: FieldEquationStaticCaches,
    *,
    ohm_inputs: OhmInputs | None = None,
    policy: FieldSolvePolicy | None = None,
    initial_guess: FieldInitialGuess | None = None,
    placement: FieldSolverPlacement | None = None,
) -> FieldSolveOutputs:
    """Solve Maxwell fields and optional Ohm field for one stage using HYPRE."""

    resolved_policy = FieldSolvePolicy() if policy is None else policy
    resolved_guess = FieldInitialGuess() if initial_guess is None else initial_guess
    resolved_placement = FieldSolverPlacement() if placement is None else placement
    phi, apar, bpar, maxwell_diagnostics = solve_maxwell_fields(
        field_inputs,
        static,
        caches,
        policy=resolved_policy,
        initial_guess=resolved_guess,
    )
    epar = None
    ohm_diagnostics = None
    if ohm_inputs is not None:
        epar, ohm_diagnostics = solve_ohm_field(
            ohm_inputs,
            static,
            caches,
            policy=resolved_policy,
            initial_guess=resolved_guess.epar,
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
            placement=resolved_placement,
        ),
    )


def solve_maxwell_fields(
    field_inputs: MaxwellFieldInputs,
    static,
    caches: FieldEquationStaticCaches,
    *,
    policy: FieldSolvePolicy | None = None,
    initial_guess: FieldInitialGuess | None = None,
) -> tuple[Any, Any, Any, FieldSolveDiagnostics]:
    """Solve quasineutrality and Ampere equations for all planes using HYPRE."""

    resolved_policy = FieldSolvePolicy() if policy is None else policy
    resolved_guess = FieldInitialGuess() if initial_guess is None else initial_guess
    runner = get_field_solver_backend().build_maxwell_runner(static, caches, resolved_policy)
    outputs = runner(field_inputs, static, caches, initial_guess=resolved_guess)
    return outputs.phi, outputs.apar, outputs.bpar, outputs.diagnostics


def solve_ohm_field(
    ohm_inputs: OhmInputs,
    static,
    caches: FieldEquationStaticCaches,
    *,
    policy: FieldSolvePolicy | None = None,
    initial_guess=None,
) -> tuple[Any, EquationSolveDiagnostics]:
    """Solve Ohm-law equations for all planes using HYPRE."""

    import jax.numpy as jnp

    resolved_policy = FieldSolvePolicy() if policy is None else policy
    runner = get_field_solver_backend().build_ohm_runner(static, caches, resolved_policy)
    return runner(
        ohm_inputs,
        initial_guess=None if initial_guess is None else jnp.asarray(initial_guess, dtype=jnp.float64),
    )


def solve_field_operator(
    co,
    xi,
    lam,
    rhs,
    static,
    *,
    x0=None,
    tol: float = 1.0e-10,
    atol: float = 1.0e-12,
    maxiter: int = 100,
):
    """Solve a general batched five-point elliptic operator using HYPRE."""

    return get_field_solver_backend().solve_operator(
        co, xi, lam, rhs, static, x0=x0, tol=tol, atol=atol, maxiter=maxiter,
    )
