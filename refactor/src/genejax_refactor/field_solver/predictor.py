"""Recycled-subspace initial-guess predictors for field solves."""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

from genejax_refactor.field_solver.equations import (
    FieldEquationStaticCaches,
    assemble_ampere_request,
    assemble_ohm_request,
    assemble_quasineutrality_request,
)
from genejax_refactor.field_solver.equations.batching import stack_requests
from genejax_refactor.field_solver.inputs import MaxwellFieldInputs, OhmInputs
from genejax_refactor.field_solver.operators import field_matvec_batched
from genejax_refactor.field_solver.stage.types import FieldInitialGuess, FieldSolveOutputs


@dataclass(frozen=True)
class FieldRecyclePredictorConfig:
    """Configuration for recycled-subspace field initial guesses."""

    quasineutrality_rank: int = 0
    ampere_rank: int = 0
    ohm_rank: int = 0
    regularization: float = 1.0e-12
    max_history_factor: int = 4

    @property
    def enabled(self) -> bool:
        return (
            int(self.quasineutrality_rank) > 0
            or int(self.ampere_rank) > 0
            or int(self.ohm_rank) > 0
        )


class FieldRecyclePredictor:
    """Maintain recent field corrections and project new solver guesses onto them."""

    def __init__(self, static, caches: FieldEquationStaticCaches, config: FieldRecyclePredictorConfig):
        self.static = static
        self.caches = caches
        self.config = config
        self._phi_history: list[object] = []
        self._apar_history: list[object] = []
        self._epar_history: list[object] = []

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    def project_maxwell(self, field_inputs: MaxwellFieldInputs, initial_guess: FieldInitialGuess) -> FieldInitialGuess:
        """Return a Maxwell initial guess projected from recent qn/Ampere corrections."""

        qn_rank = int(self.config.quasineutrality_rank)
        ampere_rank = int(self.config.ampere_rank)
        if qn_rank <= 0 and ampere_rank <= 0:
            return initial_guess
        qn_batch, amp_batch = self._maxwell_batches(field_inputs)
        return FieldInitialGuess(
            phi=_project_field_guess(
                qn_batch,
                self.static,
                initial_guess.phi,
                self._phi_history,
                rank=qn_rank,
                regularization=float(self.config.regularization),
            ),
            apar=_project_field_guess(
                amp_batch,
                self.static,
                initial_guess.apar,
                self._apar_history,
                rank=ampere_rank,
                regularization=float(self.config.regularization),
            ),
            epar=initial_guess.epar,
        )

    def update_maxwell(self, outputs: FieldSolveOutputs, raw_guess: FieldInitialGuess) -> None:
        """Record solved qn/Ampere corrections relative to the unprojected stage guess."""

        qn_rank = int(self.config.quasineutrality_rank)
        ampere_rank = int(self.config.ampere_rank)
        if qn_rank > 0:
            _append_correction(
                self._phi_history,
                self.static,
                outputs.phi,
                raw_guess.phi,
                max_history=_max_history(qn_rank, int(self.config.max_history_factor)),
            )
        if ampere_rank > 0:
            _append_correction(
                self._apar_history,
                self.static,
                outputs.apar,
                raw_guess.apar,
                max_history=_max_history(ampere_rank, int(self.config.max_history_factor)),
            )

    def project_ohm(self, ohm_inputs: OhmInputs, initial_guess) -> object:
        """Return an Ohm-law initial guess projected from recent epar corrections."""

        if int(self.config.ohm_rank) <= 0:
            return initial_guess
        batch = self._ohm_batch(ohm_inputs)
        return _project_field_guess(
            batch,
            self.static,
            initial_guess,
            self._epar_history,
            rank=int(self.config.ohm_rank),
            regularization=float(self.config.regularization),
        )

    def update_ohm(self, solved_epar, raw_guess) -> None:
        """Record solved Ohm-law corrections relative to the unprojected stage guess."""

        if int(self.config.ohm_rank) <= 0:
            return
        _append_correction(
            self._epar_history,
            self.static,
            solved_epar,
            raw_guess,
            max_history=_max_history(int(self.config.ohm_rank), int(self.config.max_history_factor)),
        )

    def _maxwell_batches(self, field_inputs: MaxwellFieldInputs) -> tuple[dict[str, object], dict[str, object]]:
        n_phi = int(field_inputs.co_qn.shape[0])
        qn_requests = tuple(
            assemble_quasineutrality_request(
                field_inputs.co_qn[phi_index],
                field_inputs.b_qn[phi_index],
                self.static,
                self.caches,
            )
            for phi_index in range(n_phi)
        )
        amp_requests = tuple(
            assemble_ampere_request(field_inputs.b_amps_law[phi_index], self.static, self.caches)
            for phi_index in range(n_phi)
        )
        return stack_requests(qn_requests), stack_requests(amp_requests)

    def _ohm_batch(self, ohm_inputs: OhmInputs) -> dict[str, object]:
        n_phi = int(ohm_inputs.lambda_ohm.shape[0])
        requests = tuple(
            assemble_ohm_request(
                ohm_inputs.lambda_ohm[phi_index],
                ohm_inputs.b_ohm[phi_index],
                self.static,
                self.caches,
            )
            for phi_index in range(n_phi)
        )
        return stack_requests(requests)


def _project_field_guess(
    batch: dict[str, object],
    static,
    initial_guess,
    history: list[object],
    *,
    rank: int,
    regularization: float,
):
    if initial_guess is None or int(rank) <= 0 or not history:
        return initial_guess
    basis = tuple(history[-int(rank) :])
    arrays = static.field_solver_arrays
    inner0 = arrays["inner0"]
    rhs = batch["rhs"]
    coeffs = batch["coeffs"]
    rhs_inner = _rhs_inner(coeffs, rhs, static)
    guess_inner = jnp.asarray(initial_guess, dtype=jnp.float64)[:, inner0]
    residual = rhs_inner - _inner_matvec(coeffs, guess_inner, static)
    basis_inner = jnp.stack([jnp.asarray(item, dtype=jnp.float64) for item in basis], axis=2)
    basis_action = jnp.stack(
        [_inner_matvec(coeffs, jnp.asarray(item, dtype=jnp.float64), static) for item in basis],
        axis=2,
    )
    coeff = _least_squares_coefficients(basis_action, residual, regularization=float(regularization))
    correction = jnp.einsum("bnk,bk->bn", basis_inner, coeff)
    projected_inner = guess_inner + correction
    return _full_field_from_inner(
        projected_inner,
        static,
        boundary_values=rhs[:, arrays["boundary0"]],
    )


def _append_correction(history: list[object], static, solved, raw_guess, *, max_history: int) -> None:
    if solved is None or raw_guess is None:
        return
    inner0 = static.field_solver_arrays["inner0"]
    correction = jnp.asarray(solved, dtype=jnp.float64)[:, inner0] - jnp.asarray(raw_guess, dtype=jnp.float64)[:, inner0]
    history.append(correction)
    if len(history) > int(max_history):
        del history[: len(history) - int(max_history)]


def _least_squares_coefficients(action, residual, *, regularization: float):
    gram = jnp.einsum("bnk,bnl->bkl", action, action)
    rhs = jnp.einsum("bnk,bn->bk", action, residual)
    rank = int(action.shape[2])
    trace = jnp.trace(gram, axis1=1, axis2=2)
    scale = jnp.asarray(regularization, dtype=gram.dtype) * jnp.maximum(trace / max(rank, 1), 1.0e-300)
    eye = jnp.eye(rank, dtype=gram.dtype)
    return jnp.linalg.solve(gram + scale[:, None, None] * eye[None, :, :], rhs[..., None]).squeeze(-1)


def _rhs_inner(coeffs, rhs, static):
    arrays = static.field_solver_arrays
    zero_inner = jnp.zeros((rhs.shape[0], arrays["inner0"].shape[0]), dtype=rhs.dtype)
    boundary_field = _full_field_from_inner(
        zero_inner,
        static,
        boundary_values=rhs[:, arrays["boundary0"]],
    )
    boundary_contribution = field_matvec_batched(coeffs, boundary_field, static)[:, arrays["inner0"]]
    return rhs[:, arrays["inner0"]] - boundary_contribution


def _inner_matvec(coeffs, inner_values, static):
    return field_matvec_batched(
        coeffs,
        _full_field_from_inner(inner_values, static, boundary_values=None),
        static,
    )[:, static.field_solver_arrays["inner0"]]


def _full_field_from_inner(inner_values, static, *, boundary_values):
    arrays = static.field_solver_arrays
    out = jnp.zeros((inner_values.shape[0], arrays["n_points"]), dtype=inner_values.dtype)
    out = out.at[:, arrays["inner0"]].set(inner_values, unique_indices=True)
    if boundary_values is not None:
        out = out.at[:, arrays["boundary0"]].set(boundary_values.astype(inner_values.dtype), unique_indices=True)
    if "ghost0" in arrays:
        ghost_targets = arrays["indices"][arrays["ghost_positions"]]
        out = out.at[:, arrays["ghost0"]].set(out[:, ghost_targets], unique_indices=True)
    return out


def _max_history(rank: int, factor: int) -> int:
    return max(int(rank), int(rank) * max(int(factor), 1))
