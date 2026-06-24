"""Generic Galerkin reconstruction primitives."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from .array_backend import np, to_scalar


Array = Any


@dataclass
class GalerkinMemory:
    """Small recycled field/source defect memory."""

    fields: list[Array] = field(default_factory=list)
    sources: list[Array] = field(default_factory=list)


def weighted_dot(left: Array, right: Array, weight: float = 1.0) -> float:
    return to_scalar(weight * np.dot(np.ravel(left), np.ravel(right)))


def weighted_norm(value: Array, weight: float = 1.0) -> float:
    return to_scalar(np.sqrt(max(weighted_dot(value, value, weight), 0.0)))


def centered(value: Array) -> Array:
    return np.asarray(value, dtype=float) - to_scalar(np.mean(value))


def reconstruct(basis: Sequence[Array], coeffs: Array, shape_like: Array) -> Array:
    result = np.zeros_like(shape_like)
    for coeff, vector in zip(coeffs, basis):
        result = result + coeff * vector
    return result


def regularized_solve(matrix: Array, rhs: Array, ridge: float) -> Array:
    scale = max(to_scalar(np.max(np.abs(np.diag(matrix)))), 1.0)
    system = matrix + ridge * scale * np.eye(matrix.shape[0])
    return np.linalg.solve(system, rhs)


def orthonormalize(vectors: Sequence[Array],
                   weight: float = 1.0,
                   tolerance: float = 1.0e-12) -> Array | None:
    basis: list[Array] = []
    for vector_in in vectors:
        vector = np.array(vector_in, dtype=float)
        for previous in basis:
            vector = vector - weighted_dot(vector, previous, weight) * previous
        norm = weighted_norm(vector, weight)
        if norm > tolerance:
            basis.append(vector / norm)
    if not basis:
        return None
    return np.column_stack(basis)


def projected_operator_response(
    basis: Array,
    rhs: Array,
    operator_apply: Callable[[Array], Array],
    weight: float = 1.0,
    ridge: float = 0.0,
) -> Array:
    """Solve a projected operator equation in a supplied field subspace."""
    rank = basis.shape[1]
    projected_operator = np.empty((rank, rank), dtype=float)
    projected_rhs = np.empty(rank, dtype=float)
    applied_basis = [operator_apply(basis[:, j]) for j in range(rank)]
    for i in range(rank):
        projected_rhs[i] = weighted_dot(basis[:, i], rhs, weight)
        for j in range(rank):
            projected_operator[i, j] = weighted_dot(
                basis[:, i], applied_basis[j], weight)
    coeffs = regularized_solve(projected_operator, projected_rhs, ridge)
    return basis @ coeffs


def residual_minimizing_correction(
    basis: Array,
    predicted_field: Array,
    rhs: Array,
    operator_apply: Callable[[Array], Array],
    weight: float = 1.0,
    ridge: float = 0.0,
) -> Array:
    """Minimize the field-equation residual in a supplied field subspace.

    Given a field equation ``L field = rhs`` and a predicted field, compute

        argmin_delta || rhs - L(predicted_field + delta) ||,
        delta in span(basis).

    This is the default Galerkin corrector used by the current prototypes.  It
    applies the field operator to recycled basis vectors but does not apply an
    inverse field solve.
    """
    rank = basis.shape[1]
    residual = np.ravel(rhs - operator_apply(predicted_field))
    applied = [np.ravel(operator_apply(basis[:, j])) for j in range(rank)]
    lhs = np.sqrt(weight) * np.column_stack(applied)
    weighted_rhs = np.sqrt(weight) * residual
    if ridge > 0.0:
        scale = max(to_scalar(np.linalg.norm(lhs, ord=2)), 1.0)
        regularization = np.sqrt(ridge) * scale * np.eye(rank)
        lhs = np.vstack([lhs, regularization])
        weighted_rhs = np.concatenate([weighted_rhs, np.zeros(rank)])
    coeffs, *_ = np.linalg.lstsq(lhs, weighted_rhs, rcond=None)
    return basis @ coeffs


def source_projection_residual(sources: Sequence[Array],
                               delta_source: Array,
                               weight: float = 1.0,
                               ridge: float = 0.0,
                               source_floor: float = 1.0e-14) -> float:
    size = len(sources)
    query = centered(delta_source)
    norm = weighted_norm(query, weight)
    if size == 0 or norm <= source_floor:
        return 1.0

    gram = np.empty((size, size), dtype=float)
    rhs = np.empty(size, dtype=float)
    for i, source_i in enumerate(sources):
        rhs[i] = weighted_dot(source_i, query, weight)
        for j, source_j in enumerate(sources):
            gram[i, j] = weighted_dot(source_i, source_j, weight)
    coeffs = regularized_solve(gram, rhs, ridge)
    residual = query - reconstruct(sources, coeffs, query)
    return min(weighted_norm(residual, weight) / norm, 1.0)


def least_squares_field_response(fields: Sequence[Array],
                                 sources: Sequence[Array],
                                 delta_source: Array,
                                 weight: float = 1.0,
                                 ridge: float = 0.0) -> Array:
    size = len(fields)
    if size == 0:
        return np.zeros_like(delta_source)

    query = np.asarray(delta_source, dtype=float)
    matrix = np.empty((size, size), dtype=float)
    rhs = np.empty(size, dtype=float)
    for i, field_vector in enumerate(fields):
        rhs[i] = weighted_dot(field_vector, query, weight)
        for j, source_vector in enumerate(sources):
            matrix[i, j] = weighted_dot(field_vector, source_vector, weight)
    coeffs = regularized_solve(matrix, rhs, ridge)
    return reconstruct(fields, coeffs, query)


def append_memory_pair(memory: GalerkinMemory,
                       field_defect: Array,
                       source_defect: Array,
                       weight: float = 1.0,
                       tolerance: float = 1.0e-12,
                       max_rank: int = 4,
                       center_vectors: bool = True) -> None:
    field_vector = centered(field_defect) if center_vectors else np.array(
        field_defect, dtype=float)
    source_vector = centered(source_defect) if center_vectors else np.array(
        source_defect, dtype=float)
    if weighted_norm(field_vector, weight) <= tolerance:
        return
    memory.fields.append(field_vector)
    memory.sources.append(source_vector)
    if len(memory.fields) > max_rank:
        del memory.fields[0]
        del memory.sources[0]
