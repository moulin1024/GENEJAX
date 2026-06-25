#!/usr/bin/env python3
"""Operator-residual response and recovery primitives."""

from __future__ import annotations

from ... import galerkin
from ...array_backend import to_scalar
from ...history import lagrange_predict
from .types import *  # noqa: F401,F403
from ...mms.vlasov_maxwell.problem import *  # noqa: F401,F403

def elliptic_diagonal_response(grid: Grid,
                               diffusion: Array,
                               reaction: Array,
                               rhs: Array) -> Array:
    right = 0.5 * (diffusion + np.roll(diffusion, -1))
    left = 0.5 * (diffusion + np.roll(diffusion, 1))
    diagonal = (right + left) / (grid.dx * grid.dx) + reaction
    rhs_local = rhs if to_scalar(np.max(np.abs(reaction))) > 0.0 else rhs - np.mean(rhs)
    return rhs_local / np.maximum(diagonal, 1.0e-14)


def spatial_response_basis(grid: Grid, rank: int) -> Array:
    if rank <= 0:
        raise ValueError("spatial response rank must be positive")

    vectors: list[Array] = []
    max_mode = max(1, rank)
    for mode in range(1, max_mode + 1):
        angle = mode * grid.x
        for candidate in (np.cos(angle), np.sin(angle)):
            vector = np.array(candidate, dtype=float)
            for previous in vectors:
                vector = vector - grid.dx * to_scalar(np.dot(vector, previous)) * previous
            norm = math.sqrt(max(grid.dx * to_scalar(np.dot(vector, vector)), 0.0))
            if norm > 1.0e-14:
                vectors.append(vector / norm)
            if len(vectors) >= rank:
                return np.column_stack(vectors)
    raise ValueError("failed to build spatial response basis")


def elliptic_galerkin_response(grid: Grid,
                               diffusion: Array,
                               reaction: Array,
                               rhs: Array,
                               basis: Array,
                               ridge: float) -> Array:
    operator = variable_diffusion_matrix(grid, diffusion) + np.diag(reaction)
    rhs_local = rhs if to_scalar(np.max(np.abs(reaction))) > 0.0 else rhs - np.mean(rhs)
    return galerkin.projected_operator_response(
        basis,
        rhs_local,
        lambda vector: operator @ vector,
        weight=grid.dx,
        ridge=ridge,
    )


def orthonormal_field_basis(grid: Grid,
                            response_basis: ResponseBasis,
                            tolerance: float) -> Array | None:
    return galerkin.orthonormalize(response_basis.fields,
                                   weight=grid.dx,
                                   tolerance=tolerance)


def gram_pod_field_basis(grid: Grid,
                         fields: list[Array],
                         rank: int,
                         tolerance: float,
                         weights: Array | None = None) -> Array | None:
    """Return a field POD basis from a tiny memory using only Gram products."""
    if not fields or rank <= 0:
        return None
    size = len(fields)
    if weights is None:
        weights = np.ones(size, dtype=float)
    else:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (size,):
            raise ValueError("POD weights must match the memory size")
    weights = np.maximum(weights, 0.0)
    if to_scalar(np.sum(weights)) <= 0.0:
        return None

    scaled_fields = [
        math.sqrt(to_scalar(weights[index]))
        * (np.asarray(fields[index], dtype=float) - np.mean(fields[index]))
        for index in range(size)
    ]
    gram = np.empty((size, size), dtype=float)
    for i, left in enumerate(scaled_fields):
        for j in range(i, size):
            value = weighted_dot(grid, left, scaled_fields[j])
            gram[i, j] = value
            gram[j, i] = value

    try:
        eigenvalues, eigenvectors = np.linalg.eigh(gram)
    except np.linalg.LinAlgError:
        return None
    order = np.argsort(eigenvalues)[::-1]
    vectors: list[Array] = []
    for index in order:
        eigenvalue = to_scalar(eigenvalues[index])
        if len(vectors) >= rank:
            break
        if eigenvalue <= tolerance * tolerance:
            continue
        coeffs = eigenvectors[:, index] / math.sqrt(eigenvalue)
        vector = np.zeros_like(scaled_fields[0])
        for coeff, field_vector in zip(coeffs, scaled_fields):
            vector = vector + coeff * field_vector
        for previous in vectors:
            vector = vector - weighted_dot(grid, vector, previous) * previous
        norm = weighted_norm(grid, vector)
        if norm > tolerance:
            vectors.append(vector / norm)
    if not vectors:
        return None
    return np.column_stack(vectors)


def attention_selected_field_basis(grid: Grid,
                                   response_basis: ResponseBasis,
                                   residual: Array,
                                   diffusion: Array,
                                   reaction: Array,
                                   source_pred: Array,
                                   config: RunConfig) -> Array | None:
    """Select a recycled field basis using attention-style source matching.

    This keeps the Galerkin residual solve unchanged.  Attention only chooses
    which memory slots form the trial/test field subspace.
    """
    size = len(response_basis.fields)
    if size == 0:
        return None

    query = residual - np.mean(residual)
    query_norm = weighted_norm(grid, query)
    if query_norm <= config.gate_source_floor:
        return orthonormal_field_basis(grid,
                                       response_basis,
                                       config.subspace_tolerance)

    temperature = max(config.attention_temperature, 1.0e-12)
    scores = np.empty(size, dtype=float)
    for index, source_vector in enumerate(response_basis.sources):
        source_norm = weighted_norm(grid, source_vector)
        if source_norm <= config.gate_source_floor:
            similarity = -1.0
        else:
            similarity = weighted_dot(grid, query, source_vector) / (
                query_norm * source_norm)
        age = size - 1 - index
        scores[index] = similarity / temperature - config.attention_recency * age

    count = min(config.subspace_rank, size)
    if config.attention_select == "topk":
        selected = np.argsort(scores)[-count:]
    elif config.attention_select in ("diverse", "anchor-diverse"):
        selected_list: list[int] = []
        vectors: list[Array] = []
        if config.attention_select == "anchor-diverse":
            selected_list.append(size - 1)
            anchor = np.array(response_basis.fields[-1], dtype=float)
            anchor = anchor - np.mean(anchor)
            anchor_norm = weighted_norm(grid, anchor)
            if anchor_norm > config.subspace_tolerance:
                vectors.append(anchor / anchor_norm)
        for index in np.argsort(scores)[::-1]:
            if int(index) in selected_list:
                continue
            candidate = np.array(response_basis.fields[index], dtype=float)
            candidate = candidate - np.mean(candidate)
            for previous in vectors:
                candidate = candidate - weighted_dot(
                    grid, candidate, previous) * previous
            norm = weighted_norm(grid, candidate)
            if norm <= config.subspace_tolerance:
                continue
            selected_list.append(int(index))
            vectors.append(candidate / norm)
            if len(selected_list) >= count:
                break
        if len(selected_list) < count:
            for index in np.argsort(scores)[::-1]:
                if int(index) not in selected_list:
                    selected_list.append(int(index))
                if len(selected_list) >= count:
                    break
        selected = np.asarray(selected_list, dtype=int)
    elif config.attention_select == "operator-greedy":
        residual_target = residual
        if to_scalar(np.max(np.abs(reaction))) <= 0.0:
            residual_target = residual_target - np.mean(residual_target)
        selected_list = []
        basis_vectors: list[Array] = []
        remaining = set(range(size))
        for _ in range(count):
            best_index = None
            best_score = -float("inf")
            for index in remaining:
                candidate = np.array(response_basis.fields[index], dtype=float)
                candidate = candidate - np.mean(candidate)
                for previous in basis_vectors:
                    candidate = candidate - weighted_dot(
                        grid, candidate, previous) * previous
                norm = weighted_norm(grid, candidate)
                if norm <= config.subspace_tolerance:
                    continue
                candidate = candidate / norm
                image = elliptic_apply(grid, diffusion, reaction, candidate)
                denom = max(weighted_norm(grid, image), config.gate_source_floor)
                score = abs(weighted_dot(grid, image, residual_target)) / denom
                if score > best_score:
                    best_score = score
                    best_index = int(index)
                    best_vector = candidate
            if best_index is None:
                break
            selected_list.append(best_index)
            basis_vectors.append(best_vector)
            remaining.remove(best_index)
        if not selected_list:
            return None
        selected = np.asarray(selected_list, dtype=int)
    elif config.attention_select == "multihead":
        # Recency head keeps the local time tangent space.  One operator head
        # can replace the oldest recent direction by a better residual match.
        recent_count = max(count - 1, 1)
        selected_list = list(range(max(0, size - recent_count), size))
        residual_target = residual
        if to_scalar(np.max(np.abs(reaction))) <= 0.0:
            residual_target = residual_target - np.mean(residual_target)

        best_index = None
        best_score = -float("inf")
        for index in range(size):
            if index in selected_list:
                continue
            candidate = np.array(response_basis.fields[index], dtype=float)
            candidate = candidate - np.mean(candidate)
            for selected_index in selected_list:
                selected_vector = np.array(
                    response_basis.fields[selected_index], dtype=float)
                selected_vector = selected_vector - np.mean(selected_vector)
                selected_norm = weighted_norm(grid, selected_vector)
                if selected_norm > config.subspace_tolerance:
                    selected_vector = selected_vector / selected_norm
                    candidate = candidate - weighted_dot(
                        grid, candidate, selected_vector) * selected_vector
            norm = weighted_norm(grid, candidate)
            if norm <= config.subspace_tolerance:
                continue
            candidate = candidate / norm
            image = elliptic_apply(grid, diffusion, reaction, candidate)
            denom = max(weighted_norm(grid, image), config.gate_source_floor)
            score = abs(weighted_dot(grid, image, residual_target)) / denom
            if score > best_score:
                best_score = score
                best_index = int(index)
        if best_index is not None and len(selected_list) < count:
            selected_list.insert(0, best_index)
        while len(selected_list) < count:
            for index in range(size - 1, -1, -1):
                if index not in selected_list:
                    selected_list.insert(0, index)
                    break
            else:
                break
        selected = np.asarray(selected_list[-count:], dtype=int)
    elif config.attention_select == "multihead-pod":
        score_shift = scores - to_scalar(np.max(scores))
        weights = np.exp(score_shift)
        weight_sum = max(to_scalar(np.sum(weights)), 1.0e-300)
        weights = weights / weight_sum
        # Keep a small recency floor so soft attention cannot collapse to a
        # single historical slot.
        weights = 0.5 * weights + 0.5 / size
        return gram_pod_field_basis(grid,
                                    response_basis.fields,
                                    count,
                                    config.subspace_tolerance,
                                    weights)
    elif config.attention_select == "pod":
        return gram_pod_field_basis(grid,
                                    response_basis.fields,
                                    count,
                                    config.subspace_tolerance)
    else:
        raise ValueError(f"unknown attention selection mode: {config.attention_select}")
    selected = np.sort(selected)
    selected_basis = ResponseBasis(
        fields=[response_basis.fields[index] for index in selected],
        sources=[response_basis.sources[index] for index in selected],
    )
    return orthonormal_field_basis(grid,
                                   selected_basis,
                                   config.subspace_tolerance)


def attention_slot_scores(grid: Grid,
                          response_basis: ResponseBasis,
                          residual: Array,
                          config: RunConfig) -> Array:
    size = len(response_basis.fields)
    query = residual - np.mean(residual)
    query_norm = weighted_norm(grid, query)
    scores = np.full(size, -1.0e6, dtype=float)
    if query_norm <= config.gate_source_floor:
        return scores
    temperature = max(config.attention_temperature, 1.0e-12)
    for index, source_vector in enumerate(response_basis.sources):
        source_norm = weighted_norm(grid, source_vector)
        if source_norm <= config.gate_source_floor:
            similarity = -1.0
        else:
            similarity = weighted_dot(grid, query, source_vector) / (
                query_norm * source_norm)
        age = size - 1 - index
        scores[index] = similarity / temperature - config.attention_recency * age
    return scores


def attention_prior_galerkin_response(grid: Grid,
                                      diffusion: Array,
                                      reaction: Array,
                                      residual: Array,
                                      response_basis: ResponseBasis,
                                      config: RunConfig) -> Array:
    """Galerkin correction with an attention-derived memory reliability prior.

    Unlike attention_selected_field_basis(), this does not only choose a trial
    space.  The attention weights enter the reduced operator as a diagonal
    regularizer, penalizing memory slots whose source fingerprint is unreliable
    for the current residual query.
    """
    size = len(response_basis.fields)
    if size == 0:
        return np.zeros_like(residual)
    scores = attention_slot_scores(grid, response_basis, residual, config)
    count = min(config.subspace_rank, size)
    selected = np.sort(np.argsort(scores)[-count:])

    vectors: list[Array] = []
    selected_scores: list[float] = []
    for index in selected:
        vector = np.array(response_basis.fields[int(index)], dtype=float)
        vector = vector - np.mean(vector)
        norm = weighted_norm(grid, vector)
        if norm <= config.subspace_tolerance:
            continue
        vectors.append(vector / norm)
        selected_scores.append(to_scalar(scores[int(index)]))
    if not vectors:
        return np.zeros_like(residual)

    basis = np.column_stack(vectors)
    operator = variable_diffusion_matrix(grid, diffusion) + np.diag(reaction)
    rhs_local = residual if to_scalar(np.max(np.abs(reaction))) > 0.0 else residual - np.mean(residual)
    projected_operator = grid.dx * basis.T @ (operator @ basis)
    projected_rhs = grid.dx * basis.T @ rhs_local
    scale = max(to_scalar(np.max(np.abs(np.diag(projected_operator)))), 1.0)
    projected_operator = (
        projected_operator
        + config.subspace_ridge * scale * np.eye(projected_operator.shape[0])
    )

    prior_lambda = max(config.attention_prior_lambda, 0.0)
    if prior_lambda > 0.0:
        local_scores = np.asarray(selected_scores, dtype=float)
        local_scores = local_scores - to_scalar(np.max(local_scores))
        weights = np.exp(local_scores)
        weights = weights / max(to_scalar(np.sum(weights)), 1.0e-300)
        penalty = 1.0 / (weights + 1.0e-3)
        penalty = penalty / max(to_scalar(np.mean(penalty)), 1.0e-300)
        projected_operator = (
            projected_operator
            + prior_lambda * scale * np.diag(penalty)
        )

    try:
        coeffs = np.linalg.solve(projected_operator, projected_rhs)
    except np.linalg.LinAlgError:
        coeffs = np.linalg.lstsq(projected_operator,
                                 projected_rhs,
                                 rcond=None)[0]
    return config.subspace_theta * (basis @ coeffs)


def merge_response_bases(*bases: ResponseBasis) -> ResponseBasis:
    fields: list[Array] = []
    sources: list[Array] = []
    for basis in bases:
        fields.extend(basis.fields)
        sources.extend(basis.sources)
    return ResponseBasis(fields=fields, sources=sources)


def crossfield_attention_galerkin_response(grid: Grid,
                                           diffusion: Array,
                                           reaction: Array,
                                           residual: Array,
                                           source_pred: Array,
                                           bases: tuple[ResponseBasis, ...],
                                           config: RunConfig) -> Array:
    merged = merge_response_bases(*bases)
    return attention_galerkin_response(grid,
                                       diffusion,
                                       reaction,
                                       residual,
                                       source_pred,
                                       merged,
                                       config)


def recycled_galerkin_response(grid: Grid,
                               diffusion: Array,
                               reaction: Array,
                               residual: Array,
                               response_basis: ResponseBasis,
                               config: RunConfig) -> Array:
    basis = orthonormal_field_basis(grid,
                                    response_basis,
                                    config.subspace_tolerance)
    if basis is None:
        return np.zeros_like(residual)
    return config.subspace_theta * elliptic_galerkin_response(grid,
                                                              diffusion,
                                                              reaction,
                                                              residual,
                                                              basis,
                                                              config.subspace_ridge)


def attention_galerkin_response(grid: Grid,
                                diffusion: Array,
                                reaction: Array,
                                residual: Array,
                                source_pred: Array,
                                response_basis: ResponseBasis,
                                config: RunConfig) -> Array:
    basis = attention_selected_field_basis(grid,
                                           response_basis,
                                           residual,
                                           diffusion,
                                           reaction,
                                           source_pred,
                                           config)
    if basis is None:
        return np.zeros_like(residual)
    return config.subspace_theta * elliptic_galerkin_response(grid,
                                                              diffusion,
                                                              reaction,
                                                              residual,
                                                              basis,
                                                              config.subspace_ridge)




def ramp_gate(value: float, lower: float, upper: float) -> float:
    if upper <= lower:
        return 1.0 if value >= upper else 0.0
    scaled = min(max((value - lower) / (upper - lower), 0.0), 1.0)
    return scaled * scaled * (3.0 - 2.0 * scaled)


def source_subspace_residual(grid: Grid,
                             basis: ResponseBasis,
                             delta_source: Array,
                             config: RunConfig) -> float:
    return galerkin.source_projection_residual(
        basis.sources,
        delta_source,
        weight=grid.dx,
        ridge=config.subspace_ridge,
        source_floor=config.gate_source_floor,
    )


def source_defect_eta(grid: Grid,
                      delta_source: Array,
                      source_pred: Array,
                      config: RunConfig) -> float:
    delta_centered = delta_source - np.mean(delta_source)
    pred_centered = source_pred - np.mean(source_pred)
    delta_norm = weighted_norm(grid, delta_centered)
    pred_norm = max(weighted_norm(grid, pred_centered),
                    config.gate_source_floor)
    return delta_norm / pred_norm


def feedback_theta(grid: Grid,
                   basis: ResponseBasis,
                   delta_source: Array,
                   source_pred: Array,
                   config: RunConfig,
                   attention_confidence: float | None = None) -> float:
    if config.theta_mode == "fixed":
        return config.subspace_theta
    if config.theta_mode != "gated":
        raise ValueError(f"unknown theta mode: {config.theta_mode}")

    eta = source_defect_eta(grid, delta_source, source_pred, config)
    strength_gate = ramp_gate(eta, config.gate_eta_off, config.gate_eta_on)

    if attention_confidence is None:
        residual = source_subspace_residual(grid, basis, delta_source, config)
        reliability_gate = 1.0 - ramp_gate(residual,
                                           config.gate_residual_good,
                                           config.gate_residual_bad)
    else:
        reliability_gate = min(max(attention_confidence, 0.0), 1.0)
    return config.subspace_theta * strength_gate * reliability_gate


def local_feedback_alpha(grid: Grid,
                         delta_source: Array,
                         source_pred: Array,
                         config: RunConfig) -> float:
    if config.theta_mode == "fixed":
        return config.local_ohm_alpha
    if config.theta_mode != "gated":
        raise ValueError(f"unknown theta mode: {config.theta_mode}")

    eta = source_defect_eta(grid, delta_source, source_pred, config)
    return config.local_ohm_alpha * ramp_gate(eta,
                                              config.gate_ohm_eta_off,
                                              config.gate_ohm_eta_on)


def stage_full_solve_signal(grid: Grid,
                            basis: ResponseBasis,
                            delta_source: Array,
                            source_pred: Array,
                            config: RunConfig) -> bool:
    if config.fallback_mode == "off":
        return False
    if config.fallback_mode != "defect":
        raise ValueError(f"unknown fallback mode: {config.fallback_mode}")

    eta = source_defect_eta(grid, delta_source, source_pred, config)
    if eta >= config.fallback_eta:
        return True
    if eta < config.gate_eta_on:
        return False

    residual = source_subspace_residual(grid, basis, delta_source, config)
    return residual >= config.fallback_residual


def local_full_solve_signal(grid: Grid,
                            delta_source: Array,
                            source_pred: Array,
                            config: RunConfig) -> bool:
    if config.fallback_mode == "off":
        return False
    if config.fallback_mode != "defect":
        raise ValueError(f"unknown fallback mode: {config.fallback_mode}")

    eta = source_defect_eta(grid, delta_source, source_pred, config)
    return eta >= config.fallback_ohm_eta


def least_squares_response_apply(grid: Grid,
                                 basis: ResponseBasis,
                                 delta_source: Array,
                                 source_pred: Array,
                                 config: RunConfig) -> Array:
    correction = galerkin.least_squares_field_response(
        basis.fields,
        basis.sources,
        delta_source,
        weight=grid.dx,
        ridge=config.subspace_ridge,
    )
    return feedback_theta(grid, basis, delta_source, source_pred,
                          config) * correction


def attention_response_apply(grid: Grid,
                             basis: ResponseBasis,
                             delta_source: Array,
                             source_pred: Array,
                             config: RunConfig) -> Array:
    size = len(basis.fields)
    if size == 0:
        return np.zeros_like(delta_source)

    query = delta_source - np.mean(delta_source)
    query_norm = weighted_norm(grid, query)
    if query_norm <= config.gate_source_floor:
        return np.zeros_like(delta_source)

    scores = np.empty(size, dtype=float)
    projection_coeffs = np.zeros(size, dtype=float)
    temperature = max(config.attention_temperature, 1.0e-12)
    for index, source_vector in enumerate(basis.sources):
        source_norm = weighted_norm(grid, source_vector)
        if source_norm <= config.gate_source_floor:
            similarity = -1.0
        else:
            projection = weighted_dot(grid, query, source_vector) / (
                source_norm * source_norm)
            projection_coeffs[index] = projection
            similarity = projection * source_norm / query_norm
        age = size - 1 - index
        scores[index] = similarity / temperature - config.attention_recency * age

    scores = scores - to_scalar(np.max(scores))
    weights = np.exp(scores)
    weights = weights / max(to_scalar(np.sum(weights)), 1.0e-300)

    correction = np.zeros_like(delta_source)
    for weight, projection, field_vector in zip(weights,
                                                projection_coeffs,
                                                basis.fields):
        correction = correction + weight * projection * field_vector

    if size == 1:
        confidence = 1.0
    else:
        entropy = -to_scalar(np.sum(weights * np.log(np.maximum(weights, 1.0e-300))))
        confidence = 1.0 - entropy / math.log(size)
    theta = feedback_theta(grid,
                           basis,
                           delta_source,
                           source_pred,
                           config,
                           attention_confidence=confidence)
    return theta * correction


def recycled_response_apply(grid: Grid,
                            basis: ResponseBasis,
                            delta_source: Array,
                            source_pred: Array,
                            config: RunConfig) -> Array:
    if config.response_mode == "least-squares":
        return least_squares_response_apply(grid,
                                            basis,
                                            delta_source,
                                            source_pred,
                                            config)
    if config.response_mode == "attention":
        return attention_response_apply(grid,
                                        basis,
                                        delta_source,
                                        source_pred,
                                        config)
    raise ValueError(f"unknown response mode: {config.response_mode}")


def append_response_pair(grid: Grid,
                         basis: ResponseBasis,
                         field_defect: Array,
                         source_defect: Array,
                         config: RunConfig) -> None:
    memory_rank = max(config.subspace_rank, config.attention_memory_rank)
    memory = galerkin.GalerkinMemory(basis.fields, basis.sources)
    galerkin.append_memory_pair(
        memory,
        field_defect,
        source_defect,
        weight=grid.dx,
        tolerance=config.subspace_tolerance,
        max_rank=memory_rank,
    )


def append_recovery_pair(grid: Grid,
                         memory: RecoveryMemory,
                         time: float,
                         field_defect: Array,
                         source_defect: Array,
                         config: RunConfig) -> None:
    field_vector = np.array(field_defect, copy=True)
    source_vector = source_defect - np.mean(source_defect)
    norm = weighted_norm(grid, field_vector)
    if norm <= config.subspace_tolerance:
        return

    memory.times.append(float(time))
    memory.fields.append(field_vector)
    memory.sources.append(source_vector)
    if len(memory.fields) > config.recovery_rank:
        del memory.times[0]
        del memory.fields[0]
        del memory.sources[0]


def limit_recovery(grid: Grid,
                   recovery: Array,
                   base_correction: Array,
                   field_pred: Array,
                   config: RunConfig) -> Array:
    recovery_norm = weighted_norm(grid, recovery)
    if recovery_norm <= config.gate_source_floor:
        return recovery

    base_norm = weighted_norm(grid, base_correction)
    field_scale = max(weighted_norm(grid, field_pred), 1.0)
    limit = (config.recovery_limiter * base_norm
             + config.recovery_floor * field_scale)
    if limit <= 0.0 or recovery_norm <= limit:
        return recovery
    return recovery * (limit / recovery_norm)


def recovery_strength(grid: Grid,
                      delta_source: Array,
                      source_pred: Array,
                      config: RunConfig,
                      confidence: float = 1.0) -> float:
    eta = source_defect_eta(grid, delta_source, source_pred, config)
    gate = ramp_gate(eta, config.recovery_eta_off, config.recovery_eta_on)
    return config.recovery_theta * gate * min(max(confidence, 0.0), 1.0)


def combined_force_recovery_source(
    grid: Grid,
    deltas: tuple[Array, Array, Array],
    preds: tuple[Array, Array, Array],
    config: RunConfig,
) -> tuple[Array, Array]:
    combined_delta = np.zeros_like(deltas[0])
    combined_pred = np.zeros_like(preds[0])
    for delta, pred in zip(deltas, preds):
        pred_centered = pred - np.mean(pred)
        scale = max(weighted_norm(grid, pred_centered),
                    config.gate_source_floor)
        combined_delta = combined_delta + (delta - np.mean(delta)) / scale
        combined_pred = combined_pred + pred_centered / scale
    return combined_delta, combined_pred


def velocity_projection_basis(grid: Grid, rank: int) -> Array:
    if rank <= 0:
        raise ValueError("rhs projection rank must be positive")

    coordinate = grid.v / max(to_scalar(np.max(np.abs(grid.v))), 1.0)
    basis_vectors: list[Array] = []
    for degree in range(rank):
        candidate = np.array(coordinate ** degree, dtype=float)
        for previous in basis_vectors:
            candidate = candidate - grid.dv * to_scalar(np.dot(candidate, previous)) * previous
        norm = math.sqrt(max(grid.dv * to_scalar(np.dot(candidate, candidate)), 0.0))
        if norm <= 1.0e-14:
            raise ValueError("velocity projection basis became singular")
        basis_vectors.append(candidate / norm)
    return np.asarray(basis_vectors)


def project_rhs_to_velocity_basis(grid: Grid,
                                  rhs: Array,
                                  basis: Array) -> Array:
    return grid.dv * np.einsum("xv,lv->lx", rhs, basis)


def reconstruct_projected_rhs(coeffs: Array, basis: Array) -> Array:
    return np.einsum("lx,lv->xv", coeffs, basis)


def projected_rhs_dot(grid: Grid, left: Array, right: Array) -> float:
    return grid.dx * to_scalar(np.sum(left * right))


def projected_rhs_norm(grid: Grid, value: Array) -> float:
    return math.sqrt(max(projected_rhs_dot(grid, value, value), 0.0))


def append_projected_rhs_recovery_pair(grid: Grid,
                                       memory: ProjectedRhsMemory,
                                       time: float,
                                       rhs_defect: Array,
                                       source_defect: Array,
                                       basis: Array,
                                       config: RunConfig) -> None:
    coeffs = project_rhs_to_velocity_basis(grid, rhs_defect, basis)
    source_vector = source_defect - np.mean(source_defect)
    norm = projected_rhs_norm(grid, coeffs)
    if norm <= config.subspace_tolerance:
        return

    memory.times.append(float(time))
    memory.coeffs.append(coeffs)
    memory.sources.append(source_vector)
    if len(memory.coeffs) > config.recovery_rank:
        del memory.times[0]
        del memory.coeffs[0]
        del memory.sources[0]


def limit_projected_rhs_recovery(grid: Grid,
                                 recovery_coeffs: Array,
                                 base_rhs: Array,
                                 basis: Array,
                                 config: RunConfig) -> Array:
    recovery_norm = projected_rhs_norm(grid, recovery_coeffs)
    if recovery_norm <= config.gate_source_floor:
        return recovery_coeffs

    base_coeffs = project_rhs_to_velocity_basis(grid, base_rhs, basis)
    base_norm = projected_rhs_norm(grid, base_coeffs)
    limit = config.recovery_limiter * max(base_norm, config.recovery_floor)
    if limit <= 0.0 or recovery_norm <= limit:
        return recovery_coeffs
    return recovery_coeffs * (limit / recovery_norm)


def projected_rhs_recovery_apply(grid: Grid,
                                 memory: ProjectedRhsMemory,
                                 delta_source: Array,
                                 source_pred: Array,
                                 base_rhs: Array,
                                 basis: Array,
                                 config: RunConfig) -> Array:
    size = len(memory.coeffs)
    if size == 0:
        return np.zeros_like(base_rhs)

    query = delta_source - np.mean(delta_source)
    query_norm = weighted_norm(grid, query)
    if query_norm <= config.gate_source_floor:
        return np.zeros_like(base_rhs)

    scores = np.empty(size, dtype=float)
    projection_coeffs = np.zeros(size, dtype=float)
    temperature = max(config.recovery_temperature, 1.0e-12)
    for index, source_vector in enumerate(memory.sources):
        source_norm = weighted_norm(grid, source_vector)
        if source_norm <= config.gate_source_floor:
            similarity = -1.0
        else:
            projection = weighted_dot(grid, query, source_vector) / (
                source_norm * source_norm)
            projection_coeffs[index] = projection
            similarity = projection * source_norm / query_norm
        age = size - 1 - index
        scores[index] = similarity / temperature - config.recovery_recency * age

    scores = scores - to_scalar(np.max(scores))
    weights = np.exp(scores)
    weights = weights / max(to_scalar(np.sum(weights)), 1.0e-300)

    recovery_coeffs = np.zeros_like(memory.coeffs[0])
    for weight, projection, coeffs in zip(weights,
                                          projection_coeffs,
                                          memory.coeffs):
        recovery_coeffs = recovery_coeffs + weight * projection * coeffs

    if size == 1:
        confidence = 1.0
    else:
        entropy = -to_scalar(np.sum(weights * np.log(np.maximum(weights, 1.0e-300))))
        confidence = 1.0 - entropy / math.log(size)
    recovery_coeffs = recovery_strength(grid,
                                        delta_source,
                                        source_pred,
                                        config,
                                        confidence=confidence) * recovery_coeffs
    recovery_coeffs = limit_projected_rhs_recovery(grid,
                                                   recovery_coeffs,
                                                   base_rhs,
                                                   basis,
                                                   config)
    return reconstruct_projected_rhs(recovery_coeffs, basis)


def temporal_recovery_apply(grid: Grid,
                            memory: RecoveryMemory,
                            stage_time: float,
                            delta_source: Array,
                            source_pred: Array,
                            base_correction: Array,
                            field_pred: Array,
                            config: RunConfig) -> Array:
    if not memory.fields:
        return np.zeros_like(delta_source)

    order = min(PREDICTOR_ORDER[config.predictor], len(memory.fields) - 1)
    history = list(zip(memory.times, memory.fields))
    recovery = lagrange_predict(history, stage_time, order)
    recovery = recovery_strength(grid, delta_source, source_pred, config) * recovery
    return limit_recovery(grid, recovery, base_correction, field_pred, config)


def attention_recovery_apply(grid: Grid,
                             memory: RecoveryMemory,
                             delta_source: Array,
                             source_pred: Array,
                             base_correction: Array,
                             field_pred: Array,
                             config: RunConfig) -> Array:
    size = len(memory.fields)
    if size == 0:
        return np.zeros_like(delta_source)

    query = delta_source - np.mean(delta_source)
    query_norm = weighted_norm(grid, query)
    if query_norm <= config.gate_source_floor:
        return np.zeros_like(delta_source)

    scores = np.empty(size, dtype=float)
    projection_coeffs = np.zeros(size, dtype=float)
    temperature = max(config.recovery_temperature, 1.0e-12)
    for index, source_vector in enumerate(memory.sources):
        source_norm = weighted_norm(grid, source_vector)
        if source_norm <= config.gate_source_floor:
            similarity = -1.0
        else:
            projection = weighted_dot(grid, query, source_vector) / (
                source_norm * source_norm)
            projection_coeffs[index] = projection
            similarity = projection * source_norm / query_norm
        age = size - 1 - index
        scores[index] = similarity / temperature - config.recovery_recency * age

    scores = scores - to_scalar(np.max(scores))
    weights = np.exp(scores)
    weights = weights / max(to_scalar(np.sum(weights)), 1.0e-300)

    recovery = np.zeros_like(delta_source)
    for weight, projection, field_vector in zip(weights,
                                                projection_coeffs,
                                                memory.fields):
        recovery = recovery + weight * projection * field_vector

    if size == 1:
        confidence = 1.0
    else:
        entropy = -to_scalar(np.sum(weights * np.log(np.maximum(weights, 1.0e-300))))
        confidence = 1.0 - entropy / math.log(size)
    recovery = recovery_strength(grid,
                                 delta_source,
                                 source_pred,
                                 config,
                                 confidence=confidence) * recovery
    return limit_recovery(grid, recovery, base_correction, field_pred, config)


def subspace_recovery_apply(grid: Grid,
                            memory: RecoveryMemory,
                            delta_source: Array,
                            source_pred: Array,
                            base_correction: Array,
                            field_pred: Array,
                            config: RunConfig) -> Array:
    basis = ResponseBasis(fields=memory.fields, sources=memory.sources)
    recovery = config.recovery_theta * recycled_response_apply(
        grid, basis, delta_source, source_pred, config)
    return limit_recovery(grid, recovery, base_correction, field_pred, config)


def recovery_apply(grid: Grid,
                   memory: RecoveryMemory,
                   stage_time: float,
                   delta_source: Array,
                   source_pred: Array,
                   base_correction: Array,
                   field_pred: Array,
                   config: RunConfig) -> Array:
    if config.recovery_mode == "off":
        return np.zeros_like(delta_source)
    if config.recovery_mode == "force":
        return np.zeros_like(delta_source)
    if config.recovery_mode == "projected-rhs":
        return np.zeros_like(delta_source)
    if config.recovery_mode == "subspace":
        return subspace_recovery_apply(grid,
                                       memory,
                                       delta_source,
                                       source_pred,
                                       base_correction,
                                       field_pred,
                                       config)
    if config.recovery_mode == "temporal":
        return temporal_recovery_apply(grid,
                                       memory,
                                       stage_time,
                                       delta_source,
                                       source_pred,
                                       base_correction,
                                       field_pred,
                                       config)
    if config.recovery_mode == "defect-attention":
        return attention_recovery_apply(grid,
                                        memory,
                                        delta_source,
                                        source_pred,
                                        base_correction,
                                        field_pred,
                                        config)
    raise ValueError(f"unknown recovery mode: {config.recovery_mode}")


def initialize_response_basis_from_history(
    grid: Grid,
    histories: dict[str, list[tuple[float, Array]]],
    field_name: str,
    source_name: str,
    config: RunConfig,
) -> ResponseBasis:
    basis = ResponseBasis(fields=[], sources=[])
    field_history = histories[field_name]
    source_history = histories[source_name]
    for idx in range(1, len(field_history)):
        append_response_pair(grid,
                             basis,
                             field_history[idx][1] - field_history[idx - 1][1],
                             source_history[idx][1] - source_history[idx - 1][1],
                             config)
    return basis


def update_response_basis_from_endpoint(
    grid: Grid,
    histories: dict[str, list[tuple[float, Array]]],
    basis: ResponseBasis,
    time: float,
    endpoint_field: Array,
    endpoint_source: Array,
    field_name: str,
    source_name: str,
    order: int,
    config: RunConfig,
) -> None:
    if not histories[field_name]:
        return
    if config.subspace_update == "increment":
        field_pred = histories[field_name][-1][1]
        source_pred = histories[source_name][-1][1]
    elif config.subspace_update == "prediction-defect":
        local_order = min(order, len(histories[field_name]) - 1)
        if local_order < 0:
            return
        field_pred = lagrange_predict(histories[field_name], time, local_order)
        source_pred = lagrange_predict(histories[source_name], time, local_order)
    else:
        raise ValueError(f"unknown subspace update: {config.subspace_update}")
    append_response_pair(grid,
                         basis,
                         endpoint_field - field_pred,
                         endpoint_source - source_pred,
                         config)
