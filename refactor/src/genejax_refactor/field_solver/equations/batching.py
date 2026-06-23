"""Batching helpers for field-equation requests."""

from __future__ import annotations

from math import prod

import jax.numpy as jnp


def stack_requests(requests: tuple[object, ...]) -> dict[str, object]:
    """Stack same-equation requests along a new leading batch axis."""

    return {
        "coeffs": stack_values(tuple(request.coeffs for request in requests)),
        "rhs": jnp.stack([request.rhs for request in requests], axis=0),
        "diag": jnp.stack([request.diag for request in requests], axis=0),
        "level_operators": tuple(
            stack_level_entries(tuple(request.level_operators[level_index] for request in requests))
            for level_index in range(len(requests[0].level_operators))
        ),
    }


def stack_system_axis(first, second):
    """Stack two same-shaped batched systems along a leading system axis."""

    return jnp.stack([first, second], axis=0)


def stack_level_operator_system_axis(first_levels, second_levels):
    """Stack two GMG level-operator hierarchies along a leading system axis."""

    return tuple(
        {
            "coeffs": stack_system_axis(first["coeffs"], second["coeffs"]),
            "diag": stack_system_axis(first["diag"], second["diag"]),
        }
        for first, second in zip(first_levels, second_levels, strict=True)
    )


def flatten_batch(value, batch_shape: tuple[int, ...], *, key: str | None = None):
    """Flatten leading batch axes while preserving static operator entries."""

    if isinstance(value, dict):
        return {item_key: flatten_batch(item, batch_shape, key=item_key) for item_key, item in value.items()}
    if is_static_operator_key(key):
        return value
    return value.reshape((int(prod(batch_shape)),) + value.shape[len(batch_shape) :])


def unflatten_batch(value, batch_shape: tuple[int, ...]):
    """Restore leading batch axes flattened by :func:`flatten_batch`."""

    return value.reshape(tuple(batch_shape) + value.shape[1:])


def flatten_level_operator_batch(level_operators, batch_shape: tuple[int, ...]):
    """Flatten leading batch axes in all GMG level operators."""

    return tuple(
        {key: flatten_batch(value, batch_shape, key=key) for key, value in level.items()}
        for level in level_operators
    )


def batch_value(value, *, key: str | None = None):
    """Add one leading batch axis unless the value is a static operator."""

    if isinstance(value, dict):
        return {item_key: batch_value(item, key=item_key) for item_key, item in value.items()}
    if is_static_operator_key(key):
        return value
    return value[None, ...]


def batch_level_operators(level_operators: tuple[dict[str, object], ...]) -> tuple[dict[str, object], ...]:
    """Add one leading batch axis to all entries in a request hierarchy."""

    return tuple(
        {key: batch_value(value, key=key) for key, value in level.items()}
        for level in level_operators
    )


def stack_values(values: tuple[object, ...], *, key: str | None = None):
    """Stack nested request values while preserving static operator entries."""

    first = values[0]
    if isinstance(first, dict):
        return {item_key: stack_values(tuple(value[item_key] for value in values), key=item_key) for item_key in first}
    if is_static_operator_key(key):
        return first
    return jnp.stack(values, axis=0)


def stack_level_entries(levels: tuple[dict[str, object], ...]) -> dict[str, object]:
    """Stack one level of same-shaped GMG level entries."""

    return {key: stack_values(tuple(level[key] for level in levels), key=key) for key in levels[0]}


def is_static_operator_key(key: str | None) -> bool:
    """Return whether a nested coefficient key is static across request batches."""

    return key is not None and key.endswith("_base")
