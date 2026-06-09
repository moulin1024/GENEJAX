"""Static Vlasov coefficient builders."""

from __future__ import annotations

from genejax_refactor.kinetic.types import KineticTermInputs
from genejax_refactor.math_ops.interpolation import weighted_gather_sum


def build_static_vlasov_field_coefficient(
    inputs: KineticTermInputs,
    field_name: str,
    *,
    indices_name: str = "field_interp_indices",
    weights_name: str = "field_interp_weights",
):
    """Interpolate one field onto the kinetic layout as a broadcastable coefficient."""

    field = required_field(inputs, field_name)
    indices = required_static_array(inputs, indices_name)
    weights = required_static_array(inputs, weights_name)
    coefficient = weighted_gather_sum(field, indices, weights, axis=-1)
    return expand_field_coefficient_for_distribution(coefficient, inputs.distribution)


def expand_field_coefficient_for_distribution(coefficient, distribution):
    """Expand a field coefficient so it can broadcast against a distribution."""

    if coefficient.ndim == distribution.ndim:
        return coefficient
    if distribution.ndim == 5 and coefficient.ndim == 2:
        return coefficient[:, None, :, None, None]
    if distribution.ndim == 6 and coefficient.ndim == 3:
        return coefficient[:, None, :, :, None, None]
    raise ValueError(
        "field coefficient must be broadcastable to distribution; "
        f"got coefficient rank {coefficient.ndim} and distribution rank {distribution.ndim}"
    )


def required_field(inputs: KineticTermInputs, name: str):
    """Return a required field input."""

    try:
        return inputs.fields[name]
    except KeyError as exc:
        raise ValueError(f"static Vlasov term requires fields[{name!r}]") from exc


def required_static_array(inputs: KineticTermInputs, name: str):
    """Return a required static array."""

    try:
        return inputs.static_arrays[name]
    except KeyError as exc:
        raise ValueError(f"static Vlasov term requires static_arrays[{name!r}]") from exc
