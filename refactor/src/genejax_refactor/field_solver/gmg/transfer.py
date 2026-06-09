"""GMG restriction, prolongation, and boundary projection."""

from __future__ import annotations

import jax.numpy as jnp


def restrict_to_coarse_batched(fine_values, level: dict[str, object]):
    """Restrict batched full-level vectors with the hierarchy map."""

    if "restriction" in level:
        return csr_matvec_batched(level["restriction"], fine_values)
    coarse_n = int(level["coarse_n_points"])
    fine_to_coarse = level["fine_to_coarse"]
    weights = level["restriction_weights"].astype(fine_values.dtype)
    return jnp.zeros((fine_values.shape[0], coarse_n), dtype=fine_values.dtype).at[:, fine_to_coarse].add(
        fine_values * weights[None, :]
    )


def restrict_residual_to_coarse_batched(fine_values, level: dict[str, object], next_level: dict[str, object]):
    """Restrict full residuals while keeping coarse boundary rows at zero."""

    fine_inner = fine_values[:, level["inner0"]]
    if "restriction_inner" in level:
        coarse_inner = csr_matvec_batched(level["restriction_inner"], fine_inner)
    else:
        coarse_n_inner = int(next_level["inner0"].shape[0])
        fine0 = level["inner_restriction_fine0"]
        coarse0 = level["inner_restriction_coarse0"]
        weights = level["inner_restriction_weights"].astype(fine_values.dtype)
        coarse_inner = jnp.zeros((fine_values.shape[0], coarse_n_inner), dtype=fine_values.dtype).at[:, coarse0].add(
            fine_inner[:, fine0] * weights[None, :]
        )
    return jnp.zeros((fine_values.shape[0], int(next_level["n_points"])), dtype=fine_values.dtype).at[
        :,
        next_level["inner0"],
    ].set(coarse_inner, unique_indices=True)


def prolongate_to_fine_batched(coarse_values, level: dict[str, object]):
    """Piecewise-constant batched prolongation from coarse cells to fine points."""

    if "prolongation" in level:
        return csr_matvec_batched(level["prolongation"], coarse_values)
    return coarse_values[:, level["fine_to_coarse"]]


def project_boundary_correction_batched(values, level: dict[str, object], *, boundary_types=None):
    """Project coarse corrections onto fine boundary rows."""

    if int(level.get("n_boundary", 0)) == 0:
        return values
    boundary0 = level["boundary0"]
    if boundary_types is None:
        boundary_types = level["boundary_types"]
    upstream0 = level["boundary_upstream0"]
    upstream1 = level["boundary_upstream1"]
    has_upstream1 = level["boundary_has_upstream1"]
    upstream_value = jnp.where(
        has_upstream1[None, :],
        0.5 * (values[:, upstream0] + values[:, upstream1]),
        values[:, upstream0],
    )
    projected = jnp.where(boundary_types[None, :] == 2, upstream_value, jnp.zeros_like(upstream_value))
    return values.at[:, boundary0].set(projected, unique_indices=True)


def csr_matvec_batched(csr: dict[str, object], x):
    """Small JAX CSR matvec used by PARALLAX transfer operators."""

    values = csr["values"].astype(x.dtype)[None, :] * x[:, csr["indices"]]
    return jnp.zeros((x.shape[0], int(csr["n_rows"])), dtype=x.dtype).at[:, csr["row_ids"]].add(values)

