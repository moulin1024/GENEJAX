"""Small, independently callable stages of the GENEX static RHS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from vlasov.timestep.static_rhs import (
    _arakawa,
    _arakawa_from_points,
    _compute_mapping,
    _derivative_weights,
    _first_rz_distribution_at_points,
    _neighbor,
    apply_mapping_to_planes,
    apply_mapping_to_scalar_planes,
)


@dataclass(frozen=True)
class StaticRhsStageInputs:
    """State slices shared by static-RHS profiling stages."""

    distribution: jax.Array
    phi: jax.Array
    apar: jax.Array
    bpar: jax.Array
    active_distribution: jax.Array
    active_phi: jax.Array
    active_apar: jax.Array
    active_bpar: jax.Array
    compute_rows: jax.Array


def active_runtime_arrays(state: Any, context: Any) -> StaticRhsStageInputs:
    """Gather the active-point arrays used by the field-line stages."""

    distribution = state.distribution
    phi = state.electrostatic_potential
    apar = state.parallel_vector_potential
    bpar = state.parallel_magnetic_perturbation
    active_points = context.active_points
    active_to_row = jnp.full((distribution.shape[2],), -1, dtype=jnp.int32).at[active_points].set(
        jnp.arange(active_points.size, dtype=jnp.int32)
    )
    return StaticRhsStageInputs(
        distribution=distribution,
        phi=phi,
        apar=apar,
        bpar=bpar,
        active_distribution=jnp.take(distribution, active_points, axis=2),
        active_phi=jnp.take(phi, active_points, axis=1),
        active_apar=jnp.take(apar, active_points, axis=1),
        active_bpar=jnp.take(bpar, active_points, axis=1),
        compute_rows=active_to_row[context.compute_points],
    )


def compute_fieldline_derivative_weights(context: Any, *, hyp_y: float = 0.0) -> tuple[jax.Array, jax.Array]:
    """Return first- and fourth-derivative nonuniform field-line weights."""

    lengths = jnp.stack(
        (
            -context.fieldline_length_negative2,
            -context.fieldline_length_negative1,
            jnp.zeros_like(context.fieldline_length_positive1),
            context.fieldline_length_positive1,
            context.fieldline_length_positive2,
        ),
        axis=1,
    )
    return _derivative_weights(lengths, 1), float(hyp_y) * _derivative_weights(lengths, 4)


def compute_fieldline_distribution_plane(
    inputs: StaticRhsStageInputs,
    context: Any,
    *,
    shift: int,
    mapping_name: str,
) -> jax.Array:
    """Map one shifted distribution plane along the field line."""

    short_name = mapping_name.removeprefix("mapping_")
    mapping = _compute_mapping(context, short_name)
    return apply_mapping_to_planes(jnp.roll(inputs.active_distribution, shift=shift, axis=1), mapping)


def compute_fieldline_scalar_plane(
    values: jax.Array,
    context: Any,
    *,
    shift: int,
    mapping_name: str,
) -> jax.Array:
    """Map one shifted scalar plane along the field line."""

    short_name = mapping_name.removeprefix("mapping_")
    mapping = _compute_mapping(context, short_name)
    return apply_mapping_to_scalar_planes(jnp.roll(values, shift=shift, axis=0), mapping)


def compute_rz_distribution_derivative(
    inputs: StaticRhsStageInputs,
    mesh: Any,
    context: Any,
    *,
    direction: str,
) -> jax.Array:
    """Compute one fourth-order R or Z distribution derivative on compute points."""

    prefac = 1.0 / float(mesh.spacing_r)
    if direction == "r":
        values = _first_rz_distribution_at_points(inputs.distribution, mesh, context.compute_points, 1, 0, prefac)
    elif direction == "z":
        values = _first_rz_distribution_at_points(inputs.distribution, mesh, context.compute_points, 0, 1, prefac)
    else:
        raise ValueError("direction must be 'r' or 'z'")
    return values


def compute_vp_distribution_derivative(inputs: StaticRhsStageInputs, context: Any) -> jax.Array:
    """Compute the fourth-order v_parallel derivative on compute points."""

    vp = context.vp
    prefac = 1.0 / float(vp[1] - vp[0])
    distribution = jnp.take(inputs.distribution, context.compute_points, axis=2)
    f_pad = jnp.pad(distribution, ((0, 0), (0, 0), (0, 0), (2, 2), (0, 0)), mode="edge")
    derivative = prefac * (
        (-1.0 / 12.0) * f_pad[:, :, :, 4:, :]
        + (2.0 / 3.0) * f_pad[:, :, :, 3:-1, :]
        - (2.0 / 3.0) * f_pad[:, :, :, 1:-3, :]
        + (1.0 / 12.0) * f_pad[:, :, :, :-4, :]
    )
    return derivative


def compute_arakawa_bracket_probe(inputs: StaticRhsStageInputs, mesh: Any, context: Any) -> jax.Array:
    """Construct and apply the 9-point Arakawa bracket with production-sized tensors.

    This is a profiling probe. It uses phi as a representative scalar Hamiltonian
    term and f as psi, preserving the expensive zeta/psi tensor shapes from the
    direct full-RHS implementation.
    """

    zeta_values = []
    psi_values = []
    for di in (-1, 0, 1):
        zeta_row = []
        psi_row = []
        for dj in (-1, 0, 1):
            ngb = _neighbor(mesh, di, dj)
            phi_c = jnp.take(jnp.take(inputs.phi, ngb, axis=1), context.compute_points, axis=1)
            f_c = jnp.take(jnp.take(inputs.distribution, ngb, axis=2), context.compute_points, axis=2)
            zeta_row.append(phi_c[None, :, :, None, None] + 0.0 * f_c)
            psi_row.append(f_c)
        zeta_values.append(jnp.stack(zeta_row, axis=0))
        psi_values.append(jnp.stack(psi_row, axis=0))
    zeta = jnp.stack(zeta_values, axis=0)
    psi = jnp.stack(psi_values, axis=0)
    return _arakawa(zeta, psi)


def compute_arakawa_streaming_probe(inputs: StaticRhsStageInputs, mesh: Any, context: Any) -> jax.Array:
    """Apply the 9-point Arakawa bracket without stacking stencil tensors."""

    def zeta_psi_at(di: int, dj: int) -> tuple[jax.Array, jax.Array]:
        ngb = _neighbor(mesh, di, dj)
        phi_c = jnp.take(jnp.take(inputs.phi, ngb, axis=1), context.compute_points, axis=1)
        f_c = jnp.take(jnp.take(inputs.distribution, ngb, axis=2), context.compute_points, axis=2)
        return phi_c[None, :, :, None, None] + 0.0 * f_c, f_c

    z00, p00 = zeta_psi_at(-1, -1)
    z01, p01 = zeta_psi_at(-1, 0)
    z02, p02 = zeta_psi_at(-1, 1)
    z10, p10 = zeta_psi_at(0, -1)
    z11, p11 = zeta_psi_at(0, 0)
    z12, p12 = zeta_psi_at(0, 1)
    z20, p20 = zeta_psi_at(1, -1)
    z21, p21 = zeta_psi_at(1, 0)
    z22, p22 = zeta_psi_at(1, 1)
    return _arakawa_from_points(
        z00, z01, z02, z10, z11, z12, z20, z21, z22,
        p00, p01, p02, p10, p11, p12, p20, p21, p22,
    )
