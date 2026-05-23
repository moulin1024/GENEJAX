"""Functional velocity-space quadrature and moment reductions."""

from __future__ import annotations

from typing import Any, NamedTuple


PLANE_SPECIES_MESH_VP_MU = "species_mesh_vp_mu"
PHI_SPECIES_MESH_VP_MU = "phi_species_mesh_vp_mu"


class VelocityQuadrature(NamedTuple):
    """Tensor-product velocity-space quadrature rule."""

    vp: Any
    mu: Any
    vp_weights: Any
    mu_weights: Any


class MomentBasis(NamedTuple):
    """Monomial velocity-moment basis.

    Each entry represents ``vp**vp_power * mu**mu_power``.  If
    ``include_gyro_angle`` is true, the quadrature weight includes the
    gyro-angle factor ``pi`` used by the GENEX velocity-space convention.
    """

    vp_powers: tuple[int, ...]
    mu_powers: tuple[int, ...]
    include_gyro_angle: bool = True


FIELD_MOMENT_BASIS = MomentBasis(
    vp_powers=(0, 1, 2, 0, 1),
    mu_powers=(0, 0, 0, 1, 1),
    include_gyro_angle=True,
)

COLLISION_MOMENT_BASIS = MomentBasis(
    vp_powers=(0, 1, 2, 3, 0, 1),
    mu_powers=(0, 0, 0, 0, 1, 1),
    include_gyro_angle=True,
)

KINETIC_MOMENT_BASIS = MomentBasis(
    vp_powers=(0, 1, 2, 0),
    mu_powers=(0, 0, 0, 1),
    include_gyro_angle=False,
)

GYRO_VP_MOMENT_BASIS = MomentBasis(
    vp_powers=(1,),
    mu_powers=(0,),
    include_gyro_angle=True,
)


__all__ = [
    "COLLISION_MOMENT_BASIS",
    "FIELD_MOMENT_BASIS",
    "GYRO_VP_MOMENT_BASIS",
    "KINETIC_MOMENT_BASIS",
    "MomentBasis",
    "PHI_SPECIES_MESH_VP_MU",
    "PLANE_SPECIES_MESH_VP_MU",
    "VelocityQuadrature",
    "make_velocity_quadrature",
    "reduce_species_velocity",
    "velocity_moment_weights",
    "velocity_moments",
]


def make_velocity_quadrature(vp, mu, vp_weights, mu_weights) -> VelocityQuadrature:
    """Return an immutable velocity-space quadrature description."""

    return VelocityQuadrature(
        vp=vp,
        mu=mu,
        vp_weights=vp_weights,
        mu_weights=mu_weights,
    )


def velocity_moment_weights(quadrature: VelocityQuadrature, basis: MomentBasis):
    """Return ``(moment, vp, mu)`` quadrature weights for ``basis``."""

    import jax.numpy as jnp

    if len(basis.vp_powers) != len(basis.mu_powers):
        raise ValueError("vp and mu basis powers must have the same length")
    weights = quadrature.vp_weights[:, None] * quadrature.mu_weights[None, :]
    if basis.include_gyro_angle:
        weights = jnp.pi * weights
    vp = quadrature.vp[:, None]
    mu = quadrature.mu[None, :]
    return jnp.stack(
        [
            weights * _integer_power(vp, vp_power) * _integer_power(mu, mu_power)
            for vp_power, mu_power in zip(basis.vp_powers, basis.mu_powers, strict=True)
        ],
        axis=0,
    )


def velocity_moments(
    values,
    quadrature: VelocityQuadrature,
    basis: MomentBasis,
    *,
    layout: str,
):
    """Integrate ``values`` over velocity space using ``basis``.

    Supported layouts:

    - ``species_mesh_vp_mu`` -> output ``(species, mesh, moment)``
    - ``phi_species_mesh_vp_mu`` -> output ``(phi, species, mesh, moment)``
    """

    import jax.numpy as jnp

    weights = velocity_moment_weights(quadrature, basis)
    if layout == PLANE_SPECIES_MESH_VP_MU:
        return jnp.einsum("smvl,kvl->smk", values, weights, optimize=True)
    if layout == PHI_SPECIES_MESH_VP_MU:
        return jnp.einsum("psmvl,kvl->psmk", values, weights, optimize=True)
    raise ValueError(f"unknown velocity moment layout: {layout!r}")


def reduce_species_velocity(values, species_weights, velocity_weights, *, species_factor=None):
    """Reduce ``values`` over species and velocity to ``(phi, mesh)``."""

    import jax.numpy as jnp

    if species_factor is None:
        return jnp.einsum(
            "s,vl,psmvl->pm",
            species_weights,
            velocity_weights,
            values,
            optimize=True,
        )
    return jnp.einsum(
        "s,s,vl,psmvl->pm",
        species_weights,
        species_factor,
        velocity_weights,
        values,
        optimize=True,
    )


def _integer_power(values, power: int):
    if power == 0:
        return 1.0
    out = values
    for _ in range(power - 1):
        out = out * values
    return out
