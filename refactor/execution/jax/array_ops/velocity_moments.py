"""Velocity-space quadrature and reduction primitives."""

from __future__ import annotations


def velocity_area_weights_jax(vp_weights, mu_weights):
    """Return ``pi * w_vp * w_mu`` on the ``(vp, mu)`` grid."""

    import jax.numpy as jnp

    return jnp.pi * vp_weights[:, None] * mu_weights[None, :]


def velocity_quadrature_weights_jax(vp_weights, mu_weights):
    """Return ``w_vp * w_mu`` on the ``(vp, mu)`` grid."""

    return vp_weights[:, None] * mu_weights[None, :]


def field_velocity_moment_weights_jax(vp, mu, vp_weights, mu_weights):
    """Return weights for ``1, vp, vp^2, mu, vp*mu`` velocity moments."""

    import jax.numpy as jnp

    area = velocity_area_weights_jax(vp_weights, mu_weights)
    vp_col = vp[:, None]
    return jnp.stack(
        (
            area,
            area * vp_col,
            area * vp_col * vp_col,
            area * mu[None, :],
            area * vp_col * mu[None, :],
        ),
        axis=0,
    )


def collision_velocity_moment_weights_jax(vp, mu, vp_weights, mu_weights):
    """Return weights for ``1, vp, vp^2, vp^3, mu, vp*mu`` moments."""

    import jax.numpy as jnp

    area = velocity_area_weights_jax(vp_weights, mu_weights)
    vp_col = vp[:, None]
    vp2 = vp_col * vp_col
    return jnp.stack(
        (
            area,
            area * vp_col,
            area * vp2,
            area * vp2 * vp_col,
            area * mu[None, :],
            area * vp_col * mu[None, :],
        ),
        axis=0,
    )


def integrate_plane_velocity_moments_jax(f_stack, weights):
    """Integrate one toroidal plane over velocity space.

    ``f_stack`` has shape ``(species, mesh, vp, mu)`` and ``weights`` has shape
    ``(moment, vp, mu)``.  The output shape is ``(species, mesh, moment)``.
    """

    import jax.numpy as jnp

    return jnp.einsum("smvl,kvl->smk", f_stack, weights, optimize=True)


def integrate_stacked_velocity_moments_jax(f, weights):
    """Integrate all toroidal planes over velocity space.

    ``f`` has shape ``(phi, species, mesh, vp, mu)`` and ``weights`` has shape
    ``(moment, vp, mu)``.  The output shape is ``(phi, species, mesh, moment)``.
    """

    import jax.numpy as jnp

    return jnp.einsum("psmvl,kvl->psmk", f, weights, optimize=True)


def reduce_species_velocity_jax(values, species_weights, velocity_weights, *, species_factor=None):
    """Reduce ``values`` over species and velocity to ``(phi, mesh)``.

    This is the common primitive behind Ohm-law source reductions.  The optional
    ``species_factor`` represents an additional species-only multiplier such as
    the curvature correction prefactor.
    """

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
