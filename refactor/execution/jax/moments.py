"""JAX-native canonical kinetic moments."""

from __future__ import annotations

from .array_ops import integrate_stacked_velocity_moments_jax, velocity_quadrature_weights_jax
from .types import JaxMomentProducts, JaxStaticContext


def moments_jax(f, static: JaxStaticContext) -> JaxMomentProducts:
    """Compute canonical moments for ``f`` with shape ``(phi, species, mesh, vp, mu)``."""

    import jax.numpy as jnp

    arrays = static.field_input_arrays
    vp = arrays["vp"]
    mu = arrays["mu"]
    abs_b = arrays["abs_b"]
    charge = arrays["charge"]

    area = velocity_quadrature_weights_jax(arrays["vp_weights"], arrays["mu_weights"])
    weights = jnp.stack(
        (
            area,
            area * vp[:, None],
            area * vp[:, None] * vp[:, None],
            area * mu[None, :],
        ),
        axis=0,
    )
    moments = integrate_stacked_velocity_moments_jax(f, weights)
    density = moments[..., 0]
    parallel_flow = moments[..., 1]
    energy = moments[..., 2] + abs_b[None, None, :] * moments[..., 3]
    charge_density = jnp.sum(charge[None, :, None] * density, axis=1)
    return JaxMomentProducts(
        density=density,
        parallel_flow=parallel_flow,
        energy=energy,
        charge_density=charge_density,
    )


def charge_density_jax(f, static: JaxStaticContext):
    """Compute only canonical charge density for ``f``."""

    return moments_jax(f, static).charge_density
