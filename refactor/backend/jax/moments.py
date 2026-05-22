"""JAX-native canonical kinetic moments."""

from __future__ import annotations

from .types import JaxMomentProducts, JaxStaticContext


def moments_jax(f, static: JaxStaticContext) -> JaxMomentProducts:
    """Compute canonical moments for ``f`` with shape ``(phi, species, mesh, vp, mu)``."""

    import jax.numpy as jnp

    arrays = static.field_input_arrays
    weights = arrays["vp_weights"][None, None, None, :, None] * arrays["mu_weights"][
        None, None, None, None, :
    ]
    vp = arrays["vp"]
    mu = arrays["mu"]
    abs_b = arrays["abs_b"]
    charge = arrays["charge"]

    weighted = f * weights
    density = jnp.sum(weighted, axis=(3, 4))
    parallel_flow = jnp.sum(weighted * vp[None, None, None, :, None], axis=(3, 4))
    energy_kernel = (
        vp[None, None, None, :, None] * vp[None, None, None, :, None]
        + abs_b[None, None, :, None, None] * mu[None, None, None, None, :]
    )
    energy = jnp.sum(weighted * energy_kernel, axis=(3, 4))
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
