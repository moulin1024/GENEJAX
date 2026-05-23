"""JAX-native canonical kinetic moments."""

from __future__ import annotations

from refactor.numerics.velocity_space import (
    KINETIC_MOMENT_BASIS,
    PHI_SPECIES_MESH_VP_MU,
    make_velocity_quadrature,
    velocity_moments,
)
from .types import JaxMomentProducts, JaxStaticContext


def moments_jax(f, static: JaxStaticContext) -> JaxMomentProducts:
    """Compute canonical moments for ``f`` with shape ``(phi, species, mesh, vp, mu)``."""

    import jax.numpy as jnp

    arrays = static.field_input_arrays
    vp = arrays["vp"]
    mu = arrays["mu"]
    abs_b = arrays["abs_b"]
    charge = arrays["charge"]

    quadrature = make_velocity_quadrature(vp, mu, arrays["vp_weights"], arrays["mu_weights"])
    moments = velocity_moments(f, quadrature, KINETIC_MOMENT_BASIS, layout=PHI_SPECIES_MESH_VP_MU)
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
