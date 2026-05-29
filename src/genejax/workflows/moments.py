"""Velocity-space moments for the functional runtime."""

from __future__ import annotations

import numpy as np

from genejax.io.state import MomentProducts, SimulationState, StaticContext


def velocity_weight_2d(context: StaticContext) -> np.ndarray:
    """Return separable ``vp, mu`` quadrature weights with shape ``(n_vp, n_mu)``."""

    return np.asarray(context.velocity.vp_weights, dtype=np.float64)[:, None] * np.asarray(
        context.velocity.mu_weights,
        dtype=np.float64,
    )[None, :]


def _species_by_name(context: StaticContext) -> dict[str, object]:
    return {species.name: species for species in context.run.species}


def compute_moments(state: SimulationState, context: StaticContext) -> MomentProducts:
    """Compute the first canonical kinetic moments from species distributions.

    Axis convention for each species distribution is ``(mesh, vp, mu)``.  The
    returned moments are mesh-local arrays with shape ``(n_mesh,)``.

    This layer intentionally owns only the clean JAX-native moment contract. GENEX
    field-equation prefactors and production-specific RHS combinations should be
    applied in later field/RHS assembly functions.
    """

    weights = velocity_weight_2d(context)
    vp = np.asarray(context.velocity.vp, dtype=np.float64)
    mu = np.asarray(context.velocity.mu, dtype=np.float64)
    abs_b = np.asarray(context.equilibrium.fields["absB"], dtype=np.float64)
    species_config = _species_by_name(context)

    density: dict[str, np.ndarray] = {}
    parallel_flow: dict[str, np.ndarray] = {}
    energy: dict[str, np.ndarray] = {}
    charge_density = np.zeros(abs_b.shape, dtype=np.float64)

    for species_state in state.species:
        distribution = np.asarray(species_state.distribution, dtype=np.float64)
        if distribution.shape != (abs_b.size, vp.size, mu.size):
            raise ValueError(
                f"{species_state.name} distribution shape {distribution.shape} does not match "
                f"expected {(abs_b.size, vp.size, mu.size)}"
            )

        weighted = distribution * weights[None, :, :]
        density_s = np.sum(weighted, axis=(1, 2))
        parallel_flow_s = np.sum(weighted * vp[None, :, None], axis=(1, 2))
        energy_kernel = vp[None, :, None] * vp[None, :, None] + abs_b[:, None, None] * mu[None, None, :]
        energy_s = np.sum(weighted * energy_kernel, axis=(1, 2))

        density[species_state.name] = density_s
        parallel_flow[species_state.name] = parallel_flow_s
        energy[species_state.name] = energy_s
        charge_density += float(species_config[species_state.name].charge) * density_s

    return MomentProducts(
        density=density,
        parallel_flow=parallel_flow,
        energy=energy,
        charge_density=charge_density,
        metadata={
            "schema": "genejax.workflows.moments.v1",
            "distribution_axes": ("mesh", "vp", "mu"),
            "moment_axes": ("mesh",),
        },
    )
