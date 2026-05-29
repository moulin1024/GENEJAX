"""JAX runtime state initialization arrays."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from genejax.jax.types import JaxState, JaxStaticContext
from genejax.workflows.initial_conditions import build_initial_distribution_host
from genejax.io.state import StaticContext

from .config import configure_jax


def initialize_jax_state(host_context: StaticContext, static: JaxStaticContext) -> JaxState:
    """Create an initialized JAX state from a host NumPy distribution."""

    configure_jax()

    n_mesh = int(host_context.equilibrium.mesh_plane.r.size)
    f = jnp.asarray(build_initial_distribution_host(host_context), dtype=jnp.float64)
    return JaxState(
        time=jnp.asarray(0.0, dtype=jnp.float64),
        step_index=jnp.asarray(0, dtype=jnp.int32),
        phi=jnp.zeros((static.n_phi, n_mesh), dtype=jnp.float64),
        apar=jnp.zeros((static.n_phi, n_mesh), dtype=jnp.float64),
        bpar=jnp.zeros((static.n_phi, n_mesh), dtype=jnp.float64),
        f=f,
    )


def build_jax_initialization_arrays(host_context: StaticContext, jnp_module=jnp) -> dict[str, object]:
    fields = host_context.equilibrium.fields
    mesh_masks = host_context.metadata.get("mesh_masks", {})
    species = host_context.run.species
    profiles = []
    for item in species:
        if item.dist_initial_type not in {"maxw", "maxwellian"}:
            raise ValueError(f"unsupported initial distribution type: {item.dist_initial_type!r}")
        if not item.is_isotropic:
            raise ValueError("JAX initialization only supports isotropic Maxwellians")
        profiles.append(_profile_row(item.profile))

    abs_b = np.asarray(fields["absB"], dtype=np.float64)
    abs_b_max = float(np.max(abs_b))
    reference = host_context.equilibrium.reference
    normb_tor_times_r = np.asarray(fields["normb_tor"], dtype=np.float64) * np.asarray(
        host_context.equilibrium.mesh_plane.r,
        dtype=np.float64,
    )
    is_core = np.asarray(
        mesh_masks.get("is_core", np.ones(abs_b.shape, dtype=np.float64)),
        dtype=np.float64,
    )
    profile_rho = np.asarray(fields["rho"], dtype=np.float64)
    if int(host_context.run.mesh.equilibrium_type) == 3:
        profile_rho = np.where(is_core == 0.0, 1.0, profile_rho)

    return {
        "profile_params": jnp_module.asarray(profiles, dtype=jnp_module.float64),
        "profile_rho": jnp_module.asarray(profile_rho, dtype=jnp_module.float64),
        "raw_rho": jnp_module.asarray(fields["rho"], dtype=jnp_module.float64),
        "psi": jnp_module.asarray(fields["psi"], dtype=jnp_module.float64),
        "psi_lo": jnp_module.asarray(
            float(reference.psi_axis / reference.psi_dump_norm_fac),
            dtype=jnp_module.float64,
        ),
        "psi_up": jnp_module.asarray(
            float(reference.psi_separatrix / reference.psi_dump_norm_fac),
            dtype=jnp_module.float64,
        ),
        "normb_tor_times_r": jnp_module.asarray(normb_tor_times_r, dtype=jnp_module.float64),
        "abs_b_max": jnp_module.asarray(abs_b_max, dtype=jnp_module.float64),
        "is_core": jnp_module.asarray(is_core, dtype=jnp_module.float64),
        "rho_over_l": jnp_module.asarray(
            float(host_context.run.normalization.rho_ref) / float(host_context.run.normalization.l_ref),
            dtype=jnp_module.float64,
        ),
    }


def _profile_row(profile) -> list[float]:
    if profile is None:
        return [
            0.0,
            1.0,
            0.0,
            1.0,
            0.0,
            0.0,
            1.0,
            1.0,
            0.0,
            1.0,
            0.0,
            0.0,
        ]
    density_type = 0.0 if profile.density_type == "uniform" else 1.0
    temperature_type = 0.0 if profile.temperature_type == "uniform" else 1.0
    if profile.density_type not in {"uniform", "sine"}:
        raise ValueError(f"unsupported density profile type: {profile.density_type!r}")
    if profile.temperature_type not in {"uniform", "sine"}:
        raise ValueError(f"unsupported temperature profile type: {profile.temperature_type!r}")
    return [
        density_type,
        float(profile.density),
        float(profile.density_sine.rho_min),
        float(profile.density_sine.rho_max),
        float(profile.density_sine.amp_min),
        float(profile.density_sine.amp_max),
        temperature_type,
        float(profile.temperature),
        float(profile.temperature_sine.rho_min),
        float(profile.temperature_sine.rho_max),
        float(profile.temperature_sine.amp_min),
        float(profile.temperature_sine.amp_max),
    ]
