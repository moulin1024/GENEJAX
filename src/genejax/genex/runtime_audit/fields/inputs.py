"""Field-equation input moments for the functional runtime."""

from __future__ import annotations

import numpy as np

from genejax.io.state import FieldEquationInputs, SimulationState, StaticContext


def compute_field_equation_inputs(
    state: SimulationState,
    context: StaticContext,
    *,
    preserve_noncompute_sources: bool = False,
) -> FieldEquationInputs:
    """Compute the GENEX Maxwell-equation source buffers from a distribution.

    This mirrors the non-spectral CPU path in ``op_mom_maxwells_eq_cpu_s.f90``.
    The returned arrays live on the current runtime plane with shape ``(mesh,)``.
    """

    n_mesh = int(context.equilibrium.mesh_plane.r.size)
    abs_b = np.asarray(context.equilibrium.fields["absB"], dtype=np.float64)
    jacobian = np.asarray(context.equilibrium.fields["jacobian"], dtype=np.float64)
    curl_normb_y = np.asarray(context.equilibrium.derived_geometry["curl_normb_y"], dtype=np.float64)
    vp = np.asarray(context.velocity.vp, dtype=np.float64)
    mu = np.asarray(context.velocity.mu, dtype=np.float64)
    vpw = np.asarray(context.velocity.vp_weights, dtype=np.float64)
    muw = np.asarray(context.velocity.mu_weights, dtype=np.float64)
    jac_over_b2 = jacobian / (abs_b * abs_b)
    velocity_weight = vpw[:, None] * muw[None, :]
    velocity_moment_weights = np.stack(
        (
            velocity_weight,
            vp[:, None] * velocity_weight,
            (vp * vp)[:, None] * velocity_weight,
            mu[None, :] * velocity_weight,
            vp[:, None] * mu[None, :] * velocity_weight,
        ),
        axis=-1,
    ).reshape(vp.size * mu.size, 5)

    mesh_masks = context.metadata.get("mesh_masks", {})
    is_compute = np.asarray(
        mesh_masks.get("is_compute", np.ones(n_mesh, dtype=np.float64)),
        dtype=np.float64,
    )

    co_qn = np.zeros(n_mesh, dtype=np.float64)
    b_qn = np.zeros(n_mesh, dtype=np.float64)
    b_amps_law = np.zeros(n_mesh, dtype=np.float64)
    b_bpar = np.zeros(n_mesh, dtype=np.float64)
    species_by_name = {species.name: species for species in context.run.species}

    for item in state.species:
        species = species_by_name[item.name]
        charge = float(species.charge)
        mass = float(species.mass)
        temp_scaling = float(species.temp_scaling)
        prefac_bps = (
            np.sqrt(2.0 * mass * temp_scaling)
            * float(context.run.normalization.rho_ref)
            / (charge * float(context.run.normalization.l_ref))
        )
        prefac_b_qn = charge
        prefac_b_amp = (
            float(context.run.normalization.beta_ref)
            * charge
            * np.sqrt(temp_scaling / (2.0 * mass))
        )
        prefac_co_qn = (float(context.run.normalization.rho_ref) / float(context.run.normalization.l_ref)) ** 2 * mass
        prefac_b_bpar = -0.5 * float(context.run.normalization.beta_ref) * temp_scaling
        f = np.asarray(item.distribution, dtype=np.float64)

        moments = f.reshape(n_mesh, vp.size * mu.size) @ velocity_moment_weights
        moment0 = moments[:, 0]
        moment_vp = moments[:, 1]
        moment_vp2 = moments[:, 2]
        moment_mu = moments[:, 3]
        moment_vp_mu = moments[:, 4]

        weighted_density = np.pi * (abs_b * moment0 + prefac_bps * curl_normb_y * moment_vp)
        weighted_parallel = np.pi * (abs_b * moment_vp + prefac_bps * curl_normb_y * moment_vp2)
        weighted_mu = np.pi * (abs_b * moment_mu + prefac_bps * curl_normb_y * moment_vp_mu)

        co_qn += prefac_co_qn * weighted_density * jac_over_b2
        b_qn += prefac_b_qn * weighted_density
        b_amps_law += prefac_b_amp * weighted_parallel
        b_bpar += prefac_b_bpar * weighted_mu

    if not preserve_noncompute_sources:
        b_qn = np.where(is_compute == 1.0, b_qn, 0.0)
        b_amps_law = np.where(is_compute == 1.0, b_amps_law, 0.0)

    return FieldEquationInputs(
        co_qn=co_qn,
        b_qn=b_qn,
        b_amps_law=b_amps_law,
        b_bpar=b_bpar,
        metadata={
            "schema": "genejax.workflows.field_equation_inputs.v1",
            "source": "op_mom_maxwells_eq_cpu_s",
            "preserve_noncompute_sources": bool(preserve_noncompute_sources),
            "axes": ("mesh",),
        },
    )
