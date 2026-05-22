"""Field-equation input moments for the functional runtime."""

from __future__ import annotations

import numpy as np

from ...types import FieldEquationInputs, SimulationState, StaticContext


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

        for m, (mu_value, mu_weight) in enumerate(zip(mu, muw, strict=True)):
            for l, (vp_value, vp_weight) in enumerate(zip(vp, vpw, strict=True)):
                bps = abs_b + prefac_bps * vp_value * curl_normb_y
                area = vp_weight * mu_weight * bps * np.pi
                weighted_f = f[:, l, m] * area
                co_qn += prefac_co_qn * weighted_f * (jacobian / (abs_b * abs_b))
                b_qn += prefac_b_qn * weighted_f
                b_amps_law += prefac_b_amp * vp_value * weighted_f
                b_bpar += prefac_b_bpar * mu_value * weighted_f

    if not preserve_noncompute_sources:
        b_qn = np.where(is_compute == 1.0, b_qn, 0.0)
        b_amps_law = np.where(is_compute == 1.0, b_amps_law, 0.0)

    return FieldEquationInputs(
        co_qn=co_qn,
        b_qn=b_qn,
        b_amps_law=b_amps_law,
        b_bpar=b_bpar,
        metadata={
            "schema": "genejax.refactor.runtime.field_equation_inputs.v1",
            "source": "op_mom_maxwells_eq_cpu_s",
            "preserve_noncompute_sources": bool(preserve_noncompute_sources),
            "axes": ("mesh",),
        },
    )
