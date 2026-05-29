"""Collision operators for the functional runtime."""

from __future__ import annotations

from typing import Any

import numpy as np

from genejax.io.state import SimulationState, SpeciesState, StaticContext


def compute_collision_moments(state: SimulationState, context: StaticContext) -> np.ndarray:
    """Compute ``op_mom_coll_cpu_s`` moments ``(mesh, 3, species)``."""

    n_mesh = int(context.equilibrium.mesh_plane.r.size)
    n_sp = len(state.species)
    moments = np.zeros((n_mesh, 3, n_sp), dtype=np.float64)
    abs_b = np.asarray(context.equilibrium.fields["absB"], dtype=np.float64)
    curl_normb_y = np.asarray(context.equilibrium.derived_geometry["curl_normb_y"], dtype=np.float64)
    vp = np.asarray(context.velocity.vp, dtype=np.float64)
    mu = np.asarray(context.velocity.mu, dtype=np.float64)
    vpw = np.asarray(context.velocity.vp_weights, dtype=np.float64)
    muw = np.asarray(context.velocity.mu_weights, dtype=np.float64)

    species_by_name = {species.name: species for species in context.run.species}
    for n, item in enumerate(state.species):
        species = species_by_name[item.name]
        prefac_bps = (
            np.sqrt(2.0 * float(species.mass) * float(species.temp_scaling))
            * float(context.run.normalization.rho_ref)
            / (float(species.charge) * float(context.run.normalization.l_ref))
        )
        f = np.asarray(item.distribution, dtype=np.float64)
        for m, (mu_value, mu_weight) in enumerate(zip(mu, muw, strict=True)):
            for l, (vp_value, vp_weight) in enumerate(zip(vp, vpw, strict=True)):
                bps = abs_b + prefac_bps * vp_value * curl_normb_y
                area = vp_weight * mu_weight * bps * np.pi
                weighted = area * f[:, l, m]
                moments[:, 0, n] += weighted
                moments[:, 1, n] += weighted * vp_value
                moments[:, 2, n] += weighted * (vp_value * vp_value + abs_b * mu_value)

    dens_floor = float(context.run.collisions.dens_floor)
    temp_floor = float(context.run.collisions.temp_floor)
    moments[:, 0, :] = np.maximum(moments[:, 0, :], dens_floor)
    moments[:, 1, :] = moments[:, 1, :] / moments[:, 0, :]
    moments[:, 2, :] = np.maximum(
        (2.0 / 3.0) * (moments[:, 2, :] / moments[:, 0, :] - moments[:, 1, :] ** 2),
        temp_floor,
    )
    return moments


def compute_coulomb_logarithm(moments: np.ndarray, context: StaticContext) -> np.ndarray:
    """Compute GENEX ``calc_collog`` from electron density and temperature."""

    electron_index = next(
        index
        for index, species in enumerate(context.run.species)
        if float(species.charge) == -1.0
    )
    electron = context.run.species[electron_index]
    t_ref = float(context.run.normalization.t_ref) * float(electron.temp_scaling)
    prefac_sqlambda_d = 5.52049e-5 * t_ref / float(context.run.normalization.n_ref)
    prefac_sqlambda_db = 7.6176e-19 / t_ref
    prefac_sqlambda_l = 2.0736e-20 / (t_ref * t_ref)
    dens = moments[:, 0, electron_index]
    temp = moments[:, 2, electron_index]
    sqlambda_d = prefac_sqlambda_d * temp / dens
    sqlambda_db = prefac_sqlambda_db / temp
    sqlambda_l = prefac_sqlambda_l / (temp * temp)
    return 0.5 * np.log(1.0 + sqlambda_d / (sqlambda_db + sqlambda_l))


def compute_bgk_collision_rhs(
    state: SimulationState,
    context: StaticContext,
    *,
    collog: np.ndarray | None = None,
) -> tuple[SpeciesState, ...]:
    """Compute GENEX BGK collision contribution."""

    if context.run.collisions.coll_type != "bgk":
        return tuple(
            SpeciesState(name=item.name, distribution=np.zeros_like(item.distribution))
            for item in state.species
        )
    moments = compute_collision_moments(state, context)
    collog_values = compute_coulomb_logarithm(moments, context) if collog is None else np.asarray(collog)
    abs_b = np.asarray(context.equilibrium.fields["absB"], dtype=np.float64)
    curl_normb_y = np.asarray(context.equilibrium.derived_geometry["curl_normb_y"], dtype=np.float64)
    is_compute = np.asarray(
        context.metadata.get("mesh_masks", {}).get("is_compute", np.ones(abs_b.size)),
        dtype=np.float64,
    )
    vp = np.asarray(context.velocity.vp, dtype=np.float64)
    mu = np.asarray(context.velocity.mu, dtype=np.float64)
    relx_type = context.run.collisions.relx_type
    species_by_name = {species.name: species for species in context.run.species}
    out: list[SpeciesState] = []
    for alpha, item in enumerate(state.species):
        species_alpha = species_by_name[item.name]
        m_alpha = float(species_alpha.mass)
        q_alpha = float(species_alpha.charge)
        temp_alpha = float(species_alpha.temp_scaling)
        prefac_bps = (
            np.sqrt(2.0 * m_alpha * temp_alpha)
            * float(context.run.normalization.rho_ref)
            / (q_alpha * float(context.run.normalization.l_ref))
        )
        rhs = np.zeros_like(item.distribution, dtype=np.float64)
        for beta, species_beta in enumerate(context.run.species):
            m_beta = float(species_beta.mass)
            q_beta = float(species_beta.charge)
            temp_beta = float(species_beta.temp_scaling)
            sum_m = m_alpha + m_beta
            prod_m = m_alpha * m_beta
            prefac_full_nu = (
                float(context.run.normalization.coll_ref)
                * np.sqrt(prod_m)
                * (q_alpha * q_beta) ** 2
            )
            prefac_velpart_t = (1.0 / 3.0) * (prod_m / sum_m) / temp_alpha
            if relx_type == "et":
                prefac_relx_u_a = m_alpha / sum_m
                prefac_relx_u_b = m_beta / sum_m
                prefac_relx_t_a = 0.5
                prefac_relx_t_b = 0.5
            elif relx_type == "em":
                prefac_full_nu = 0.5 * prefac_full_nu * sum_m / m_alpha
                prefac_relx_u_a = 0.5
                prefac_relx_u_b = 0.5
                prefac_relx_t_a = m_beta / sum_m
                prefac_relx_t_b = m_alpha / sum_m
            else:
                raise ValueError(f"unsupported BGK relx_type: {relx_type!r}")
            prefac_vth_alpha = np.sqrt(temp_alpha / m_alpha)
            prefac_vth_beta = np.sqrt(temp_beta / m_beta)
            prefac_relx_u_b *= prefac_vth_beta / prefac_vth_alpha
            prefac_relx_t_b *= temp_beta / temp_alpha
            nu = (
                prefac_full_nu
                * collog_values
                * moments[:, 0, beta]
                * (
                    m_alpha * moments[:, 2, beta] * temp_beta
                    + m_beta * moments[:, 2, alpha] * temp_alpha
                )
                ** (-1.5)
            )
            u_ab = prefac_relx_u_a * moments[:, 1, alpha] + prefac_relx_u_b * moments[:, 1, beta]
            t_ab = (
                prefac_relx_t_a * moments[:, 2, alpha]
                + prefac_relx_t_b * moments[:, 2, beta]
                + prefac_velpart_t
                * (
                    moments[:, 1, beta] * prefac_vth_beta
                    - moments[:, 1, alpha] * prefac_vth_alpha
                )
                ** 2
            )
            mfac_ab = moments[:, 0, alpha] * (np.pi * t_ab) ** (-1.5)
            for m_index, mu_value in enumerate(mu):
                for l_index, vp_value in enumerate(vp):
                    bps = abs_b + prefac_bps * vp_value * curl_normb_y
                    maxw = (
                        mfac_ab
                        * (abs_b / bps)
                        * np.exp(-((vp_value - u_ab) ** 2 + abs_b * mu_value) / t_ab)
                    )
                    rhs[:, l_index, m_index] += (
                        nu * (maxw - item.distribution[:, l_index, m_index]) * is_compute
                    )
        out.append(SpeciesState(name=item.name, distribution=rhs))
    return tuple(out)


