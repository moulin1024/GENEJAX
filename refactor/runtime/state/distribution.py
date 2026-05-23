"""Initial distribution construction for the functional runtime."""

from __future__ import annotations

import numpy as np

from ..types import ProfileConfig, SimulationState, SpeciesState, StaticContext


def sine_profile_values(
    rho: np.ndarray,
    *,
    rho_min: float,
    rho_max: float,
    amp_min: float,
    amp_max: float,
) -> np.ndarray:
    """GENEX-style sine transition profile as a function of rho."""

    rho = np.asarray(rho, dtype=np.float64)
    midpoint = 0.5 * (float(amp_max) + float(amp_min))
    amplitude = float(amp_max) - midpoint
    phase_scale = np.pi / (float(rho_max) - float(rho_min))
    phase_shift = 0.5 * np.pi - phase_scale * float(rho_min)
    transition = amplitude * np.sin(phase_scale * rho + phase_shift) + midpoint
    return np.where(rho >= rho_max, amp_min, np.where(rho <= rho_min, amp_max, transition))


def profile_values(profile: ProfileConfig | None, rho: np.ndarray, *, kind: str) -> np.ndarray:
    """Evaluate density or temperature profile on mesh rho points."""

    if profile is None:
        return np.ones_like(np.asarray(rho, dtype=np.float64))
    if kind == "density":
        profile_type = profile.density_type
        uniform = profile.density
        sine = profile.density_sine
    elif kind == "temperature":
        profile_type = profile.temperature_type
        uniform = profile.temperature
        sine = profile.temperature_sine
    else:
        raise ValueError(f"unknown profile kind: {kind!r}")

    if profile_type == "uniform":
        return np.full_like(np.asarray(rho, dtype=np.float64), float(uniform))
    if profile_type != "sine":
        raise ValueError(f"unsupported {kind} profile type: {profile_type!r}")
    return sine_profile_values(
        rho,
        rho_min=sine.rho_min,
        rho_max=sine.rho_max,
        amp_min=sine.amp_min,
        amp_max=sine.amp_max,
    )


def maxwellian_distribution(
    *,
    density: np.ndarray,
    temperature: np.ndarray,
    abs_b: np.ndarray,
    vp: np.ndarray,
    mu: np.ndarray,
    temp_scaling: float = 1.0,
) -> np.ndarray:
    """Build the non-canonical isotropic Maxwellian used by the first runtime layer."""

    density = np.asarray(density, dtype=np.float64)
    temperature = np.asarray(temperature, dtype=np.float64)
    abs_b = np.asarray(abs_b, dtype=np.float64)
    vp = np.asarray(vp, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    temp = np.maximum(temperature / float(temp_scaling), 1.0e-300)
    kernel = vp[None, :, None] * vp[None, :, None] + abs_b[:, None, None] * mu[None, None, :]
    if density.ndim == 1:
        return density[:, None, None] * (np.pi * temp[:, None, None]) ** -1.5 * np.exp(
            -kernel / temp[:, None, None]
        )
    if density.shape != kernel.shape or temp.shape != kernel.shape:
        raise ValueError(
            f"canonical Maxwellian density/temp shapes {density.shape}/{temp.shape} "
            f"do not match expected {kernel.shape}"
        )
    return density * (np.pi * temp) ** -1.5 * np.exp(-kernel / temp)


def canonical_rho_for_species(context: StaticContext, species_name: str) -> np.ndarray:
    """Return canonical-rho coordinates for one species on ``(mesh, vp, mu)``."""

    species = {item.name: item for item in context.run.species}[species_name]
    if float(species.charge) == 0.0:
        raise ValueError("canonical Maxwellian requires non-zero species charge")

    fields = context.equilibrium.fields
    reference = context.equilibrium.reference
    vp = np.asarray(context.velocity.vp, dtype=np.float64)
    mu = np.asarray(context.velocity.mu, dtype=np.float64)
    abs_b = np.asarray(fields["absB"], dtype=np.float64)
    psi_norm = np.asarray(fields["psi"], dtype=np.float64)
    profile_rho = np.asarray(fields["rho"], dtype=np.float64)
    mesh_masks = context.metadata.get("mesh_masks", {})
    is_core = mesh_masks.get("is_core")
    normb_tor_times_r = np.asarray(fields["normb_tor"], dtype=np.float64) * np.asarray(
        context.equilibrium.mesh_plane.r,
        dtype=np.float64,
    )

    abs_b_max = float(np.max(abs_b))
    energy_diff = vp[None, :, None] ** 2 + mu[None, None, :] * (
        abs_b[:, None, None] - abs_b_max
    )
    vp_bar = np.sign(vp)[None, :, None] * np.sqrt(np.maximum(energy_diff, 0.0))
    prefac = (
        float(context.run.normalization.rho_ref)
        / float(context.run.normalization.l_ref)
        / float(species.charge)
        * np.sqrt(2.0 * float(species.mass) * float(species.temp_scaling))
    )
    psi_corr = prefac * (
        normb_tor_times_r[:, None, None] * vp[None, :, None]
        - vp_bar
    )
    psi_c = psi_norm[:, None, None] + psi_corr
    psi_lo = float(reference.psi_axis / reference.psi_dump_norm_fac)
    psi_up = float(reference.psi_separatrix / reference.psi_dump_norm_fac)
    rho2 = (psi_c - psi_lo) / (psi_up - psi_lo)
    rho = np.sqrt(np.maximum(rho2, 0.0))
    if is_core is None:
        outside_core = profile_rho == 1.0
    else:
        outside_core = np.asarray(is_core, dtype=np.float64) == 0.0
    return np.where(outside_core[:, None, None], 1.0, rho)


def velocity_area_weights_for_species(context: StaticContext, species_name: str) -> np.ndarray:
    """GENEX non-spectral velocity-space area weights for one species."""

    species = {item.name: item for item in context.run.species}[species_name]
    prefac_bps = (
        np.sqrt(2.0 * float(species.mass) * float(species.temp_scaling))
        * float(context.run.normalization.rho_ref)
        / (float(species.charge) * float(context.run.normalization.l_ref))
    )
    abs_b = np.asarray(context.equilibrium.fields["absB"], dtype=np.float64)
    curl_normb_y = np.asarray(context.equilibrium.derived_geometry["curl_normb_y"], dtype=np.float64)
    vp = np.asarray(context.velocity.vp, dtype=np.float64)
    bps = abs_b[:, None, None] + prefac_bps * vp[None, :, None] * curl_normb_y[:, None, None]
    return (
        np.pi
        * np.asarray(context.velocity.vp_weights, dtype=np.float64)[None, :, None]
        * np.asarray(context.velocity.mu_weights, dtype=np.float64)[None, None, :]
        * bps
    )


def build_initial_species_states(context: StaticContext) -> tuple[SpeciesState, ...]:
    """Build one sliced toroidal plane for GENEX stage-audit replay.

    Normal runtime initialization is JAX-native and produces a full toroidal
    state.  This host helper is intentionally limited to contexts created by
    ``slice_context_phi`` so it cannot silently reintroduce single-plane runs.
    """

    if "phi_index" not in context.metadata:
        raise ValueError(
            "host Maxwellian initialization is only valid for a sliced audit plane; "
            "normal runtime must use initialize_jax_state for a full toroidal state."
        )

    profile_rho = np.asarray(context.equilibrium.fields["rho"], dtype=np.float64)
    mesh_masks = context.metadata.get("mesh_masks", {})
    is_core = mesh_masks.get("is_core")
    if is_core is not None and int(context.run.mesh.equilibrium_type) == 3:
        profile_rho = np.where(np.asarray(is_core, dtype=np.float64) == 0.0, 1.0, profile_rho)
    abs_b = np.asarray(context.equilibrium.fields["absB"], dtype=np.float64)
    states: list[SpeciesState] = []
    for species in context.run.species:
        if species.dist_initial_type not in {"maxw", "maxwellian"}:
            raise ValueError(f"unsupported initial distribution type: {species.dist_initial_type!r}")
        if not species.is_isotropic:
            raise ValueError("first runtime distribution layer only supports isotropic Maxwellians")
        if context.run.initial_condition.use_canonical_maxw:
            rho = canonical_rho_for_species(context, species.name)
            density = profile_values(species.profile, rho, kind="density")
            temperature = profile_values(species.profile, rho, kind="temperature")
        else:
            density = profile_values(species.profile, profile_rho, kind="density")
            temperature = profile_values(species.profile, profile_rho, kind="temperature")
        states.append(
            SpeciesState(
                name=species.name,
                distribution=maxwellian_distribution(
                    density=density,
                    temperature=temperature,
                    abs_b=abs_b,
                    vp=context.velocity.vp,
                    mu=context.velocity.mu,
                    temp_scaling=species.temp_scaling,
                ),
            )
        )
    states_out = apply_quasineutrality_correction(tuple(states), context)
    if context.run.initial_condition.initial_perturbation == "deterministic_noise":
        states_out = apply_deterministic_noise_perturbation(states_out, context)
    return states_out


def apply_deterministic_noise_perturbation(
    states: tuple[SpeciesState, ...],
    context: StaticContext,
) -> tuple[SpeciesState, ...]:
    """Apply the GENEX deterministic initialization-noise convention."""

    noise_level = float(context.run.initial_condition.noise_level)
    if noise_level == 0.0:
        return states

    n_mesh = int(context.equilibrium.mesh_plane.r.size)
    n_vp = int(context.velocity.vp.size)
    n_mu = int(context.velocity.mu.size)
    seed = int(context.run.initial_condition.noise_seed)
    mesh_masks = context.metadata.get("mesh_masks", {})
    is_compute = np.asarray(mesh_masks.get("is_compute", np.ones(n_mesh)), dtype=np.float64)
    species_axis = np.arange(1, len(states) + 1, dtype=np.int64)[:, None, None, None]
    point_axis = np.arange(1, n_mesh + 1, dtype=np.int64)[None, :, None, None]
    vp_axis = np.arange(1, n_vp + 1, dtype=np.int64)[None, None, :, None]
    mu_axis = np.arange(1, n_mu + 1, dtype=np.int64)[None, None, None, :]
    phi_index = int(context.metadata.get("phi_index", 0)) + 1
    key = (
        np.int64(seed)
        + species_axis * np.int64(1000003)
        + np.int64(phi_index) * np.int64(10007)
        + point_axis * np.int64(101)
        + vp_axis * np.int64(17)
        + mu_axis
    )
    random_int = np.mod(key * np.int64(1103515245) + np.int64(12345), np.int64(2147483648))
    noise = random_int.astype(np.float64) / 2147483648.0
    factors = 1.0 + noise_level * noise * is_compute[None, :, None, None]
    return tuple(
        SpeciesState(name=state.name, distribution=state.distribution * factors[index])
        for index, state in enumerate(states)
    )


def apply_quasineutrality_correction(
    states: tuple[SpeciesState, ...],
    context: StaticContext,
) -> tuple[SpeciesState, ...]:
    """Rescale electron distributions so ion/electron charge moments match."""

    species_by_name = {item.name: item for item in context.run.species}
    n_mesh = context.equilibrium.mesh_plane.r.size
    ion_charge_density = np.zeros(n_mesh, dtype=np.float64)
    electron_charge_density = np.zeros(n_mesh, dtype=np.float64)

    for state in states:
        species = species_by_name[state.name]
        area = velocity_area_weights_for_species(context, state.name)
        charge_moment = np.sum(state.distribution * area, axis=(1, 2)) * abs(float(species.charge))
        if float(species.charge) == -1.0:
            electron_charge_density += charge_moment
        else:
            ion_charge_density += charge_moment

    ratio = np.divide(
        ion_charge_density,
        electron_charge_density,
        out=np.ones_like(ion_charge_density),
        where=electron_charge_density > np.finfo(np.float64).eps,
    )

    corrected: list[SpeciesState] = []
    for state in states:
        species = species_by_name[state.name]
        if float(species.charge) == -1.0:
            corrected.append(
                SpeciesState(
                    name=state.name,
                    distribution=state.distribution * ratio[:, None, None],
                )
            )
        else:
            corrected.append(state)
    return tuple(corrected)


def with_initial_distribution(state: SimulationState, context: StaticContext) -> SimulationState:
    """Return ``state`` with profile Maxwellian species distributions filled in."""

    from dataclasses import replace

    return replace(
        state,
        species=build_initial_species_states(context),
        metadata={
            **state.metadata,
            "state_kind": "profile_maxwellian",
            "distribution_schema": "genejax.refactor.runtime.distribution.v1",
            "use_canonical_maxw": bool(context.run.initial_condition.use_canonical_maxw),
            "quasineutrality_correction": "electron_rescale",
        },
    )
