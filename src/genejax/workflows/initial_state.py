"""Initial-state and restart allocation for run workflows."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from netCDF4 import Dataset

from genejax.io.state import RunConfig, SpeciesConfig, VelocityGrid
from genejax.model import StaticModel, resolve_execution_policies
from genejax.runtime.materialization import (
    assert_process_local_distribution,
    local_rank_layouts,
    primary_axis_layout,
)
from genejax.sharding import ShardingLayout, single_process_layout
from genejax.state import DynamicState, FieldState
from genejax.workflows.request import RunRequest, is_axis_sharded_request

LayoutBuilder = Callable[[RunRequest, dict[str, Any], VelocityGrid], ShardingLayout]


def allocate_initial_state_from_request(
    request: RunRequest,
    static_model: StaticModel,
    *,
    layout_builder: LayoutBuilder | None = None,
    process_context=None,
    device_sharding=None,
) -> DynamicState:
    """Allocate a real numeric initial state for the run path."""

    layout_builder = default_runtime_layout_for_request if layout_builder is None else layout_builder
    mesh = static_model.mesh
    velocity = static_model.velocity_grid
    if request.rz_partitions > 1 and request.run.time_loop.start_from_checkpoint:
        raise NotImplementedError("RZ restart requires packed ownership metadata; legacy checkpoint loading is disabled")
    restart = _restart_state_from_request(
        request,
        static_model,
        layout_builder=layout_builder,
        process_context=process_context,
    )
    if restart is not None:
        if process_context is not None:
            assert_process_local_distribution(restart, context=process_context)
        return restart
    layout = (
        process_context.local_layout
        if process_context is not None
        else layout_builder(request, mesh=mesh, velocity=velocity)
    )
    slices = _local_distribution_slices(
        process_context,
        mesh=mesh,
        species_count=len(request.run.species),
        velocity=velocity,
    )
    active_policies = resolve_execution_policies(request.policies, model=static_model)
    fused_initial_broadcast = bool(active_policies.sharding.fused_initial_broadcast)
    if request.sharding == "phi_species" and process_context is None:
        if device_sharding is not None:
            placement = device_sharding
        elif request.rz_partitions > 1:
            from genejax.backend.jax.rz import RZSharding

            placement = RZSharding.from_request(request, static_model)
        else:
            from genejax.backend.jax.phi_species import PhiSpeciesSharding

            placement = PhiSpeciesSharding.build(
                phi_parts=request.phi_partitions,
                species_parts=request.species_partitions,
                species_count=len(request.run.species),
                n_phi=int(mesh["n_phi"]),
                mu_parts=request.mu_partitions,
                n_mu=int(velocity.mu.size),
                vp_parts=request.vp_partitions,
                n_vp=int(velocity.vp.size),
                transport_policy=active_policies.sharding,
            )
        packed_mesh_size = (placement.rz_plan.packed_size if request.rz_partitions > 1 else int(mesh["n_mesh"]))
        shape = (int(mesh["n_phi"]), len(request.run.species), packed_mesh_size,
                 int(velocity.vp.size), int(velocity.mu.size))
        def local_initial(index):
            # Reuse existing local initialization, including global noise
            # offsets and the full-species plane neutrality correction.
            extra = {}
            if request.rz_partitions > 1:
                rows = placement.rz_plan.distribution
                rank = (index[2].start or 0) // rows.width
                extra["mesh_rows"] = rows.owned_ids[rank]
            result = _initial_distribution(
                request.run.species, mesh, velocity, request.run,
                phi_start=index[0].start or 0, phi_end=index[0].stop or shape[0],
                species_start=index[1].start or 0, species_end=index[1].stop or shape[1],
                vp_start=index[3].start or 0, vp_end=index[3].stop or shape[3],
                mu_start=index[4].start or 0, mu_end=index[4].stop or shape[4],
                fused_initial_broadcast=fused_initial_broadcast, **extra)
            if request.rz_partitions > 1:
                result = result * rows.owned_valid[rank][None, None, :, None, None]
            return result
        distribution = jax.make_array_from_callback(shape, placement.distribution, local_initial)
    else:
        distribution = _initial_distribution(
            request.run.species,
            mesh,
            velocity,
            request.run,
            fused_initial_broadcast=fused_initial_broadcast,
            **slices,
        )
    field_phi_size = distribution.shape[0] if process_context is not None and process_context.axis == "phi" else int(mesh["n_phi"])
    zero_field = np.zeros((field_phi_size, distribution.shape[2] if request.rz_partitions > 1 else mesh["n_mesh"]), dtype=np.float64)
    state = DynamicState(
        time=0.0,
        step=0,
        distribution=distribution,
        fields=FieldState(phi=zero_field, apar=zero_field, bpar=zero_field, epar=zero_field),
        sharding_layout=layout,
    )
    if process_context is not None:
        assert_process_local_distribution(state, context=process_context)
    return state


def initial_state_source(request: RunRequest) -> str:
    """Return a report label for the initial-state source."""

    return "checkpoint" if request.run.time_loop.start_from_checkpoint else "in_memory_initial_condition"


def restart_storage_mode(request: RunRequest, *, process_context) -> str:
    """Return a report label for restart storage/materialization mode."""

    if not request.run.time_loop.start_from_checkpoint:
        return "none"
    if process_context is None:
        return "global_checkpoint"
    return "sharded_or_legacy_checkpoint_to_process_local"


def default_runtime_layout_for_request(
    request: RunRequest,
    *,
    mesh: dict[str, Any],
    velocity: VelocityGrid,
) -> ShardingLayout:
    """Return the default primary layout for standalone state allocation."""

    axis_sizes = {
        "phi": int(mesh["n_phi"]),
        "species": len(request.run.species),
        "mesh": int(mesh["n_mesh"]),
        "v_parallel": int(velocity.vp.size),
        "mu": int(velocity.mu.size),
    }
    if request.sharding in {"single", "phi_species"}:
        return single_process_layout(axis_sizes)
    if not is_axis_sharded_request(request):
        raise NotImplementedError(f"unsupported sharding mode: {request.sharding!r}")
    parts = int(request.jax_process_count) if request.distributed_backend == "jax" and request.jax_process_count != "auto" else 2
    return primary_axis_layout(
        local_rank_layouts(
            axis_sizes,
            axis=request.sharding,
            parts=parts,
        )[0],
        axis=request.sharding,
    )


def _initial_distribution(
    species: tuple[SpeciesConfig, ...],
    mesh: dict[str, Any],
    velocity: VelocityGrid,
    run: RunConfig | None = None,
    *,
    phi_start: int = 0,
    phi_end: int | None = None,
    species_start: int = 0,
    species_end: int | None = None,
    vp_start: int = 0,
    vp_end: int | None = None,
    mu_start: int = 0,
    mu_end: int | None = None,
    mesh_rows=None,
    fused_initial_broadcast: bool = False,
) -> np.ndarray:
    if run is None:
        raise ValueError("run config is required for current GeneJAX-compatible initialization")
    eq_type = int(run.mesh.equilibrium_type)
    use_canonical = bool(run.initial_condition.use_canonical_maxw) and eq_type in {3, 5}
    canonical_context = (
        _prepare_canonical_context(mesh, run, species=species, velocity=velocity)
        if use_canonical
        else None
    )
    if mesh_rows is not None:
        # Neutrality is pointwise in RZ: retain full velocity quadrature but
        # allocate only this owner's spatial rows. Noise keeps global IDs.
        names = ("rho", "abs_b", "curl_normb_y", "not_in_target", "not_ghost", "not_filler")
        sliced = {key: np.asarray(mesh[key])[:, mesh_rows] for key in names}
        for optional_key in ("R", "psi", "normb_tor", "jacobian"):
            if mesh.get(optional_key) is not None:
                sliced[optional_key] = np.asarray(mesh[optional_key])[:, mesh_rows]
        mesh = {**mesh, **sliced}
        mesh["is_core"] = np.asarray(mesh["is_core"])[mesh_rows]
        if canonical_context is not None:
            canonical_context = {
                **canonical_context,
                "psi_base": canonical_context["psi_base"][mesh_rows],
                "r_coord": canonical_context["r_coord"][mesh_rows],
                "normb_tor": canonical_context["normb_tor"][mesh_rows],
            }
    profile_rho = jnp.asarray(mesh["rho"][0], dtype=jnp.float64)[:, None, None]
    is_core = jnp.asarray(mesh["is_core"], dtype=jnp.float64)
    if eq_type == 3:
        profile_rho = jnp.where(
            is_core[:, None, None] == 0.0,
            1.0,
            profile_rho,
        )
    abs_b = jnp.asarray(mesh["abs_b"][0], dtype=jnp.float64)
    vp = jnp.asarray(velocity.vp, dtype=jnp.float64)
    mu = jnp.asarray(velocity.mu, dtype=jnp.float64)
    if canonical_context is not None:
        psi_base = jnp.asarray(canonical_context["psi_base"], dtype=jnp.float64)
        r_coord = jnp.asarray(canonical_context["r_coord"], dtype=jnp.float64)
        normb_tor = jnp.asarray(canonical_context["normb_tor"], dtype=jnp.float64)
        abs_b_max = jnp.asarray(canonical_context["abs_b_max"], dtype=jnp.float64)
        psi_lo = jnp.asarray(canonical_context["psi_lo"], dtype=jnp.float64)
        psi_up = jnp.asarray(canonical_context["psi_up"], dtype=jnp.float64)
    distributions = []
    for item in species:
        if item.dist_initial_type not in {"maxw", "maxwellian"}:
            raise ValueError(f"unsupported initial distribution type: {item.dist_initial_type!r}")
        if not item.is_isotropic:
            raise ValueError("runtime initialization only supports isotropic Maxwellians")
        if canonical_context is not None:
            prefac = jnp.asarray(_canonical_species_prefac(item, run), dtype=jnp.float64)
            distributions.append(
                _canonical_maxwellian_species_jax(
                    psi_base=psi_base,
                    r_coord=r_coord,
                    abs_b=abs_b,
                    normb_tor=normb_tor,
                    is_core=is_core,
                    vp=vp,
                    mu=mu,
                    abs_b_max=abs_b_max,
                    prefac=prefac,
                    psi_lo=psi_lo,
                    psi_up=psi_up,
                    item=item,
                    clamp_sol=eq_type == 3,
                )
            )
        else:
            density = _profile_values_jax(item, profile_rho, kind="density")
            temperature = _profile_values_jax(item, profile_rho, kind="temperature")
            distributions.append(
                _maxwellian_distribution_jax(
                    density=density,
                    temperature=temperature,
                    abs_b=abs_b,
                    vp=vp,
                    mu=mu,
                    temp_scaling=float(item.temp_scaling),
                )
            )
    f_plane = _apply_quasineutrality_correction_jax(distributions, species, mesh, velocity, run)
    if phi_end is None:
        phi_end = int(mesh["n_phi"])
    if species_end is None:
        species_end = len(species)
    if vp_end is None:
        vp_end = int(velocity.vp.size)
    if mu_end is None:
        mu_end = int(velocity.mu.size)
    f_plane = f_plane[
        int(species_start) : int(species_end),
        :,
        int(vp_start) : int(vp_end),
        int(mu_start) : int(mu_end),
    ]
    local_n_phi = int(phi_end) - int(phi_start)
    if local_n_phi <= 0:
        raise ValueError("local phi slice must contain at least one plane")
    fused_initial = fused_initial_broadcast and _uses_deterministic_initial_noise(run)
    f = f_plane if fused_initial else jnp.broadcast_to(f_plane[None, ...], (local_n_phi,) + f_plane.shape)
    if _uses_deterministic_initial_noise(run):
        f = _apply_full_toroidal_deterministic_noise_jax(
            f,
            mesh,
            run,
            phi_start=phi_start,
            species_start=species_start,
            vp_start=vp_start,
            mu_start=mu_start,
            mesh_rows=mesh_rows,
            broadcast_n_phi=local_n_phi if fused_initial else None,
        )
    return np.asarray(f, dtype=np.float64)


def _canonical_species_prefac(item: SpeciesConfig, run: RunConfig) -> float:
    return (
        float(run.normalization.rho_ref)
        / float(run.normalization.l_ref)
        / float(item.charge)
        * float(np.sqrt(2.0 * float(item.mass) * float(item.temp_scaling)))
    )


def _resolve_abs_b_max(mesh: dict[str, Any]) -> float:
    if mesh.get("abs_b_max") is not None:
        return float(mesh["abs_b_max"])
    abs_b = np.asarray(mesh["abs_b"], dtype=np.float64)
    if mesh.get("not_filler") is not None:
        not_filler = np.asarray(mesh["not_filler"], dtype=np.float64)
        valid = abs_b[not_filler == 1.0]
        return float(np.max(valid)) if valid.size > 0 else 0.0
    return float(np.max(abs_b)) if abs_b.size > 0 else 0.0


def _prepare_canonical_context(
    mesh: dict[str, Any],
    run: RunConfig,
    *,
    species: tuple[SpeciesConfig, ...],
    velocity: VelocityGrid,
) -> dict[str, Any]:
    """Prepare global canonical-flux inputs matching GENE-X mesh_5d_magfield_s."""
    eq_type = int(run.mesh.equilibrium_type)
    psi_raw_buf = mesh.get("psi")
    if psi_raw_buf is None:
        raise ValueError("canonical Maxwellian initialization requires magnetic_field/psi in mesh")
    r_source = mesh.get("R") if mesh.get("R") is not None else mesh.get("jacobian")
    if r_source is None:
        raise ValueError("canonical Maxwellian initialization requires RZ_grid/R or jacobian in mesh")
    normb_tor_source = mesh.get("normb_tor")
    if normb_tor_source is None:
        raise ValueError("canonical Maxwellian initialization requires magnetic_field/normb_tor in mesh")

    psi_dump_norm_fac = 2.0 * np.pi * float(run.normalization.l_ref) ** 2 * float(run.normalization.b_ref)
    abs_b_max = _resolve_abs_b_max(mesh)
    r_coord = np.asarray(r_source[0], dtype=np.float64)
    normb_tor = np.asarray(normb_tor_source[0], dtype=np.float64)
    psi_buf = np.asarray(psi_raw_buf[0], dtype=np.float64)

    if eq_type == 3:
        psi_norm_fac = mesh.get("psi_norm_fac")
        psi_lo = mesh.get("psi_lo")
        psi_up = mesh.get("psi_up")
        if psi_norm_fac is None or psi_lo is None or psi_up is None:
            raise ValueError(
                "canonical Maxwellian initialization for numerical equilibrium requires "
                "psi_norm_fac, psi_lo, and psi_up attributes in magnetic_field"
            )
        psi_norm_fac = float(psi_norm_fac)
        psi_lo = float(psi_lo)
        psi_up = float(psi_up)
        if psi_norm_fac == 0.0:
            raise ValueError("magnetic_field attribute psi_norm_fac must be nonzero")
        if psi_up == psi_lo:
            raise ValueError("magnetic_field attributes psi_lo and psi_up must differ")
        psi_base = psi_buf * (psi_dump_norm_fac / psi_norm_fac)
    else:
        psi_norm_fac = (
            float(mesh["psi_norm_fac"])
            if mesh.get("psi_norm_fac") is not None
            else psi_dump_norm_fac
        )
        if psi_norm_fac == 0.0:
            raise ValueError("magnetic_field attribute psi_norm_fac must be nonzero")
        psi_base = psi_buf * (psi_dump_norm_fac / psi_norm_fac)
        if mesh.get("psi_lo") is not None and mesh.get("psi_up") is not None:
            psi_lo = float(mesh["psi_lo"])
            psi_up = float(mesh["psi_up"])
        else:
            abs_b_full = jnp.asarray(mesh["abs_b"][0], dtype=jnp.float64)
            vp_full = jnp.asarray(velocity.vp, dtype=jnp.float64)
            mu_full = jnp.asarray(velocity.mu, dtype=jnp.float64)
            psi_base_j = jnp.asarray(psi_base, dtype=jnp.float64)
            r_j = jnp.asarray(r_coord, dtype=jnp.float64)
            nb_j = jnp.asarray(normb_tor, dtype=jnp.float64)
            psi_lo = np.inf
            psi_up = -np.inf
            for item in species:
                psi_c = _canonical_psi_jax(
                    psi_base=psi_base_j,
                    r_coord=r_j,
                    abs_b=abs_b_full,
                    normb_tor=nb_j,
                    vp=vp_full,
                    mu=mu_full,
                    abs_b_max=jnp.asarray(abs_b_max, dtype=jnp.float64),
                    prefac=jnp.asarray(_canonical_species_prefac(item, run), dtype=jnp.float64),
                )
                psi_lo = min(psi_lo, float(jnp.min(psi_c)))
                psi_up = max(psi_up, float(jnp.max(psi_c)))
        if psi_up == psi_lo:
            raise ValueError("canonical psi bounds psi_lo and psi_up must differ")

    return {
        "psi_base": psi_base,
        "r_coord": r_coord,
        "normb_tor": normb_tor,
        "abs_b_max": abs_b_max,
        "psi_lo": psi_lo,
        "psi_up": psi_up,
    }


def _canonical_psi_jax(
    *,
    psi_base,
    r_coord,
    abs_b,
    normb_tor,
    vp,
    mu,
    abs_b_max,
    prefac,
):
    """Canonical poloidal flux psi_c(mesh, vp, mu), matching GENE-X mesh_5d_magfield_s."""
    energy_diff = (
        vp[None, :, None] * vp[None, :, None]
        + mu[None, None, :] * (abs_b[:, None, None] - abs_b_max)
    )
    # Match Fortran SIGN(1.0_GP, vp): +1 for vp >= 0, -1 for vp < 0.
    vp_sign = jnp.where(vp < 0.0, -1.0, 1.0)
    vp_bar = jnp.where(
        energy_diff > 0.0,
        vp_sign[None, :, None] * jnp.sqrt(jnp.maximum(energy_diff, 0.0)),
        0.0,
    )
    psi_corr = prefac * (
        normb_tor[:, None, None] * r_coord[:, None, None] * vp[None, :, None] - vp_bar
    )
    return psi_base[:, None, None] + psi_corr


def _canonical_rho_jax(*, canonical_psi, psi_lo, psi_up):
    """Canonical flux-surface label rho_c from canonical_psi, matching GENE-X."""
    rho_sq = (canonical_psi - psi_lo) / (psi_up - psi_lo)
    return jnp.where(rho_sq > 0.0, jnp.sqrt(jnp.maximum(rho_sq, 0.0)), 0.0)


@partial(jax.jit, static_argnames=("item", "clamp_sol"))
def _canonical_maxwellian_species_jax(
    *,
    psi_base,
    r_coord,
    abs_b,
    normb_tor,
    is_core,
    vp,
    mu,
    abs_b_max,
    prefac,
    psi_lo,
    psi_up,
    item: SpeciesConfig,
    clamp_sol: bool,
):
    canonical_psi = _canonical_psi_jax(
        psi_base=psi_base,
        r_coord=r_coord,
        abs_b=abs_b,
        normb_tor=normb_tor,
        vp=vp,
        mu=mu,
        abs_b_max=abs_b_max,
        prefac=prefac,
    )
    rho = _canonical_rho_jax(canonical_psi=canonical_psi, psi_lo=psi_lo, psi_up=psi_up)
    if clamp_sol:
        rho = jnp.where(is_core[:, None, None] == 0.0, 1.0, rho)
    density = _profile_values_jax(item, rho, kind="density")
    temperature = _profile_values_jax(item, rho, kind="temperature")
    return _maxwellian_distribution_jax(
        density=density,
        temperature=temperature,
        abs_b=abs_b,
        vp=vp,
        mu=mu,
        temp_scaling=float(item.temp_scaling),
    )


def _maxwellian_distribution_jax(
    *,
    density,
    temperature,
    abs_b,
    vp,
    mu,
    temp_scaling: float,
):
    temp = jnp.maximum(temperature / jnp.asarray(temp_scaling, dtype=jnp.float64), jnp.asarray(1.0e-300, dtype=jnp.float64))
    kernel = vp[None, :, None] * vp[None, :, None] + abs_b[:, None, None] * mu[None, None, :]
    return density * (jnp.pi * temp) ** -1.5 * jnp.exp(-kernel / temp)


def _profile_values_jax(species: SpeciesConfig, rho, *, kind: str):
    profile = species.profile
    if profile is None:
        return jnp.ones_like(rho, dtype=jnp.float64)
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
        return jnp.full_like(rho, float(uniform))
    if profile_type != "sine":
        raise ValueError(f"unsupported {kind} profile type: {profile_type!r}")
    rho_min = jnp.asarray(float(sine.rho_min), dtype=jnp.float64)
    rho_max = jnp.asarray(float(sine.rho_max), dtype=jnp.float64)
    amp_min = jnp.asarray(float(sine.amp_min), dtype=jnp.float64)
    amp_max = jnp.asarray(float(sine.amp_max), dtype=jnp.float64)
    midpoint = 0.5 * (amp_max + amp_min)
    amplitude = amp_max - midpoint
    phase_scale = jnp.pi / (rho_max - rho_min)
    phase_shift = 0.5 * jnp.pi - phase_scale * rho_min
    transition = amplitude * jnp.sin(phase_scale * rho + phase_shift) + midpoint
    sine_values = jnp.where(rho >= rho_max, amp_min, jnp.where(rho <= rho_min, amp_max, transition))
    uniform_values = jnp.full_like(rho, float(uniform))
    return jnp.where(profile_type == "uniform", uniform_values, sine_values)


def _apply_quasineutrality_correction_jax(
    distributions: list,
    species: tuple[SpeciesConfig, ...],
    mesh: dict[str, Any],
    velocity: VelocityGrid,
    run: RunConfig,
):
    f = jnp.stack(distributions, axis=0)
    charge = jnp.asarray([float(item.charge) for item in species], dtype=jnp.float64)
    abs_b = jnp.asarray(mesh["abs_b"][0], dtype=jnp.float64)
    curl_normb_y = jnp.asarray(mesh["curl_normb_y"][0], dtype=jnp.float64)
    prefac_bps = jnp.asarray(
        [
            np.sqrt(2.0 * float(item.mass) * float(item.temp_scaling))
            * float(run.normalization.rho_ref)
            / (float(item.charge) * float(run.normalization.l_ref))
            for item in species
        ],
        dtype=jnp.float64,
    )
    weights = jnp.asarray(velocity.vp_weights, dtype=jnp.float64)[:, None] * jnp.asarray(
        velocity.mu_weights,
        dtype=jnp.float64,
    )[None, :]
    weights = jnp.pi * weights
    moment_weights = jnp.stack(
        [
            weights,
            weights * jnp.asarray(velocity.vp, dtype=jnp.float64)[:, None],
        ],
        axis=0,
    )
    moments = jnp.einsum("smvl,kvl->smk", f, moment_weights, optimize=True)
    moment_0 = moments[..., 0]
    moment_vp = moments[..., 1]
    charge_moment = (
        abs_b[None, :] * moment_0 + prefac_bps[:, None] * curl_normb_y[None, :] * moment_vp
    ) * jnp.abs(charge[:, None])
    electron_mask = charge == -1.0
    ion_charge_density = jnp.sum(jnp.where(electron_mask[:, None], 0.0, charge_moment), axis=0)
    electron_charge_density = jnp.sum(jnp.where(electron_mask[:, None], charge_moment, 0.0), axis=0)
    ratio = jnp.where(
        electron_charge_density > jnp.finfo(jnp.float64).eps,
        ion_charge_density / electron_charge_density,
        1.0,
    )
    return jnp.where(electron_mask[:, None, None, None], f * ratio[None, :, None, None], f)


def _apply_full_toroidal_deterministic_noise_jax(
    f,
    mesh: dict[str, Any],
    run: RunConfig,
    *,
    phi_start: int = 0,
    species_start: int = 0,
    vp_start: int = 0,
    mu_start: int = 0,
    mesh_rows=None,
    broadcast_n_phi=None,
):
    noise_level = float(run.initial_condition.noise_level)
    if noise_level == 0.0:
        return f if broadcast_n_phi is None else jnp.broadcast_to(f[None], (broadcast_n_phi,*f.shape))
    mask = jnp.asarray(mesh["not_in_target"][0] * mesh["not_ghost"][0] * mesh["not_filler"][0], dtype=jnp.float64)
    if broadcast_n_phi is not None:
        return _fused_initial_broadcast(f,mask,int(run.initial_condition.noise_seed),noise_level,
                                       phi_start,species_start,vp_start,mu_start,mesh_rows,
                                       n_phi=broadcast_n_phi)
    return _fused_deterministic_noise(f, mask, int(run.initial_condition.noise_seed), noise_level,
                                    phi_start, species_start, vp_start, mu_start, mesh_rows)


@jax.jit
def _fused_deterministic_noise(f, mask, noise_seed, noise_level,
                             phi_start, species_start, vp_start, mu_start, mesh_rows=None):
    """Fuse RNG arithmetic without materializing full-size temporary arrays."""
    n_phi, n_sp, n_mesh, n_vp, n_mu = f.shape
    seed = jnp.asarray(noise_seed, dtype=jnp.int64)
    species = (jnp.arange(n_sp, dtype=jnp.int64) + species_start + 1)[
        None, :, None, None, None
    ]
    phi = (jnp.arange(n_phi, dtype=jnp.int64) + phi_start + 1)[:, None, None, None, None]
    ids = jnp.arange(n_mesh, dtype=jnp.int64) if mesh_rows is None else jnp.asarray(mesh_rows, dtype=jnp.int64)
    point = (ids + 1)[None, None, :, None, None]
    vp = (jnp.arange(n_vp, dtype=jnp.int64) + vp_start + 1)[None, None, None, :, None]
    mu = (jnp.arange(n_mu, dtype=jnp.int64) + mu_start + 1)[None, None, None, None, :]
    key = seed + species * 1000003 + phi * 10007 + point * 101 + vp * 17 + mu
    random_int = jnp.mod(key * 1103515245 + 12345, 2147483648)
    noise = random_int.astype(jnp.float64) / jnp.asarray(2147483648.0, dtype=jnp.float64)
    mask = mask[None, None, :, None, None]
    return f * (1.0 + jnp.asarray(noise_level, dtype=jnp.float64) * noise * mask)


@partial(jax.jit, static_argnames=('n_phi',))
def _fused_initial_broadcast(plane,mask,noise_seed,noise_level,
                             phi_start,species_start,vp_start,mu_start,mesh_rows=None,*,n_phi):
    """Construct one full owned block, without first materializing its broadcast."""
    f = jnp.broadcast_to(plane[None],(n_phi,*plane.shape))
    return _fused_deterministic_noise(f,mask,noise_seed,noise_level,
                                    phi_start,species_start,vp_start,mu_start,mesh_rows)


def _uses_deterministic_initial_noise(run: RunConfig) -> bool:
    return str(run.initial_condition.initial_perturbation).strip().lower() in {"deterministic_noise", "noise"}


def _local_distribution_slices(
    process_context,
    *,
    mesh: dict[str, Any],
    species_count: int,
    velocity: VelocityGrid,
) -> dict[str, int]:
    slices = {
        "phi_start": 0,
        "phi_end": int(mesh["n_phi"]),
        "species_start": 0,
        "species_end": int(species_count),
        "vp_start": 0,
        "vp_end": int(velocity.vp.size),
        "mu_start": 0,
        "mu_end": int(velocity.mu.size),
    }
    if process_context is None:
        return slices
    key = _slice_key_for_axis(process_context.axis)
    partition = process_context.local_layout.axis(process_context.axis)
    slices[f"{key}_start"] = int(partition.local_start)
    slices[f"{key}_end"] = int(partition.local_end)
    return slices


def _slice_key_for_axis(axis: str) -> str:
    if axis == "v_parallel":
        return "vp"
    return axis


def _restart_state_from_request(
    request: RunRequest,
    static_model: StaticModel,
    *,
    layout_builder: LayoutBuilder,
    process_context=None,
) -> DynamicState | None:
    if not request.run.time_loop.start_from_checkpoint:
        return None
    if request.restart_dir is None:
        raise ValueError("start_from_checkpoint requires restart_dir")
    mesh = static_model.mesh
    velocity = static_model.velocity_grid
    if process_context is not None:
        layout = process_context.local_layout
        partition = layout.axis(process_context.axis)
        sharded_checkpoint = _resolve_sharded_restart_checkpoint(request.restart_dir, process_index=process_context.process_index)
        if sharded_checkpoint is not None:
            distribution, time, step = _read_checkpoint_netcdf(
                sharded_checkpoint,
                steps_checkpoint=request.run.time_loop.steps_checkpoint,
            )
        else:
            checkpoint = _resolve_restart_checkpoint(request.restart_dir)
            distribution, time, step = _read_checkpoint_netcdf(
                checkpoint,
                steps_checkpoint=request.run.time_loop.steps_checkpoint,
                axis_slice=(process_context.axis, int(partition.local_start), int(partition.local_end)),
            )
        n_phi_local = int(distribution.shape[0])
    else:
        checkpoint = _resolve_restart_checkpoint(request.restart_dir)
        distribution, time, step = _read_checkpoint_netcdf(checkpoint, steps_checkpoint=request.run.time_loop.steps_checkpoint)
        layout = layout_builder(request, mesh=mesh, velocity=velocity)
        n_phi_local = int(mesh["n_phi"])
    zero_field = np.zeros((n_phi_local, mesh["n_mesh"]), dtype=np.float64)
    return DynamicState(
        time=float(time),
        step=int(step),
        distribution=distribution,
        fields=FieldState(phi=zero_field, apar=zero_field, bpar=zero_field, epar=zero_field),
        sharding_layout=layout,
    )


def _resolve_restart_checkpoint(restart_dir: Path) -> Path:
    path = Path(restart_dir)
    if path.is_file():
        return path
    candidates = sorted(path.glob("part_*/checkpoint_1.nc"))
    if candidates:
        return candidates[-1]
    checkpoint = path / "checkpoint_1.nc"
    if checkpoint.exists():
        return checkpoint
    raise FileNotFoundError(f"restart checkpoint not found under {path}")


def _resolve_sharded_restart_checkpoint(restart_dir: Path, *, process_index: int) -> Path | None:
    path = Path(restart_dir)
    rank_dir = path / f"rank_{int(process_index):05d}"
    if rank_dir.is_dir():
        candidates = sorted(rank_dir.glob("part_*/checkpoint_1.nc"))
        if candidates:
            return candidates[-1]
        checkpoint = rank_dir / "checkpoint_1.nc"
        if checkpoint.exists():
            return checkpoint
    candidates = sorted(path.glob(f"part_*/checkpoint_rank_{int(process_index):05d}.nc"))
    if candidates:
        return candidates[-1]
    return None


def _read_checkpoint_netcdf(
    path: Path,
    *,
    steps_checkpoint: int,
    axis_slice: tuple[str, int, int] | None = None,
) -> tuple[np.ndarray, float, int]:
    with Dataset(path) as ds:
        if axis_slice is None:
            raw = ds["dist_func"][0]
        else:
            axis, start, end = axis_slice
            raw = _read_checkpoint_axis_slice(ds["dist_func"], axis=axis, start=start, end=end)
        distribution = np.asarray(raw, dtype=np.float64).transpose(3, 0, 4, 2, 1)
        time = float(np.asarray(ds["time"][0], dtype=np.float64))
    return distribution, time, _infer_restart_step(path, steps_checkpoint=steps_checkpoint)


def _read_checkpoint_axis_slice(variable, *, axis: str, start: int, end: int):
    start = int(start)
    end = int(end)
    if axis == "phi":
        return variable[0, :, :, :, start:end, :]
    if axis == "species":
        return variable[0, start:end, :, :, :, :]
    if axis == "v_parallel":
        return variable[0, :, :, start:end, :, :]
    if axis == "mu":
        return variable[0, :, start:end, :, :, :]
    raise ValueError(f"unsupported checkpoint sharding axis: {axis!r}")


def _infer_restart_step(path: Path, *, steps_checkpoint: int) -> int:
    part_name = path.parent.name
    if part_name == "part_1":
        return 0
    if not part_name.startswith("part_"):
        return 0
    try:
        part_index = int(part_name.removeprefix("part_"))
    except ValueError:
        return 0
    if steps_checkpoint <= 0:
        return max(part_index - 1, 0)
    return max(part_index - 1, 0) * int(steps_checkpoint)
