"""Initial-state and restart allocation for run workflows."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
from netCDF4 import Dataset

from genejax_refactor.io.state import RunConfig, SpeciesConfig, VelocityGrid
from genejax_refactor.model import StaticModel
from genejax_refactor.runtime.materialization import (
    assert_process_local_distribution,
    local_rank_layouts,
    primary_axis_layout,
)
from genejax_refactor.sharding import ShardingLayout, single_process_layout
from genejax_refactor.state import DynamicState, FieldState
from genejax_refactor.workflows.request import RunRequest, is_axis_sharded_request

LayoutBuilder = Callable[[RunRequest, dict[str, Any], VelocityGrid], ShardingLayout]


def allocate_initial_state_from_request(
    request: RunRequest,
    static_model: StaticModel,
    *,
    layout_builder: LayoutBuilder | None = None,
    process_context=None,
) -> DynamicState:
    """Allocate a real numeric initial state for the run path."""

    layout_builder = default_runtime_layout_for_request if layout_builder is None else layout_builder
    mesh = static_model.mesh
    velocity = static_model.velocity_grid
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
    distribution = _initial_distribution(
        request.run.species,
        mesh,
        velocity,
        request.run,
        **slices,
    )
    field_phi_size = distribution.shape[0] if process_context is not None and process_context.axis == "phi" else int(mesh["n_phi"])
    zero_field = np.zeros((field_phi_size, mesh["n_mesh"]), dtype=np.float64)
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
    if request.sharding == "single":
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
) -> np.ndarray:
    if run is None:
        raise ValueError("run config is required for current GeneJAX-compatible initialization")
    profile_rho = _profile_rho_jax(mesh, run)
    abs_b = jnp.asarray(mesh["abs_b"][0], dtype=jnp.float64)
    vp = jnp.asarray(velocity.vp, dtype=jnp.float64)
    mu = jnp.asarray(velocity.mu, dtype=jnp.float64)
    distributions = []
    for item in species:
        if item.dist_initial_type not in {"maxw", "maxwellian"}:
            raise ValueError(f"unsupported initial distribution type: {item.dist_initial_type!r}")
        if not item.is_isotropic:
            raise ValueError("runtime initialization only supports isotropic Maxwellians")
        if run.initial_condition.use_canonical_maxw:
            rho = _canonical_rho_for_species_jax(item, mesh, velocity, run)
        else:
            rho = profile_rho
        density = _profile_values_jax(item, rho, kind="density")
        temperature = _profile_values_jax(item, rho, kind="temperature")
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
    f = jnp.broadcast_to(f_plane[None, ...], (local_n_phi,) + f_plane.shape)
    if _uses_deterministic_initial_noise(run):
        f = _apply_full_toroidal_deterministic_noise_jax(
            f,
            mesh,
            run,
            phi_start=phi_start,
            species_start=species_start,
            vp_start=vp_start,
            mu_start=mu_start,
        )
    return np.asarray(f, dtype=np.float64)


def _profile_rho_jax(mesh: dict[str, Any], run: RunConfig):
    profile_rho = jnp.asarray(mesh["rho"][0], dtype=jnp.float64)[:, None, None]
    if int(run.mesh.equilibrium_type) != 3:
        return profile_rho
    return jnp.where(
        jnp.asarray(mesh["is_core"], dtype=jnp.float64)[:, None, None] == 0.0,
        1.0,
        profile_rho,
    )


def _canonical_rho_for_species_jax(
    species: SpeciesConfig,
    mesh: dict[str, Any],
    velocity: VelocityGrid,
    run: RunConfig,
):
    charge = float(species.charge)
    if charge == 0.0:
        raise ValueError("canonical Maxwellian requires non-zero species charge")

    vp = jnp.asarray(velocity.vp, dtype=jnp.float64)
    mu = jnp.asarray(velocity.mu, dtype=jnp.float64)
    abs_b = jnp.asarray(mesh["abs_b"][0], dtype=jnp.float64)
    abs_b_max = mesh.get("abs_b_max")
    if abs_b_max is None:
        abs_b_max = jnp.max(abs_b)
    else:
        abs_b_max = jnp.asarray(float(abs_b_max), dtype=jnp.float64)
    energy_diff = vp[None, :, None] ** 2 + mu[None, None, :] * (abs_b[:, None, None] - abs_b_max)
    vp_bar = jnp.sign(vp)[None, :, None] * jnp.sqrt(jnp.maximum(energy_diff, 0.0))

    prefac = (
        float(run.normalization.rho_ref)
        / float(run.normalization.l_ref)
        / charge
        * np.sqrt(2.0 * float(species.mass) * float(species.temp_scaling))
    )
    normb_tor_times_r = jnp.asarray(mesh["normb_tor"][0], dtype=jnp.float64) * jnp.asarray(
        mesh["r"][0],
        dtype=jnp.float64,
    )
    psi_c = jnp.asarray(mesh["psi"][0], dtype=jnp.float64)[:, None, None] + jnp.asarray(
        prefac,
        dtype=jnp.float64,
    ) * (normb_tor_times_r[:, None, None] * vp[None, :, None] - vp_bar)

    psi_lo = jnp.asarray(float(mesh.get("psi_lo", 0.0)), dtype=jnp.float64)
    psi_up = jnp.asarray(float(mesh.get("psi_up", 1.0)), dtype=jnp.float64)
    rho2 = (psi_c - psi_lo) / (psi_up - psi_lo)
    rho = jnp.sqrt(jnp.maximum(rho2, 0.0))
    outside_core = jnp.asarray(mesh["is_core"], dtype=jnp.float64) == 0.0
    return jnp.where(outside_core[:, None, None], 1.0, rho)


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
):
    noise_level = float(run.initial_condition.noise_level)
    if noise_level == 0.0:
        return f
    n_phi, n_sp, n_mesh, n_vp, n_mu = f.shape
    seed = jnp.asarray(int(run.initial_condition.noise_seed), dtype=jnp.int64)
    species = jnp.arange(int(species_start) + 1, int(species_start) + n_sp + 1, dtype=jnp.int64)[
        None, :, None, None, None
    ]
    phi = jnp.arange(int(phi_start) + 1, int(phi_start) + n_phi + 1, dtype=jnp.int64)[:, None, None, None, None]
    point = jnp.arange(1, n_mesh + 1, dtype=jnp.int64)[None, None, :, None, None]
    vp = jnp.arange(int(vp_start) + 1, int(vp_start) + n_vp + 1, dtype=jnp.int64)[None, None, None, :, None]
    mu = jnp.arange(int(mu_start) + 1, int(mu_start) + n_mu + 1, dtype=jnp.int64)[None, None, None, None, :]
    key = seed + species * 1000003 + phi * 10007 + point * 101 + vp * 17 + mu
    random_int = jnp.mod(key * 1103515245 + 12345, 2147483648)
    noise = random_int.astype(jnp.float64) / jnp.asarray(2147483648.0, dtype=jnp.float64)
    mask = jnp.asarray(mesh["not_in_target"][0] * mesh["not_ghost"][0] * mesh["not_filler"][0], dtype=jnp.float64)[
        None, None, :, None, None
    ]
    return f * (1.0 + jnp.asarray(noise_level, dtype=jnp.float64) * noise * mask)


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
