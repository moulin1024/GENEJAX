"""JAX collective initial-distribution generation for sharded restarts."""

from __future__ import annotations

import numpy as np

from genejax.io.state import StaticContext
from genejax.workflows.build_restart.sharded import (
    ParallelizationConfig,
    ShardSpec,
    shard_spec_for_rank,
)


def build_initial_distribution_shards_jax_collective(
    context: StaticContext,
    parallel: ParallelizationConfig,
) -> list[tuple[ShardSpec, np.ndarray]]:
    """Build all rank shards with a JAX ``psum`` quasineutrality reduction.

    This local collective path is intended for CPU/GPU device-mesh smoke tests.
    It requires every logical rank shard to be addressable by the current
    process and therefore writes all logical rank shards from one process.
    """

    try:
        import jax
        import jax.numpy as jnp
        from jax import lax

        jax.config.update("jax_enable_x64", True)
    except Exception as exc:
        raise RuntimeError("JAX collective sharded initialization requires jax") from exc

    _validate_supported_context(context)
    devices = jax.devices()
    if len(devices) < parallel.size:
        raise ValueError(f"JAX collective path needs {parallel.size} devices, got {len(devices)}")

    global_shape = (
        int(context.run.mesh.n_points_phi),
        int(context.run.mesh.n_points_sp),
        int(context.equilibrium.mesh_plane.r.size),
        int(context.run.mesh.n_points_vp),
        int(context.run.mesh.n_points_mu),
    )
    specs = [shard_spec_for_rank(rank, parallel, global_shape) for rank in range(parallel.size)]
    local_shapes = {
        (
            spec.phi.stop - spec.phi.start,
            spec.sp.stop - spec.sp.start,
            spec.vp.stop - spec.vp.start,
            spec.mu.stop - spec.mu.start,
        )
        for spec in specs
    }
    if len(local_shapes) != 1:
        raise ValueError("JAX collective path currently requires evenly divisible phi/sp/vp/mu shards")

    n_ranks = parallel.size
    n_phi_loc, n_sp_loc, n_vp_loc, n_mu_loc = next(iter(local_shapes))
    n_mesh = global_shape[2]
    species = tuple(context.run.species)

    phi_indices = np.stack([np.arange(spec.phi.start, spec.phi.stop, dtype=np.int64) for spec in specs])
    sp_indices = np.stack([np.arange(spec.sp.start, spec.sp.stop, dtype=np.int64) for spec in specs])
    vp_indices = np.stack([np.arange(spec.vp.start, spec.vp.stop, dtype=np.int64) for spec in specs])
    mu_indices = np.stack([np.arange(spec.mu.start, spec.mu.stop, dtype=np.int64) for spec in specs])

    charge = np.asarray([item.charge for item in species], dtype=np.float64)
    mass = np.asarray([item.mass for item in species], dtype=np.float64)
    temp_scaling = np.asarray([item.temp_scaling for item in species], dtype=np.float64)
    profile_params = np.asarray([_profile_row(item.profile) for item in species], dtype=np.float64)
    abs_b = np.asarray(context.equilibrium.fields["absB"], dtype=np.float64)
    curl_normb_y = np.asarray(context.equilibrium.derived_geometry["curl_normb_y"], dtype=np.float64)
    is_compute = np.asarray(
        context.metadata.get("mesh_masks", {}).get("is_compute", np.ones(n_mesh)),
        dtype=np.float64,
    )
    profile_rho = _profile_rho(context, n_mesh)
    vp = np.asarray(context.velocity.vp, dtype=np.float64)
    mu = np.asarray(context.velocity.mu, dtype=np.float64)
    vp_weights = np.asarray(context.velocity.vp_weights, dtype=np.float64)
    mu_weights = np.asarray(context.velocity.mu_weights, dtype=np.float64)
    rho_ref = float(context.run.normalization.rho_ref)
    l_ref = float(context.run.normalization.l_ref)
    noise_level = float(context.run.initial_condition.noise_level)
    noise_seed = np.int64(context.run.initial_condition.noise_seed)

    def build_rank(phi_i, sp_i, vp_i, mu_i):
        local_charge = jnp.take(jnp.asarray(charge), sp_i)
        local_mass = jnp.take(jnp.asarray(mass), sp_i)
        local_temp_scaling = jnp.take(jnp.asarray(temp_scaling), sp_i)
        local_profile_params = jnp.take(jnp.asarray(profile_params), sp_i, axis=0)
        local_vp = jnp.take(jnp.asarray(vp), vp_i)
        local_mu = jnp.take(jnp.asarray(mu), mu_i)
        local_vp_weights = jnp.take(jnp.asarray(vp_weights), vp_i)
        local_mu_weights = jnp.take(jnp.asarray(mu_weights), mu_i)

        density = _profile_values(local_profile_params[:, 0:6], jnp.asarray(profile_rho))
        temperature = _profile_values(local_profile_params[:, 6:12], jnp.asarray(profile_rho))
        temp = jnp.maximum(temperature / local_temp_scaling[:, None], 1.0e-300)
        kernel = (
            local_vp[None, None, :, None] * local_vp[None, None, :, None]
            + jnp.asarray(abs_b)[None, :, None, None] * local_mu[None, None, None, :]
        )
        dist_plane = density[:, :, None, None] * (jnp.pi * temp[:, :, None, None]) ** -1.5 * jnp.exp(
            -kernel / temp[:, :, None, None]
        )

        prefac_bps = (
            jnp.sqrt(2.0 * local_mass * local_temp_scaling)
            * float(rho_ref)
            / (local_charge * float(l_ref))
        )
        bps = (
            jnp.asarray(abs_b)[None, :, None, None]
            + prefac_bps[:, None, None, None]
            * local_vp[None, None, :, None]
            * jnp.asarray(curl_normb_y)[None, :, None, None]
        )
        area = (
            jnp.pi
            * local_vp_weights[None, None, :, None]
            * local_mu_weights[None, None, None, :]
            * bps
        )
        charge_moment = jnp.sum(dist_plane * area, axis=(2, 3)) * jnp.abs(local_charge[:, None])
        local_ion = jnp.sum(jnp.where(local_charge[:, None] == -1.0, 0.0, charge_moment), axis=0)
        local_electron = jnp.sum(jnp.where(local_charge[:, None] == -1.0, charge_moment, 0.0), axis=0)
        ion = lax.psum(local_ion, axis_name="rank")
        electron = lax.psum(local_electron, axis_name="rank")
        ratio = jnp.where(electron > jnp.finfo(jnp.float64).eps, ion / electron, 1.0)
        dist_plane = jnp.where(local_charge[:, None, None, None] == -1.0, dist_plane * ratio[None, :, None, None], dist_plane)
        f = jnp.broadcast_to(dist_plane[None, ...], (n_phi_loc, n_sp_loc, n_mesh, n_vp_loc, n_mu_loc))

        if noise_level != 0.0:
            species_axis = sp_i[None, :, None, None, None] + 1
            point_axis = jnp.arange(1, n_mesh + 1, dtype=jnp.int64)[None, None, :, None, None]
            vp_axis = vp_i[None, None, None, :, None] + 1
            mu_axis = mu_i[None, None, None, None, :] + 1
            phi_axis = phi_i[:, None, None, None, None] + 1
            key = (
                noise_seed
                + species_axis * np.int64(1000003)
                + phi_axis * np.int64(10007)
                + point_axis * np.int64(101)
                + vp_axis * np.int64(17)
                + mu_axis
            )
            random_int = jnp.mod(key * np.int64(1103515245) + np.int64(12345), np.int64(2147483648))
            noise = random_int.astype(jnp.float64) / 2147483648.0
            f = f * (1.0 + noise_level * noise * jnp.asarray(is_compute)[None, None, :, None, None])
        return f

    build_rank = jax.pmap(build_rank, axis_name="rank", devices=devices[:n_ranks])
    shards = np.asarray(build_rank(phi_indices, sp_indices, vp_indices, mu_indices))
    return [(spec, np.asarray(shards[index], dtype=np.float64)) for index, spec in enumerate(specs)]


def build_initial_distribution_addressable_shards_jax_global(
    context: StaticContext,
    parallel: ParallelizationConfig,
) -> list[tuple[ShardSpec, np.ndarray]]:
    """Build addressable rank shards on a global JAX mesh with ``shard_map``."""

    try:
        import jax
        import jax.numpy as jnp
        from jax import lax
        from jax.sharding import Mesh, NamedSharding
        from jax.sharding import PartitionSpec as P

        jax.config.update("jax_enable_x64", True)
    except Exception as exc:
        raise RuntimeError("JAX global sharded initialization requires jax") from exc

    _validate_supported_context(context)
    devices = jax.devices()
    if len(devices) < parallel.size:
        raise ValueError(f"JAX global mesh needs {parallel.size} devices, got {len(devices)}")
    if len(devices) != parallel.size:
        devices = devices[: parallel.size]

    mesh = Mesh(np.asarray(devices).reshape(parallel.shape), ("phi", "sp", "vp", "mu"))
    global_shape = (
        int(context.run.mesh.n_points_phi),
        int(context.run.mesh.n_points_sp),
        int(context.equilibrium.mesh_plane.r.size),
        int(context.run.mesh.n_points_vp),
        int(context.run.mesh.n_points_mu),
    )
    specs = [shard_spec_for_rank(rank, parallel, global_shape) for rank in range(parallel.size)]
    _require_even_shards(specs)
    n_mesh = global_shape[2]
    n_phi_loc = specs[0].phi.stop - specs[0].phi.start
    n_sp_loc = specs[0].sp.stop - specs[0].sp.start
    n_vp_loc = specs[0].vp.stop - specs[0].vp.start
    n_mu_loc = specs[0].mu.stop - specs[0].mu.start
    species = tuple(context.run.species)

    phi_indices = jax.device_put(jnp.arange(global_shape[0], dtype=jnp.int64), NamedSharding(mesh, P("phi")))
    sp_indices = jax.device_put(jnp.arange(global_shape[1], dtype=jnp.int64), NamedSharding(mesh, P("sp")))
    vp_indices = jax.device_put(jnp.arange(global_shape[3], dtype=jnp.int64), NamedSharding(mesh, P("vp")))
    mu_indices = jax.device_put(jnp.arange(global_shape[4], dtype=jnp.int64), NamedSharding(mesh, P("mu")))

    charge = np.asarray([item.charge for item in species], dtype=np.float64)
    mass = np.asarray([item.mass for item in species], dtype=np.float64)
    temp_scaling = np.asarray([item.temp_scaling for item in species], dtype=np.float64)
    profile_params = np.asarray([_profile_row(item.profile) for item in species], dtype=np.float64)
    abs_b = np.asarray(context.equilibrium.fields["absB"], dtype=np.float64)
    curl_normb_y = np.asarray(context.equilibrium.derived_geometry["curl_normb_y"], dtype=np.float64)
    is_compute = np.asarray(
        context.metadata.get("mesh_masks", {}).get("is_compute", np.ones(n_mesh)),
        dtype=np.float64,
    )
    profile_rho = _profile_rho(context, n_mesh)
    vp = np.asarray(context.velocity.vp, dtype=np.float64)
    mu = np.asarray(context.velocity.mu, dtype=np.float64)
    vp_weights = np.asarray(context.velocity.vp_weights, dtype=np.float64)
    mu_weights = np.asarray(context.velocity.mu_weights, dtype=np.float64)
    rho_ref = float(context.run.normalization.rho_ref)
    l_ref = float(context.run.normalization.l_ref)
    noise_level = float(context.run.initial_condition.noise_level)
    noise_seed = np.int64(context.run.initial_condition.noise_seed)

    @jax.shard_map(
        mesh=mesh,
        in_specs=(P("phi"), P("sp"), P("vp"), P("mu")),
        out_specs=P("phi", "sp", None, "vp", "mu"),
        axis_names={"phi", "sp", "vp", "mu"},
    )
    def build_rank(phi_i, sp_i, vp_i, mu_i):
        local_charge = jnp.take(jnp.asarray(charge), sp_i)
        local_mass = jnp.take(jnp.asarray(mass), sp_i)
        local_temp_scaling = jnp.take(jnp.asarray(temp_scaling), sp_i)
        local_profile_params = jnp.take(jnp.asarray(profile_params), sp_i, axis=0)
        local_vp = jnp.take(jnp.asarray(vp), vp_i)
        local_mu = jnp.take(jnp.asarray(mu), mu_i)
        local_vp_weights = jnp.take(jnp.asarray(vp_weights), vp_i)
        local_mu_weights = jnp.take(jnp.asarray(mu_weights), mu_i)

        density = _profile_values(local_profile_params[:, 0:6], jnp.asarray(profile_rho))
        temperature = _profile_values(local_profile_params[:, 6:12], jnp.asarray(profile_rho))
        temp = jnp.maximum(temperature / local_temp_scaling[:, None], 1.0e-300)
        kernel = (
            local_vp[None, None, :, None] * local_vp[None, None, :, None]
            + jnp.asarray(abs_b)[None, :, None, None] * local_mu[None, None, None, :]
        )
        dist_plane = density[:, :, None, None] * (jnp.pi * temp[:, :, None, None]) ** -1.5 * jnp.exp(
            -kernel / temp[:, :, None, None]
        )

        prefac_bps = (
            jnp.sqrt(2.0 * local_mass * local_temp_scaling)
            * float(rho_ref)
            / (local_charge * float(l_ref))
        )
        bps = (
            jnp.asarray(abs_b)[None, :, None, None]
            + prefac_bps[:, None, None, None]
            * local_vp[None, None, :, None]
            * jnp.asarray(curl_normb_y)[None, :, None, None]
        )
        area = (
            jnp.pi
            * local_vp_weights[None, None, :, None]
            * local_mu_weights[None, None, None, :]
            * bps
        )
        charge_moment = jnp.sum(dist_plane * area, axis=(2, 3)) * jnp.abs(local_charge[:, None])
        local_ion = jnp.sum(jnp.where(local_charge[:, None] == -1.0, 0.0, charge_moment), axis=0)
        local_electron = jnp.sum(jnp.where(local_charge[:, None] == -1.0, charge_moment, 0.0), axis=0)
        ion = lax.psum(local_ion, axis_name=("sp", "vp", "mu"))
        electron = lax.psum(local_electron, axis_name=("sp", "vp", "mu"))
        ratio = jnp.where(electron > jnp.finfo(jnp.float64).eps, ion / electron, 1.0)
        dist_plane = jnp.where(
            local_charge[:, None, None, None] == -1.0,
            dist_plane * ratio[None, :, None, None],
            dist_plane,
        )
        f = jnp.broadcast_to(dist_plane[None, ...], (n_phi_loc, n_sp_loc, n_mesh, n_vp_loc, n_mu_loc))
        if noise_level != 0.0:
            species_axis = sp_i[None, :, None, None, None] + 1
            point_axis = jnp.arange(1, n_mesh + 1, dtype=jnp.int64)[None, None, :, None, None]
            vp_axis = vp_i[None, None, None, :, None] + 1
            mu_axis = mu_i[None, None, None, None, :] + 1
            phi_axis = phi_i[:, None, None, None, None] + 1
            key = (
                noise_seed
                + species_axis * np.int64(1000003)
                + phi_axis * np.int64(10007)
                + point_axis * np.int64(101)
                + vp_axis * np.int64(17)
                + mu_axis
            )
            random_int = jnp.mod(key * np.int64(1103515245) + np.int64(12345), np.int64(2147483648))
            noise = random_int.astype(jnp.float64) / 2147483648.0
            f = f * (1.0 + noise_level * noise * jnp.asarray(is_compute)[None, None, :, None, None])
        return f

    array = build_rank(phi_indices, sp_indices, vp_indices, mu_indices)
    by_slices = {_array_index_key_from_spec(spec, global_shape): spec for spec in specs}
    out: list[tuple[ShardSpec, np.ndarray]] = []
    for shard in array.addressable_shards:
        key = tuple(
            _canonical_slice_pair(item, global_shape[dim])
            for dim, item in enumerate(shard.index)
        )
        spec = by_slices[key]
        out.append((spec, np.asarray(shard.data, dtype=np.float64)))
    return sorted(out, key=lambda item: item[0].rank)


def _validate_supported_context(context: StaticContext) -> None:
    if bool(context.run.initial_condition.use_canonical_maxw):
        raise ValueError("JAX collective sharded initialization does not yet support canonical Maxwellian")
    for item in context.run.species:
        if item.dist_initial_type not in {"maxw", "maxwellian"}:
            raise ValueError(f"unsupported initial distribution type: {item.dist_initial_type!r}")
        if not item.is_isotropic:
            raise ValueError("JAX collective sharded initialization only supports isotropic Maxwellians")
        _validate_supported_profile(item.profile)


def _validate_supported_profile(profile) -> None:
    if profile is None:
        return
    if profile.density_type not in {"uniform", "sine"}:
        raise ValueError(f"unsupported density profile type: {profile.density_type!r}")
    if profile.temperature_type not in {"uniform", "sine"}:
        raise ValueError(f"unsupported temperature profile type: {profile.temperature_type!r}")


def _profile_row(profile) -> list[float]:
    if profile is None:
        return [
            0.0,
            1.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            1.0,
            0.0,
            0.0,
        ]
    _validate_supported_profile(profile)
    return [
        0.0 if profile.density_type == "uniform" else 1.0,
        float(profile.density),
        float(profile.density_sine.rho_min),
        float(profile.density_sine.rho_max),
        float(profile.density_sine.amp_min),
        float(profile.density_sine.amp_max),
        0.0 if profile.temperature_type == "uniform" else 1.0,
        float(profile.temperature),
        float(profile.temperature_sine.rho_min),
        float(profile.temperature_sine.rho_max),
        float(profile.temperature_sine.amp_min),
        float(profile.temperature_sine.amp_max),
    ]


def _profile_rho(context: StaticContext, n_mesh: int) -> np.ndarray:
    profile_rho = np.asarray(context.equilibrium.fields["rho"], dtype=np.float64)
    mesh_masks = context.metadata.get("mesh_masks", {})
    is_core = mesh_masks.get("is_core")
    if is_core is not None and int(context.run.mesh.equilibrium_type) == 3:
        return np.where(np.asarray(is_core, dtype=np.float64) == 0.0, 1.0, profile_rho)
    if profile_rho.shape != (n_mesh,):
        raise ValueError(f"profile rho shape {profile_rho.shape} does not match n_mesh={n_mesh}")
    return profile_rho


def _profile_values(params, rho):
    import jax.numpy as jnp

    profile_type = params[:, 0, None]
    uniform = params[:, 1, None]
    rho_min = params[:, 2, None]
    rho_max = params[:, 3, None]
    amp_min = params[:, 4, None]
    amp_max = params[:, 5, None]
    rho = rho[None, :]
    midpoint = 0.5 * (amp_max + amp_min)
    amplitude = amp_max - midpoint
    phase_scale = jnp.pi / (rho_max - rho_min)
    phase_shift = 0.5 * jnp.pi - phase_scale * rho_min
    transition = amplitude * jnp.sin(phase_scale * rho + phase_shift) + midpoint
    sine_values = jnp.where(rho >= rho_max, amp_min, jnp.where(rho <= rho_min, amp_max, transition))
    uniform_values = jnp.full_like(sine_values, uniform)
    return jnp.where(profile_type == 0.0, uniform_values, sine_values)


def _require_even_shards(specs: list[ShardSpec]) -> None:
    local_shapes = {
        (
            spec.phi.stop - spec.phi.start,
            spec.sp.stop - spec.sp.start,
            spec.vp.stop - spec.vp.start,
            spec.mu.stop - spec.mu.start,
        )
        for spec in specs
    }
    if len(local_shapes) != 1:
        raise ValueError("JAX global sharded initialization currently requires evenly divisible phi/sp/vp/mu shards")


def _array_index_key_from_spec(
    spec: ShardSpec,
    global_shape: tuple[int, int, int, int, int],
) -> tuple[tuple[int | None, int | None], ...]:
    return (
        (spec.phi.start, spec.phi.stop),
        (spec.sp.start, spec.sp.stop),
        (0, global_shape[2]),
        (spec.vp.start, spec.vp.stop),
        (spec.mu.start, spec.mu.stop),
    )


def _canonical_slice_pair(value: slice, size: int) -> tuple[int | None, int | None]:
    if value.start is None and value.stop is None:
        return (0, int(size))
    return (value.start, value.stop)
