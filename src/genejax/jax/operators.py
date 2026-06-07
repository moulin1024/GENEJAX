"""Array-in/array-out JAX operators for the JAX-first runtime."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from genejax.numerics.gmg_linear_solves import (
    structured_tiles_to_compressed_fields,
)
from genejax.numerics.velocity_space import (
    COLLISION_MOMENT_BASIS,
    FIELD_MOMENT_BASIS,
    GYRO_VP_MOMENT_BASIS,
    PHI_SPECIES_MESH_VP_MU,
    PLANE_SPECIES_MESH_VP_MU,
    make_velocity_quadrature,
    reduce_species_velocity,
    velocity_moment_weights,
    velocity_moments,
)

from .array_ops import (
    CENTERED_4TH_OFFSETS,
    centered_derivative_4th,
    hyperdiffusion_4th,
    shifted_derivative_reduction,
    shifted_hyperdiffusion_reduction,
    vp_shift_slices,
)
from .phi_sharding import PHI_STATIC_RHS_HALO_WIDTH, PhiShardRange, partition_phi
from .static_operator import structured_packed_static_arrays
from .types import JaxFieldInputs, JaxStaticContext

_COLLISION_SPECIES_ARRAY_KEYS = ("mass", "charge", "temp_scaling", "prefac_bps")
_FIELD_SPECIES_ARRAY_KEYS = ("charge", "prefac_co_qn", "prefac_b_amp", "prefac_b_bpar", "prefac_bps")
_OHMS_SPECIES_ARRAY_KEYS = ("lambda_prefactors", "b_prefactors", "prefac_bps")
_DYNAMIC_SPECIES_ARRAY_KEYS = ("charge", "mass", "temp_scaling")
VP_STENCIL_HALO_WIDTH = 2


def _jax_collision_moments(f_stack, arrays, params):

    raw_moments = _jax_collision_raw_moments(f_stack, arrays)
    return _finish_jax_collision_moments(raw_moments, f_stack, arrays, params)


def _jax_collision_raw_moments(f_stack, arrays):
    vp = arrays["vp"]
    mu = arrays["mu"]
    quadrature = make_velocity_quadrature(vp, mu, arrays["vp_weights"], arrays["mu_weights"])
    return _velocity_moments_layout(f_stack, quadrature, COLLISION_MOMENT_BASIS, phi_axis=False)


def _finish_jax_collision_moments(moments, f_stack, arrays, params):
    mass = arrays["mass"]
    charge = arrays["charge"]
    temp_scaling = arrays["temp_scaling"]
    prefac_bps = arrays.get("prefac_bps", jnp.sqrt(2.0 * mass * temp_scaling) * params["rho_over_l"] / charge)
    abs_b = arrays["abs_b"]
    curl_normb_y = arrays["curl_normb_y"]
    moment_0 = moments[..., 0]
    moment_vp = moments[..., 1]
    moment_vp2 = moments[..., 2]
    moment_vp3 = moments[..., 3]
    moment_mu = moments[..., 4]
    moment_vp_mu = moments[..., 5]
    if f_stack.ndim == 5:
        tile_shape = f_stack.shape[1:3]
        abs_b = _mesh_array_to_tile(abs_b, arrays, tile_shape=tile_shape)
        curl_normb_y = _mesh_array_to_tile(curl_normb_y, arrays, tile_shape=tile_shape)
        abs_factor = abs_b[None, :, :]
        curl_factor = prefac_bps[:, None, None] * curl_normb_y[None, :, :]
    else:
        abs_factor = abs_b[None, :]
        curl_factor = prefac_bps[:, None] * curl_normb_y[None, :]
    density = abs_factor * moment_0 + curl_factor * moment_vp
    flow = abs_factor * moment_vp + curl_factor * moment_vp2
    energy = (
        abs_factor * moment_vp2
        + curl_factor * moment_vp3
        + abs_factor * (abs_factor * moment_mu + curl_factor * moment_vp_mu)
    )
    density = jnp.maximum(density, params["dens_floor"])
    flow = flow / density
    temperature = jnp.maximum(
        (2.0 / 3.0) * (energy / density - flow * flow),
        params["temp_floor"],
    )
    return jnp.moveaxis(jnp.stack([density, flow, temperature], axis=-1), 0, -1)


def _jax_coulomb_logarithm(moments, params):

    electron_index = params["electron_index"]
    dens = moments[..., 0, electron_index]
    temp = moments[..., 2, electron_index]
    sqlambda_d = params["prefac_sqlambda_d"] * temp / dens
    sqlambda_db = params["prefac_sqlambda_db"] / temp
    sqlambda_l = params["prefac_sqlambda_l"] / (temp * temp)
    return 0.5 * jnp.log(1.0 + sqlambda_d / (sqlambda_db + sqlambda_l))


def static_rhs(
    f,
    phi,
    apar,
    bpar,
    static: JaxStaticContext,
    *,
    dfdvp=None,
    hyp_vp=None,
    static_species_params=None,
):
    """Compute static Vlasov RHS without leaving JAX arrays."""

    if f.ndim != 5:
        if f.ndim == 6:
            raise ValueError(
                "dense-tile static_rhs was removed because it is slower than "
                "packed active-row execution. Use static_rhs_structured_packed "
                "for structured static RHS components."
            )
        raise ValueError(
            "static_rhs requires a full toroidal distribution with shape "
            "(n_phi, n_species, n_mesh, n_vp, n_mu). Single-plane static RHS is physically invalid."
        )
    phi = _field_state_to_compressed(phi, static)
    apar = _field_state_to_compressed(apar, static)
    bpar = _field_state_to_compressed(bpar, static)
    species_params = static.static_species_params if static_species_params is None else static_species_params
    if dfdvp is not None and hyp_vp is not None:
        return static.static_toroidal_kernel_with_vp_terms(
            f,
            phi,
            apar,
            bpar,
            dfdvp,
            hyp_vp,
            species_params,
            static.static_arrays,
            static.static_prefactors,
        )
    return static.static_toroidal_kernel(
        f,
        phi,
        apar,
        bpar,
        species_params,
        static.static_arrays,
        static.static_prefactors,
    )


def static_rhs_structured_packed(f, phi, apar, bpar, static: JaxStaticContext, *, dfdvp=None, hyp_vp=None):
    """Compute static RHS using active-row packed buffers plus structured metadata.

    This is the component-level structured layout for GPU-oriented kinetic
    kernels: the hot arrays stay packed by active mesh row, while the context
    carries Cartesian row metadata for future RZ decomposition.  Dense tile
    arrays are not passed into the static kernel.
    """

    if f.ndim != 5:
        raise ValueError(
            "static_rhs_structured_packed expects packed distribution shape "
            "(n_phi, n_species, n_rows, n_vp, n_mu)."
        )
    if phi.ndim != 2 or apar.ndim != 2 or bpar.ndim != 2:
        raise ValueError(
            "static_rhs_structured_packed expects packed field shape "
            "(n_phi, n_rows)."
        )
    arrays = structured_packed_static_arrays(static.static_arrays)
    if dfdvp is not None and hyp_vp is not None:
        return static.static_toroidal_kernel_with_vp_terms(
            f,
            phi,
            apar,
            bpar,
            dfdvp,
            hyp_vp,
            static.static_species_params,
            arrays,
            static.static_prefactors,
        )
    return static.static_toroidal_kernel(
        f,
        phi,
        apar,
        bpar,
        static.static_species_params,
        arrays,
        static.static_prefactors,
    )


def static_rhs_phi_window(
    f_window,
    phi_window,
    apar_window,
    bpar_window,
    static: JaxStaticContext,
    *,
    local_size: int | None = None,
    dfdvp_window=None,
    hyp_vp_window=None,
    static_species_params=None,
):
    """Compute static RHS for the center planes of a local phi window.

    The input window must contain two halo planes on each side of the local
    output region because the y-direction stencil reaches phi +/- 2.  This is
    the single-process contract used by future phi-sharded execution: exchange
    halo planes first, run the existing toroidal kernel over local+halo, then
    keep only the center local planes.
    """

    halo = PHI_STATIC_RHS_HALO_WIDTH
    n_window = int(f_window.shape[0])
    if local_size is None:
        local_size = n_window - 2 * halo
    local_size = int(local_size)
    if local_size <= 0:
        raise ValueError(f"local_size must be positive; got {local_size}")
    expected_window = local_size + 2 * halo
    if n_window != expected_window:
        raise ValueError(
            "static_rhs_phi_window requires exactly two phi halo planes on each side: "
            f"got window size {n_window}, local_size {local_size}, expected {expected_window}."
        )
    species_params = static.static_species_params if static_species_params is None else static_species_params
    if hasattr(static, "static_toroidal_center_kernel"):
        if dfdvp_window is not None or hyp_vp_window is not None:
            if dfdvp_window is None or hyp_vp_window is None:
                raise ValueError("dfdvp_window and hyp_vp_window must be passed together")
            return static.static_toroidal_center_kernel_with_vp_terms(
                f_window,
                phi_window,
                apar_window,
                bpar_window,
                dfdvp_window,
                hyp_vp_window,
                species_params,
                static.static_arrays,
                static.static_prefactors,
                local_start=halo,
                local_size=local_size,
            )
        return static.static_toroidal_center_kernel(
            f_window,
            phi_window,
            apar_window,
            bpar_window,
            species_params,
            static.static_arrays,
            static.static_prefactors,
            local_start=halo,
            local_size=local_size,
        )
    if dfdvp_window is not None or hyp_vp_window is not None:
        if dfdvp_window is None or hyp_vp_window is None:
            raise ValueError("dfdvp_window and hyp_vp_window must be passed together")
        rhs_window = static_rhs(
            f_window,
            phi_window,
            apar_window,
            bpar_window,
            static,
            dfdvp=dfdvp_window,
            hyp_vp=hyp_vp_window,
            static_species_params=species_params,
        )
    else:
        rhs_window = static_rhs(
            f_window,
            phi_window,
            apar_window,
            bpar_window,
            static,
            static_species_params=species_params,
        )
    return rhs_window[halo : halo + local_size]


def static_rhs_phi_shard(
    f,
    phi,
    apar,
    bpar,
    static: JaxStaticContext,
    shard: PhiShardRange,
    *,
    dfdvp=None,
    hyp_vp=None,
):
    """Compute static RHS for one simulated phi shard from full toroidal inputs."""

    indices = jnp.asarray(shard.window_indices, dtype=jnp.int32)
    if dfdvp is not None or hyp_vp is not None:
        if dfdvp is None or hyp_vp is None:
            raise ValueError("dfdvp and hyp_vp must be passed together")
        return static_rhs_phi_window(
            f[indices],
            phi[indices],
            apar[indices],
            bpar[indices],
            static,
            local_size=shard.local_size,
            dfdvp_window=dfdvp[indices],
            hyp_vp_window=hyp_vp[indices],
        )
    return static_rhs_phi_window(
        f[indices],
        phi[indices],
        apar[indices],
        bpar[indices],
        static,
        local_size=shard.local_size,
    )


def static_rhs_phi_sharded_simulated(
    f,
    phi,
    apar,
    bpar,
    static: JaxStaticContext,
    *,
    shard_count: int,
    dfdvp=None,
    hyp_vp=None,
):
    """Compute static RHS by simulating phi sharding on one process.

    This path is intended as the pre-distributed reference for phi sharding:
    each shard reads its periodic local+halo window, computes the center local
    output with ``static_rhs_phi_window``, and the local outputs are concatenated
    back into global phi order.
    """

    n_phi = int(f.shape[0])
    pieces = [
        static_rhs_phi_shard(
            f,
            phi,
            apar,
            bpar,
            static,
            shard,
            dfdvp=dfdvp,
            hyp_vp=hyp_vp,
        )
        for shard in partition_phi(n_phi, shard_count)
    ]
    return jnp.concatenate(pieces, axis=0)


def _static_rhs_phi_sharded_spmd_impl(
    f,
    phi,
    apar,
    bpar,
    static: JaxStaticContext,
    mesh,
    *,
    dfdvp=None,
    hyp_vp=None,
):
    """Compute static RHS with phi-sharded ``shard_map`` and neighbor halo exchange."""

    from jax import lax
    from jax.sharding import PartitionSpec as P

    halo = PHI_STATIC_RHS_HALO_WIDTH
    phi_partitions = int(mesh.shape["phi"])
    sp_partitions = int(mesh.shape.get("sp", 1))
    vp_partitions = int(mesh.shape.get("vp", 1))
    mu_partitions = int(mesh.shape.get("mu", 1))
    n_phi = int(f.shape[0])
    n_sp = int(f.shape[1])
    if dfdvp is not None or hyp_vp is not None:
        if dfdvp is None or hyp_vp is None:
            raise ValueError("dfdvp and hyp_vp must be passed together")
    phi = _field_state_to_compressed(phi, static)
    apar = _field_state_to_compressed(apar, static)
    bpar = _field_state_to_compressed(bpar, static)
    if n_phi % phi_partitions != 0:
        raise ValueError(
            f"static_rhs_phi_sharded_spmd requires n_phi divisible by phi_partitions; "
            f"got n_phi={n_phi}, phi_partitions={phi_partitions}"
        )
    local_size = n_phi // phi_partitions
    if n_sp % sp_partitions != 0:
        raise ValueError(
            f"static_rhs_sharded_spmd requires n_sp divisible by sp_partitions; "
            f"got n_sp={n_sp}, sp_partitions={sp_partitions}"
        )
    _require_divisible_mu(f, mesh, context="static_rhs_sharded_spmd")
    _require_divisible_vp(f, mesh, context="static_rhs_sharded_spmd")
    if phi_partitions > 1 and local_size < halo:
        raise ValueError(
            f"static_rhs_phi_sharded_spmd requires at least {halo} local phi planes per shard; "
            f"got local_size={local_size}"
        )

    def local_species_params(local_sp_size):
        if sp_partitions == 1:
            return static.static_species_params
        sp_index = lax.axis_index("sp")
        return lax.dynamic_slice_in_dim(
            static.static_species_params,
            sp_index * local_sp_size,
            local_sp_size,
            axis=0,
        )

    def local_static_context(local_vp_size, local_mu_size):
        if vp_partitions == 1 and mu_partitions == 1:
            return static
        arrays = static.static_arrays
        if vp_partitions > 1:
            vp_index = lax.axis_index("vp")
            arrays = _local_vp_arrays(arrays, vp_index * local_vp_size, local_vp_size)
        if mu_partitions > 1:
            mu_index = lax.axis_index("mu")
            arrays = _local_mu_arrays(arrays, mu_index * local_mu_size, local_mu_size)
        return static._replace(
            static_arrays=arrays,
        )

    axis_names = _runtime_axis_names(mesh)
    f_spec = _runtime_f_partition_spec(mesh)
    out_spec = f_spec

    if phi_partitions == 1:
        if sp_partitions == 1 and vp_partitions == 1 and mu_partitions == 1:
            return static_rhs(f, phi, apar, bpar, static, dfdvp=dfdvp, hyp_vp=hyp_vp)
        if dfdvp is not None or hyp_vp is not None:
            @jax.shard_map(
                mesh=mesh,
                in_specs=(f_spec, P("phi", None), P("phi", None), P("phi", None), f_spec, f_spec),
                out_specs=out_spec,
                axis_names=axis_names,
            )
            def rhs_body(f_local, phi_local, apar_local, bpar_local, dfdvp_local, hyp_vp_local):
                return static_rhs(
                    f_local,
                    phi_local,
                    apar_local,
                    bpar_local,
                    local_static_context(f_local.shape[-2], f_local.shape[-1]),
                    dfdvp=dfdvp_local,
                    hyp_vp=hyp_vp_local,
                    static_species_params=local_species_params(f_local.shape[1]),
                )

            return rhs_body(f, phi, apar, bpar, dfdvp, hyp_vp)

        @jax.shard_map(
            mesh=mesh,
            in_specs=(f_spec, P("phi", None), P("phi", None), P("phi", None)),
            out_specs=out_spec,
            axis_names=axis_names,
        )
        def rhs_body(f_local, phi_local, apar_local, bpar_local):
            return static_rhs(
                f_local,
                phi_local,
                apar_local,
                bpar_local,
                local_static_context(f_local.shape[-2], f_local.shape[-1]),
                static_species_params=local_species_params(f_local.shape[1]),
            )

        return rhs_body(f, phi, apar, bpar)

    prev_perm = tuple((source, (source + 1) % phi_partitions) for source in range(phi_partitions))
    next_perm = tuple((source, (source - 1) % phi_partitions) for source in range(phi_partitions))

    def with_phi_halos(*locals_):
        prev_halos = lax.ppermute(tuple(local[-halo:] for local in locals_), axis_name="phi", perm=prev_perm)
        next_halos = lax.ppermute(tuple(local[:halo] for local in locals_), axis_name="phi", perm=next_perm)
        return tuple(
            jnp.concatenate([prev_halo, local, next_halo], axis=0)
            for local, prev_halo, next_halo in zip(locals_, prev_halos, next_halos, strict=True)
        )

    def with_discarded_phi_halos(local):
        dummy_halo = jnp.zeros_like(local[:halo])
        return jnp.concatenate([dummy_halo, local, dummy_halo], axis=0)

    if dfdvp is not None or hyp_vp is not None:
        @jax.shard_map(
            mesh=mesh,
            in_specs=(
                f_spec,
                P("phi", None),
                P("phi", None),
                P("phi", None),
                f_spec,
                f_spec,
            ),
            out_specs=out_spec,
            axis_names=axis_names,
        )
        def rhs_body(f_local, phi_local, apar_local, bpar_local, dfdvp_local, hyp_vp_local):
            f_window, phi_window, apar_window, bpar_window = with_phi_halos(
                f_local,
                phi_local,
                apar_local,
                bpar_local,
            )
            return static_rhs_phi_window(
                f_window,
                phi_window,
                apar_window,
                bpar_window,
                local_static_context(f_local.shape[-2], f_local.shape[-1]),
                local_size=local_size,
                dfdvp_window=with_discarded_phi_halos(dfdvp_local),
                hyp_vp_window=with_discarded_phi_halos(hyp_vp_local),
                static_species_params=local_species_params(f_local.shape[1]),
            )

        return rhs_body(f, phi, apar, bpar, dfdvp, hyp_vp)

    @jax.shard_map(
        mesh=mesh,
        in_specs=(
            f_spec,
            P("phi", None),
            P("phi", None),
            P("phi", None),
        ),
        out_specs=out_spec,
        axis_names=axis_names,
    )
    def rhs_body(f_local, phi_local, apar_local, bpar_local):
        f_window, phi_window, apar_window, bpar_window = with_phi_halos(
            f_local,
            phi_local,
            apar_local,
            bpar_local,
        )
        return static_rhs_phi_window(
            f_window,
            phi_window,
            apar_window,
            bpar_window,
            local_static_context(f_local.shape[-2], f_local.shape[-1]),
            local_size=local_size,
            static_species_params=local_species_params(f_local.shape[1]),
        )

    return rhs_body(f, phi, apar, bpar)


def static_rhs_sharded_spmd(
    f,
    phi,
    apar,
    bpar,
    static: JaxStaticContext,
    layout,
    *,
    dfdvp=None,
    hyp_vp=None,
):
    """Compute static RHS through the canonical sharded runtime layout."""

    mesh = _runtime_mesh_from_layout(layout)
    _require_supported_runtime_layout(layout, context="static_rhs_sharded_spmd")
    if _runtime_axis_size(mesh, "vp") > 1:
        if dfdvp is None and hyp_vp is None:
            dfdvp, hyp_vp = centered_vp_terms_sharded_spmd(f, static, layout)
        elif dfdvp is None or hyp_vp is None:
            raise ValueError("dfdvp and hyp_vp must be passed together")
    return _static_rhs_phi_sharded_spmd_impl(
        f,
        phi,
        apar,
        bpar,
        static,
        mesh,
        dfdvp=dfdvp,
        hyp_vp=hyp_vp,
    )


def static_rhs_phi_sharded_spmd(
    f,
    phi,
    apar,
    bpar,
    static: JaxStaticContext,
    mesh,
    *,
    dfdvp=None,
    hyp_vp=None,
):
    """Compute static RHS with legacy phi-sharded ``shard_map`` entrypoint."""

    return static_rhs_sharded_spmd(
        f,
        phi,
        apar,
        bpar,
        static,
        mesh,
        dfdvp=dfdvp,
        hyp_vp=hyp_vp,
    )


def _runtime_mesh_from_layout(layout):
    return getattr(layout, "mesh", layout)


def _require_supported_runtime_layout(layout, *, context: str) -> None:
    config = getattr(layout, "kinetic", None)
    if config is not None:
        config.require_supported_runtime(context=context)


def _runtime_axis_size(mesh, axis: str) -> int:
    return int(getattr(mesh, "shape", {}).get(axis, 1))


def _runtime_f_partition_spec(mesh):
    from jax.sharding import PartitionSpec as P

    if {"sp", "vp", "mu"}.issubset(set(getattr(mesh, "axis_names", ()))):
        return P("phi", "sp", None, "vp", "mu")
    return P("phi", None, None, None, None)


def _field_partition_spec_for_rank(rank: int):
    from jax.sharding import PartitionSpec as P

    return P("phi", *([None] * (int(rank) - 1)))


def _require_divisible_species(f, mesh, *, context: str) -> None:
    sp_partitions = _runtime_axis_size(mesh, "sp")
    n_sp = int(f.shape[1])
    if n_sp % sp_partitions != 0:
        raise ValueError(
            f"{context} requires n_sp divisible by sp_partitions; "
            f"got n_sp={n_sp}, sp_partitions={sp_partitions}"
        )


def _require_divisible_mu(f, mesh, *, context: str) -> None:
    mu_partitions = _runtime_axis_size(mesh, "mu")
    n_mu = int(f.shape[-1])
    if n_mu % mu_partitions != 0:
        raise ValueError(
            f"{context} requires n_mu divisible by mu_partitions; "
            f"got n_mu={n_mu}, mu_partitions={mu_partitions}"
        )


def _require_divisible_vp(f, mesh, *, context: str) -> None:
    vp_partitions = _runtime_axis_size(mesh, "vp")
    n_vp = int(f.shape[-2])
    if n_vp % vp_partitions != 0:
        raise ValueError(
            f"{context} requires n_vp divisible by vp_partitions; "
            f"got n_vp={n_vp}, vp_partitions={vp_partitions}"
        )


def _runtime_axis_names(mesh) -> set[str]:
    return set(str(axis) for axis in getattr(mesh, "axis_names", ("phi",)))


def _local_species_arrays(arrays, species_start, local_species_size: int, keys: tuple[str, ...]):
    from jax import lax

    local = dict(arrays)
    for key in keys:
        if key in local:
            local[key] = lax.dynamic_slice_in_dim(
                local[key],
                species_start,
                int(local_species_size),
                axis=0,
            )
    return local


def _local_mu_arrays(arrays, mu_start, local_mu_size: int):
    from jax import lax

    local = dict(arrays)
    for key in ("mu", "mu_weights"):
        if key in local:
            local[key] = lax.dynamic_slice_in_dim(local[key], mu_start, int(local_mu_size), axis=0)
    return local


def _local_vp_arrays(arrays, vp_start, local_vp_size: int):
    from jax import lax

    local = dict(arrays)
    for key in ("vp", "vp_weights"):
        if key in local:
            local[key] = lax.dynamic_slice_in_dim(local[key], vp_start, int(local_vp_size), axis=0)
    return local


def _local_velocity_arrays(arrays, mesh, local_vp_size: int, local_mu_size: int):
    from jax import lax

    local = arrays
    if _runtime_axis_size(mesh, "vp") > 1:
        local = _local_vp_arrays(local, lax.axis_index("vp") * local_vp_size, local_vp_size)
    if _runtime_axis_size(mesh, "mu") > 1:
        local = _local_mu_arrays(local, lax.axis_index("mu") * local_mu_size, local_mu_size)
    return local


def _vp_halo_permutations(vp_partitions: int):
    prev_perm = tuple((source, source + 1) for source in range(vp_partitions - 1))
    next_perm = tuple((source, source - 1) for source in range(1, vp_partitions))
    return prev_perm, next_perm


def _with_vp_halos(f_local, *, vp_partitions: int):
    from jax import lax

    halo = VP_STENCIL_HALO_WIDTH
    prev_perm, next_perm = _vp_halo_permutations(vp_partitions)
    left_halo = lax.ppermute(f_local[..., -halo:, :], axis_name="vp", perm=prev_perm)
    right_halo = lax.ppermute(f_local[..., :halo, :], axis_name="vp", perm=next_perm)
    return jnp.concatenate([left_halo, f_local, right_halo], axis=-2)


def _psum_over_active_velocity_axes(value, mesh):
    from jax import lax

    if _runtime_axis_size(mesh, "vp") > 1:
        value = lax.psum(value, axis_name="vp")
    if _runtime_axis_size(mesh, "mu") > 1:
        value = lax.psum(value, axis_name="mu")
    return value


def _psum_over_active_reduction_axes(value, mesh):
    from jax import lax

    if _runtime_axis_size(mesh, "sp") > 1:
        value = lax.psum(value, axis_name="sp")
    if _runtime_axis_size(mesh, "vp") > 1:
        value = lax.psum(value, axis_name="vp")
    if _runtime_axis_size(mesh, "mu") > 1:
        value = lax.psum(value, axis_name="mu")
    return value


def _all_gather_species_slices(local_values):
    from jax import lax

    return lax.all_gather(local_values, axis_name="sp", axis=local_values.ndim - 1, tiled=True)


def collision_moments(f, static: JaxStaticContext):
    """Compute BGK collision moments for all planes."""


    return jax.vmap(
        lambda f_plane: _jax_collision_moments(
            f_plane,
            static.collision_arrays,
            static.collision_params,
        )
    )(f)


def collision_moments_sharded_spmd(f, static: JaxStaticContext, layout):
    """Compute BGK moments with GeneX-style explicit species collective."""

    from jax import lax

    mesh = _runtime_mesh_from_layout(layout)
    _require_supported_runtime_layout(layout, context="collision_moments_sharded_spmd")
    sp_partitions = _runtime_axis_size(mesh, "sp")
    vp_partitions = _runtime_axis_size(mesh, "vp")
    mu_partitions = _runtime_axis_size(mesh, "mu")
    if sp_partitions == 1 and vp_partitions == 1 and mu_partitions == 1:
        return collision_moments(f, static)
    _require_divisible_species(f, mesh, context="collision_moments_sharded_spmd")
    _require_divisible_vp(f, mesh, context="collision_moments_sharded_spmd")
    _require_divisible_mu(f, mesh, context="collision_moments_sharded_spmd")
    f_spec = _runtime_f_partition_spec(mesh)
    moments_spec = _field_partition_spec_for_rank(f.ndim - 1)

    @jax.shard_map(
        mesh=mesh,
        in_specs=(f_spec,),
        out_specs=moments_spec,
        axis_names=_runtime_axis_names(mesh),
        check_vma=False,
    )
    def moments_body(f_local):
        local_sp = int(f_local.shape[1])
        local_vp = int(f_local.shape[-2])
        local_mu = int(f_local.shape[-1])
        if sp_partitions > 1:
            species_start = lax.axis_index("sp") * local_sp
            arrays_local = _local_species_arrays(
                static.collision_arrays,
                species_start,
                local_sp,
                _COLLISION_SPECIES_ARRAY_KEYS,
            )
        else:
            arrays_local = static.collision_arrays
        arrays_local = _local_velocity_arrays(arrays_local, mesh, local_vp, local_mu)

        raw_moments = jax.vmap(lambda f_plane: _jax_collision_raw_moments(f_plane, arrays_local))(f_local)
        raw_moments = _psum_over_active_velocity_axes(raw_moments, mesh)
        moments_local = jax.vmap(
            lambda raw_plane, f_plane: _finish_jax_collision_moments(
                raw_plane,
                f_plane,
                arrays_local,
                static.collision_params,
            )
        )(raw_moments, f_local)
        if sp_partitions > 1:
            return _all_gather_species_slices(moments_local)
        return moments_local

    return moments_body(f)


def coulomb_logarithm(moments, static: JaxStaticContext):
    """Compute Coulomb logarithm for all planes."""


    electron_index = static.collision_params["electron_index"]
    dens = moments[..., 0, electron_index]
    temp = moments[..., 2, electron_index]
    sqlambda_d = static.collision_params["prefac_sqlambda_d"] * temp / dens
    sqlambda_db = static.collision_params["prefac_sqlambda_db"] / temp
    sqlambda_l = static.collision_params["prefac_sqlambda_l"] / (temp * temp)
    return 0.5 * jnp.log(1.0 + sqlambda_d / (sqlambda_db + sqlambda_l))


def collision_rhs(f, collog, static: JaxStaticContext):
    """Compute BGK collision RHS without host conversion."""


    if static.config.coll_type_id != 1:
        return jnp.zeros_like(f)

    if collog is not None:
        collog = _mesh_values_like_distribution(collog, f, static)

    def plane_body(f_plane, collog_plane):
        return static.collision_kernel(
            f_plane,
            collog_plane,
            static.collision_arrays,
            static.collision_params,
        )

    if collog is None:
        moments = collision_moments(f, static)
        collog = coulomb_logarithm(moments, static)
    return jax.vmap(plane_body, in_axes=(0, 0))(f, collog)


def collision_rhs_sharded_spmd(f, collog, static: JaxStaticContext, layout, *, moments=None):
    """Compute BGK collision RHS using explicit species-moment collective."""

    from jax import lax

    if static.config.coll_type_id != 1:
        return jnp.zeros_like(f)
    mesh = _runtime_mesh_from_layout(layout)
    _require_supported_runtime_layout(layout, context="collision_rhs_sharded_spmd")
    sp_partitions = _runtime_axis_size(mesh, "sp")
    vp_partitions = _runtime_axis_size(mesh, "vp")
    mu_partitions = _runtime_axis_size(mesh, "mu")
    if sp_partitions == 1 and vp_partitions == 1 and mu_partitions == 1:
        return collision_rhs(f, collog, static)
    _require_divisible_species(f, mesh, context="collision_rhs_sharded_spmd")
    _require_divisible_vp(f, mesh, context="collision_rhs_sharded_spmd")
    _require_divisible_mu(f, mesh, context="collision_rhs_sharded_spmd")

    from .collision_operator import _jax_bgk_collision_kernel_from_moments

    if moments is None:
        moments = collision_moments_sharded_spmd(f, static, layout)
    if collog is None:
        collog = coulomb_logarithm(moments, static)
    elif collog is not None:
        collog = _mesh_values_like_distribution(collog, f, static)

    f_spec = _runtime_f_partition_spec(mesh)
    field_spec = _field_partition_spec_for_rank(collog.ndim)

    @jax.shard_map(
        mesh=mesh,
        in_specs=(f_spec, _field_partition_spec_for_rank(moments.ndim), field_spec),
        out_specs=f_spec,
        axis_names=_runtime_axis_names(mesh),
    )
    def rhs_body(f_local, moments_local, collog_local):
        local_sp = int(f_local.shape[1])
        local_vp = int(f_local.shape[-2])
        local_mu = int(f_local.shape[-1])
        if sp_partitions > 1:
            species_start = lax.axis_index("sp") * local_sp
        else:
            species_start = 0
        arrays_local = _local_velocity_arrays(static.collision_arrays, mesh, local_vp, local_mu)
        return jax.vmap(
            lambda f_plane, moments_plane, collog_plane: _jax_bgk_collision_kernel_from_moments(
                f_plane,
                moments_plane,
                collog_plane,
                arrays_local,
                static.collision_params,
                species_offset=species_start,
            )
        )(f_local, moments_local, collog_local)

    return rhs_body(f, moments, collog)


def field_inputs(f, static: JaxStaticContext) -> JaxFieldInputs:
    """Compute Maxwell-equation input buffers for all planes."""

    co_qn, b_qn, b_amps_law, b_bpar = static.field_inputs_kernel(
        f,
        static.field_input_arrays,
    )
    return JaxFieldInputs(
        co_qn=co_qn,
        b_qn=b_qn,
        b_amps_law=b_amps_law,
        b_bpar=b_bpar,
    )


def field_inputs_sharded_spmd(f, static: JaxStaticContext, layout) -> JaxFieldInputs:
    """Compute Maxwell inputs with explicit reduction over runtime species/velocity axes."""

    from jax import lax

    mesh = _runtime_mesh_from_layout(layout)
    _require_supported_runtime_layout(layout, context="field_inputs_sharded_spmd")
    sp_partitions = _runtime_axis_size(mesh, "sp")
    vp_partitions = _runtime_axis_size(mesh, "vp")
    mu_partitions = _runtime_axis_size(mesh, "mu")
    if sp_partitions == 1 and vp_partitions == 1 and mu_partitions == 1:
        return field_inputs(f, static)
    _require_divisible_species(f, mesh, context="field_inputs_sharded_spmd")
    _require_divisible_vp(f, mesh, context="field_inputs_sharded_spmd")
    _require_divisible_mu(f, mesh, context="field_inputs_sharded_spmd")
    f_spec = _runtime_f_partition_spec(mesh)
    field_spec = _field_partition_spec_for_rank(f.ndim - 3)

    @jax.shard_map(
        mesh=mesh,
        in_specs=(f_spec,),
        out_specs=(field_spec, field_spec, field_spec, field_spec),
        axis_names=_runtime_axis_names(mesh),
        check_vma=False,
    )
    def field_body(f_local):
        local_sp = int(f_local.shape[1])
        local_vp = int(f_local.shape[-2])
        local_mu = int(f_local.shape[-1])
        if sp_partitions > 1:
            species_start = lax.axis_index("sp") * local_sp
            arrays_local = _local_species_arrays(
                static.field_input_arrays,
                species_start,
                local_sp,
                _FIELD_SPECIES_ARRAY_KEYS,
            )
        else:
            arrays_local = static.field_input_arrays
        arrays_local = _local_velocity_arrays(arrays_local, mesh, local_vp, local_mu)
        local_outputs = field_inputs_kernel(f_local, arrays_local)
        return tuple(_psum_over_active_reduction_axes(value, mesh) for value in local_outputs)

    co_qn, b_qn, b_amps_law, b_bpar = field_body(f)
    return JaxFieldInputs(
        co_qn=co_qn,
        b_qn=b_qn,
        b_amps_law=b_amps_law,
        b_bpar=b_bpar,
    )


def field_inputs_kernel(f, arrays):
    """Separable Maxwell-input reduction over velocity space.

    The velocity-space volume factor contains
    ``bps = |B| + c_s * vp * curl(b)``.  The previous JAX path multiplied by a
    dense ``(species, mesh, vp, mu)`` area tensor before reducing.  This kernel
    first computes the five velocity moments needed by all Maxwell inputs, then
    applies the mesh/species factors.
    """


    jacobian = arrays["jacobian"]
    abs_b = arrays["abs_b"]
    curl_normb_y = arrays["curl_normb_y"]
    is_compute = arrays["is_compute"]
    charge = arrays["charge"]
    prefac_co_qn = arrays["prefac_co_qn"]
    prefac_b_amp = arrays["prefac_b_amp"]
    prefac_b_bpar = arrays["prefac_b_bpar"]
    prefac_bps = arrays["prefac_bps"]
    jac_over_b2 = jacobian / (abs_b * abs_b)

    quadrature = make_velocity_quadrature(arrays["vp"], arrays["mu"], arrays["vp_weights"], arrays["mu_weights"])
    moments = _velocity_moments_layout(f, quadrature, FIELD_MOMENT_BASIS, phi_axis=True)
    moment_0 = moments[..., 0]
    moment_vp = moments[..., 1]
    moment_vp2 = moments[..., 2]
    moment_mu = moments[..., 3]
    moment_vp_mu = moments[..., 4]

    if _is_structured_distribution(f):
        tile_shape = f.shape[2:4]
        abs_b = _mesh_array_to_tile(abs_b, arrays, tile_shape=tile_shape)
        curl_normb_y = _mesh_array_to_tile(curl_normb_y, arrays, tile_shape=tile_shape)
        jac_over_b2 = _mesh_array_to_tile(jac_over_b2, arrays, tile_shape=tile_shape)
        is_compute = _mesh_array_to_tile(is_compute, arrays, tile_shape=tile_shape)
        abs_factor = abs_b[None, None, :, :]
        curl_factor = prefac_bps[None, :, None, None] * curl_normb_y[None, None, :, :]
        species_mesh_axis = (None, slice(None), None, None)
    else:
        abs_factor = abs_b[None, None, :]
        curl_factor = prefac_bps[None, :, None] * curl_normb_y[None, None, :]
        species_mesh_axis = (None, slice(None), None)
    density_like = abs_factor * moment_0 + curl_factor * moment_vp
    parallel_like = abs_factor * moment_vp + curl_factor * moment_vp2
    magnetic_like = abs_factor * moment_mu + curl_factor * moment_vp_mu

    co_qn = jnp.sum(prefac_co_qn[species_mesh_axis] * density_like, axis=1) * jac_over_b2[None, ...]
    b_qn = jnp.sum(charge[species_mesh_axis] * density_like, axis=1)
    b_amps_law = jnp.sum(prefac_b_amp[species_mesh_axis] * parallel_like, axis=1)
    b_bpar = jnp.sum(prefac_b_bpar[species_mesh_axis] * magnetic_like, axis=1)

    b_qn = jnp.where(is_compute[None, ...] == 1.0, b_qn, 0.0)
    b_amps_law = jnp.where(is_compute[None, ...] == 1.0, b_amps_law, 0.0)
    return co_qn, b_qn, b_amps_law, b_bpar


def ohms_inputs(f, df_pre_dynamic, static: JaxStaticContext, *, dfdvp=None):
    """Compute Ohm-law lambda and RHS buffers for all planes."""

    arrays = static.ohms_arrays
    if dfdvp is None:
        return _get_ohms_inputs_from_f_kernel()(f, df_pre_dynamic, arrays)
    return static.ohms_kernel(df_pre_dynamic, dfdvp, arrays)


def ohms_inputs_sharded_spmd(f, df_pre_dynamic, static: JaxStaticContext, layout, *, dfdvp=None):
    """Compute Ohm-law buffers with explicit reduction over runtime species/velocity axes."""

    from jax import lax

    mesh = _runtime_mesh_from_layout(layout)
    _require_supported_runtime_layout(layout, context="ohms_inputs_sharded_spmd")
    sp_partitions = _runtime_axis_size(mesh, "sp")
    vp_partitions = _runtime_axis_size(mesh, "vp")
    mu_partitions = _runtime_axis_size(mesh, "mu")
    if sp_partitions == 1 and vp_partitions == 1 and mu_partitions == 1:
        return ohms_inputs(f, df_pre_dynamic, static, dfdvp=dfdvp)
    _require_divisible_species(f, mesh, context="ohms_inputs_sharded_spmd")
    _require_divisible_vp(f, mesh, context="ohms_inputs_sharded_spmd")
    _require_divisible_mu(f, mesh, context="ohms_inputs_sharded_spmd")
    f_spec = _runtime_f_partition_spec(mesh)
    field_spec = _field_partition_spec_for_rank(f.ndim - 3)

    if dfdvp is None and vp_partitions > 1:
        @jax.shard_map(
            mesh=mesh,
            in_specs=(f_spec, f_spec),
            out_specs=(field_spec, field_spec),
            axis_names=_runtime_axis_names(mesh),
            check_vma=False,
        )
        def ohms_body(f_local, df_local):
            local_sp = int(f_local.shape[1])
            local_vp = int(f_local.shape[-2])
            local_mu = int(f_local.shape[-1])
            if sp_partitions > 1:
                species_start = lax.axis_index("sp") * local_sp
                arrays_local = _local_species_arrays(
                    static.ohms_arrays,
                    species_start,
                    local_sp,
                    _OHMS_SPECIES_ARRAY_KEYS,
                )
            else:
                arrays_local = static.ohms_arrays
            arrays_local = _local_velocity_arrays(arrays_local, mesh, local_vp, local_mu)
            f_window = _with_vp_halos(f_local, vp_partitions=vp_partitions)
            lambda_local, b_local = _ohms_inputs_from_vp_window_reduced_kernel(
                f_window,
                df_local,
                arrays_local,
                local_vp_size=local_vp,
            )
            return (
                _psum_over_active_reduction_axes(lambda_local, mesh),
                _psum_over_active_reduction_axes(b_local, mesh),
            )

        return ohms_body(f, df_pre_dynamic)

    if dfdvp is not None:
        @jax.shard_map(
            mesh=mesh,
            in_specs=(f_spec, f_spec),
            out_specs=(field_spec, field_spec),
            axis_names=_runtime_axis_names(mesh),
            check_vma=False,
        )
        def ohms_body(df_local, dfdvp_local):
            local_sp = int(df_local.shape[1])
            local_vp = int(df_local.shape[-2])
            local_mu = int(df_local.shape[-1])
            if sp_partitions > 1:
                species_start = lax.axis_index("sp") * local_sp
                arrays_local = _local_species_arrays(
                    static.ohms_arrays,
                    species_start,
                    local_sp,
                    _OHMS_SPECIES_ARRAY_KEYS,
                )
            else:
                arrays_local = static.ohms_arrays
            arrays_local = _local_velocity_arrays(arrays_local, mesh, local_vp, local_mu)
            lambda_local, b_local = ohms_inputs_kernel(df_local, dfdvp_local, arrays_local)
            return (
                _psum_over_active_reduction_axes(lambda_local, mesh),
                _psum_over_active_reduction_axes(b_local, mesh),
            )

        return ohms_body(df_pre_dynamic, dfdvp)

    @jax.shard_map(
        mesh=mesh,
        in_specs=(f_spec, f_spec),
        out_specs=(field_spec, field_spec),
        axis_names=_runtime_axis_names(mesh),
        check_vma=False,
    )
    def ohms_body(f_local, df_local):
        local_sp = int(f_local.shape[1])
        local_vp = int(f_local.shape[-2])
        local_mu = int(f_local.shape[-1])
        if sp_partitions > 1:
            species_start = lax.axis_index("sp") * local_sp
            arrays_local = _local_species_arrays(
                static.ohms_arrays,
                species_start,
                local_sp,
                _OHMS_SPECIES_ARRAY_KEYS,
            )
        else:
            arrays_local = static.ohms_arrays
        arrays_local = _local_velocity_arrays(arrays_local, mesh, local_vp, local_mu)
        lambda_local, b_local = _ohms_inputs_from_f_reduced_kernel(f_local, df_local, arrays_local)
        return (
            _psum_over_active_reduction_axes(lambda_local, mesh),
            _psum_over_active_reduction_axes(b_local, mesh),
        )

    return ohms_body(f, df_pre_dynamic)


def ohms_inputs_from_state_components_sharded_spmd(
    stage_state,
    static: JaxStaticContext,
    layout,
    *,
    collog=None,
    collision_moments=None,
):
    """Compute Ohm-law buffers without materializing full pre-dynamic RHS.

    The sectioned runner needs an executable boundary before the Ohm solve.  If
    that boundary returns the full static+collision RHS, large cases keep a full
    5D temporary live.  This entrypoint instead projects static/collision terms
    directly into the low-dimensional Ohm RHS buffers inside the shard map.
    """

    return (
        ohm_lambda_from_f_sharded_spmd(stage_state.f, static, layout),
        ohm_b_from_state_components_sharded_spmd(
            stage_state,
            static,
            layout,
            collog=collog,
            collision_moments=collision_moments,
        ),
    )


def ohm_lambda_from_f_sharded_spmd(f, static: JaxStaticContext, layout):
    """Compute the Ohm-law lambda buffer from ``f`` without building ``df/dvp``."""

    from jax import lax

    mesh = _runtime_mesh_from_layout(layout)
    _require_supported_runtime_layout(layout, context="ohm_lambda_from_f_sharded_spmd")
    sp_partitions = _runtime_axis_size(mesh, "sp")
    vp_partitions = _runtime_axis_size(mesh, "vp")
    mu_partitions = _runtime_axis_size(mesh, "mu")
    if sp_partitions == 1 and vp_partitions == 1 and mu_partitions == 1:
        lambda_base, lambda_curl = _ohm_lambda_components_from_f_reduced_kernel(f, static.ohms_arrays)
        return _finish_ohm_lambda_input(
            lambda_base,
            lambda_curl,
            static.ohms_arrays["abs_b"],
            static.ohms_arrays["curl_normb_y"],
            static.ohms_arrays["is_compute"],
            static.ohms_arrays["not_in_target"],
        )

    _require_divisible_species(f, mesh, context="ohm_lambda_from_f_sharded_spmd")
    _require_divisible_vp(f, mesh, context="ohm_lambda_from_f_sharded_spmd")
    _require_divisible_mu(f, mesh, context="ohm_lambda_from_f_sharded_spmd")
    f_spec = _runtime_f_partition_spec(mesh)
    field_spec = _field_partition_spec_for_rank(f.ndim - 3)

    @jax.shard_map(
        mesh=mesh,
        in_specs=(f_spec,),
        out_specs=field_spec,
        axis_names=_runtime_axis_names(mesh),
        check_vma=False,
    )
    def lambda_body(f_local):
        local_sp = int(f_local.shape[1])
        local_vp = int(f_local.shape[-2])
        local_mu = int(f_local.shape[-1])
        if sp_partitions > 1:
            species_start = lax.axis_index("sp") * local_sp
            arrays_local = _local_species_arrays(
                static.ohms_arrays,
                species_start,
                local_sp,
                _OHMS_SPECIES_ARRAY_KEYS,
            )
        else:
            arrays_local = static.ohms_arrays
        arrays_local = _local_velocity_arrays(arrays_local, mesh, local_vp, local_mu)
        if vp_partitions > 1:
            f_window = _with_vp_halos(f_local, vp_partitions=vp_partitions)
            lambda_base, lambda_curl = _ohm_lambda_components_from_vp_window_reduced_kernel(
                f_window,
                arrays_local,
                local_vp_size=local_vp,
            )
        else:
            lambda_base, lambda_curl = _ohm_lambda_components_from_f_reduced_kernel(f_local, arrays_local)
        lambda_local = _finish_ohm_lambda_input(
            lambda_base,
            lambda_curl,
            arrays_local["abs_b"],
            arrays_local["curl_normb_y"],
            arrays_local["is_compute"],
            arrays_local["not_in_target"],
        )
        return _psum_over_active_reduction_axes(lambda_local, mesh)

    return lambda_body(f)


def ohm_b_from_state_components_sharded_spmd(
    stage_state,
    static: JaxStaticContext,
    layout,
    *,
    collog=None,
    collision_moments=None,
    component: str = "both",
    mu_start=None,
    mu_size: int | None = None,
):
    """Compute the Ohm-law RHS buffer without materializing full pre-dynamic RHS."""

    from jax import lax
    from jax.sharding import PartitionSpec as P

    if component not in {"both", "static", "collision"}:
        raise ValueError(f"unknown Ohm-b component {component!r}; expected 'both', 'static', or 'collision'")

    mesh = _runtime_mesh_from_layout(layout)
    _require_supported_runtime_layout(layout, context="ohm_b_from_state_components_sharded_spmd")
    sp_partitions = _runtime_axis_size(mesh, "sp")
    vp_partitions = _runtime_axis_size(mesh, "vp")
    _require_divisible_species(stage_state.f, mesh, context="ohm_b_from_state_components_sharded_spmd")
    _require_divisible_vp(stage_state.f, mesh, context="ohm_b_from_state_components_sharded_spmd")
    _require_divisible_mu(stage_state.f, mesh, context="ohm_b_from_state_components_sharded_spmd")

    include_static = component in {"both", "static"}
    include_collision = component in {"both", "collision"}
    coll_active = int(static.config.coll_type_id) == 1 and include_collision
    if coll_active:
        if collision_moments is None:
            collision_moments = collision_moments_sharded_spmd(stage_state.f, static, layout)
        if collog is None:
            collog = coulomb_logarithm(collision_moments, static)

    f = stage_state.f
    phi = _field_state_to_compressed(stage_state.phi, static)
    apar = _field_state_to_compressed(stage_state.apar, static)
    bpar = _field_state_to_compressed(stage_state.bpar, static)
    n_phi = int(f.shape[0])
    phi_partitions = _runtime_axis_size(mesh, "phi")
    if n_phi % phi_partitions != 0:
        raise ValueError(
            "ohms_inputs_from_state_components_sharded_spmd requires n_phi divisible by phi_partitions; "
            f"got n_phi={n_phi}, phi_partitions={phi_partitions}"
        )
    local_phi_size = n_phi // phi_partitions
    halo = PHI_STATIC_RHS_HALO_WIDTH
    if phi_partitions > 1 and local_phi_size < halo:
        raise ValueError(
            "ohms_inputs_from_state_components_sharded_spmd requires at least "
            f"{halo} local phi planes per shard; got local_size={local_phi_size}"
        )

    f_spec = _runtime_f_partition_spec(mesh)
    field_spec = _field_partition_spec_for_rank(f.ndim - 3)
    axis_names = _runtime_axis_names(mesh)

    def component_body(f_local, phi_local, apar_local, bpar_local, collog_local, moments_local):
        local_sp = int(f_local.shape[1])
        local_vp = int(f_local.shape[-2])
        local_mu = int(f_local.shape[-1])
        local_mu_start = jnp.asarray(0, dtype=jnp.int32) if mu_start is None else jnp.asarray(mu_start, dtype=jnp.int32)
        local_mu_size = int(local_mu) if mu_size is None else int(mu_size)

        if sp_partitions > 1:
            species_start = lax.axis_index("sp") * local_sp
            ohms_arrays = _local_species_arrays(
                static.ohms_arrays,
                species_start,
                local_sp,
                _OHMS_SPECIES_ARRAY_KEYS,
            )
            if include_static:
                static_species_params = lax.dynamic_slice_in_dim(
                    static.static_species_params,
                    species_start,
                    local_sp,
                    axis=0,
                )
            else:
                static_species_params = None
        else:
            species_start = 0
            ohms_arrays = static.ohms_arrays
            static_species_params = static.static_species_params if include_static else None

        ohms_arrays = _local_velocity_arrays(ohms_arrays, mesh, local_vp, local_mu)
        static_arrays = _local_velocity_arrays(static.static_arrays, mesh, local_vp, local_mu) if include_static else None
        collision_arrays = _local_velocity_arrays(static.collision_arrays, mesh, local_vp, local_mu) if coll_active else None

        b_prefactors = ohms_arrays["b_prefactors"]
        prefac_bps = ohms_arrays["prefac_bps"]
        vp = ohms_arrays["vp"]
        vp_weights = ohms_arrays["vp_weights"]
        mu_weights = ohms_arrays["mu_weights"]
        quadrature = make_velocity_quadrature(vp, jnp.ones_like(mu_weights), vp_weights, mu_weights)
        velocity_area_vp = velocity_moment_weights(quadrature, GYRO_VP_MOMENT_BASIS)[0]
        velocity_area_vp2 = velocity_area_vp * vp[:, None]

        if phi_partitions > 1:
            prev_perm = tuple((source, (source + 1) % phi_partitions) for source in range(phi_partitions))
            next_perm = tuple((source, (source - 1) % phi_partitions) for source in range(phi_partitions))
            prev_halos = lax.ppermute(
                (f_local[-halo:], phi_local[-halo:], apar_local[-halo:], bpar_local[-halo:]),
                axis_name="phi",
                perm=prev_perm,
            )
            next_halos = lax.ppermute(
                (f_local[:halo], phi_local[:halo], apar_local[:halo], bpar_local[:halo]),
                axis_name="phi",
                perm=next_perm,
            )
            f_window = jnp.concatenate([prev_halos[0], f_local, next_halos[0]], axis=0)
            phi_window = jnp.concatenate([prev_halos[1], phi_local, next_halos[1]], axis=0)
            apar_window = jnp.concatenate([prev_halos[2], apar_local, next_halos[2]], axis=0)
            bpar_window = jnp.concatenate([prev_halos[3], bpar_local, next_halos[3]], axis=0)
        else:
            f_window = f_local
            phi_window = phi_local
            apar_window = apar_local
            bpar_window = bpar_local

        def static_mu_rhs(mu_index):
            if static_arrays is None:
                return jnp.zeros_like(lax.dynamic_slice_in_dim(f_local, mu_index, 1, axis=-1))
            arrays_mu = _local_mu_arrays(static_arrays, mu_index, 1)
            static_mu = static._replace(static_arrays=arrays_mu)
            f_mu_local = lax.dynamic_slice_in_dim(f_local, mu_index, 1, axis=-1)
            kwargs = {}
            if vp_partitions > 1:
                f_vp_window = _with_vp_halos(f_mu_local, vp_partitions=vp_partitions)
                vp_spacing = static.ohms_arrays["vp"][1] - static.ohms_arrays["vp"][0]
                vp_pair = jnp.asarray([0.0, vp_spacing], dtype=f_local.dtype)
                dfdvp_window = centered_derivative_4th(f_vp_window, vp_pair)
                hyp_window = hyperdiffusion_4th(f_vp_window, static.static_prefactors["prefac_hyp_vp"])
                vp_slice = slice(VP_STENCIL_HALO_WIDTH, VP_STENCIL_HALO_WIDTH + local_vp)
                dfdvp_mu_local = dfdvp_window[..., vp_slice, :]
                hyp_vp_mu_local = hyp_window[..., vp_slice, :]
                if phi_partitions > 1:
                    dummy_halo = jnp.zeros_like(dfdvp_mu_local[:halo])
                    kwargs["dfdvp_window"] = jnp.concatenate([dummy_halo, dfdvp_mu_local, dummy_halo], axis=0)
                    kwargs["hyp_vp_window"] = jnp.concatenate(
                        [
                            jnp.zeros_like(hyp_vp_mu_local[:halo]),
                            hyp_vp_mu_local,
                            jnp.zeros_like(hyp_vp_mu_local[:halo]),
                        ],
                        axis=0,
                    )
                else:
                    kwargs["dfdvp"] = dfdvp_mu_local
                    kwargs["hyp_vp"] = hyp_vp_mu_local
            if phi_partitions > 1:
                return static_rhs_phi_window(
                    lax.dynamic_slice_in_dim(f_window, mu_index, 1, axis=-1),
                    phi_window,
                    apar_window,
                    bpar_window,
                    static_mu,
                    local_size=local_phi_size,
                    static_species_params=static_species_params,
                    **kwargs,
                )
            return static_rhs(
                f_mu_local,
                phi_local,
                apar_local,
                bpar_local,
                static_mu,
                static_species_params=static_species_params,
                **kwargs,
            )

        def collision_mu_rhs(mu_index):
            if not coll_active:
                return jnp.zeros_like(lax.dynamic_slice_in_dim(f_local, mu_index, 1, axis=-1))
            from .collision_operator import _jax_bgk_collision_kernel_from_moments

            arrays_mu = _local_mu_arrays(collision_arrays, mu_index, 1)
            f_mu = lax.dynamic_slice_in_dim(f_local, mu_index, 1, axis=-1)
            return jax.vmap(
                lambda f_plane, moments_plane, collog_plane: _jax_bgk_collision_kernel_from_moments(
                    f_plane,
                    moments_plane,
                    collog_plane,
                    arrays_mu,
                    static.collision_params,
                    species_offset=species_start,
                )
            )(f_mu, moments_local, collog_local)

        def body(mu_index, carry):
            b_base_acc, b_curl_acc = carry
            if include_static and include_collision:
                df_mu = static_mu_rhs(mu_index) + collision_mu_rhs(mu_index)
            elif include_static:
                df_mu = static_mu_rhs(mu_index)
            else:
                df_mu = collision_mu_rhs(mu_index)
            weights_mu = lax.dynamic_slice_in_dim(velocity_area_vp, mu_index, 1, axis=1)
            weights_vp_mu = lax.dynamic_slice_in_dim(velocity_area_vp2, mu_index, 1, axis=1)
            b_base_mu = _reduce_species_velocity_layout(
                df_mu,
                b_prefactors,
                weights_mu,
            )
            b_curl_mu = _reduce_species_velocity_layout(
                df_mu,
                b_prefactors,
                weights_vp_mu,
                species_factor=prefac_bps,
            )
            return b_base_acc + b_base_mu, b_curl_acc + b_curl_mu

        zero_df_mu = jnp.zeros_like(lax.dynamic_slice_in_dim(f_local, 0, 1, axis=-1))
        zero_weights_mu = lax.dynamic_slice_in_dim(velocity_area_vp, 0, 1, axis=1)
        zero_weights_vp_mu = lax.dynamic_slice_in_dim(velocity_area_vp2, 0, 1, axis=1)
        zero_b_base = _reduce_species_velocity_layout(
            zero_df_mu,
            b_prefactors,
            zero_weights_mu,
        )
        zero_b_curl = _reduce_species_velocity_layout(
            zero_df_mu,
            b_prefactors,
            zero_weights_vp_mu,
            species_factor=prefac_bps,
        )

        b_base, b_curl = lax.fori_loop(
            local_mu_start,
            local_mu_start + local_mu_size,
            body,
            (zero_b_base, zero_b_curl),
        )

        b_ohm = _finish_ohm_b_input(
            b_base,
            b_curl,
            ohms_arrays["abs_b"],
            ohms_arrays["curl_normb_y"],
            ohms_arrays["is_compute"],
        )
        return _psum_over_active_reduction_axes(b_ohm, mesh)

    if coll_active:
        @jax.shard_map(
            mesh=mesh,
            in_specs=(
                f_spec,
                P("phi", None),
                P("phi", None),
                P("phi", None),
                _field_partition_spec_for_rank(collog.ndim),
                _field_partition_spec_for_rank(collision_moments.ndim),
            ),
            out_specs=field_spec,
            axis_names=axis_names,
            check_vma=False,
        )
        def ohms_body(f_local, phi_local, apar_local, bpar_local, collog_local, moments_local):
            return component_body(f_local, phi_local, apar_local, bpar_local, collog_local, moments_local)

        return ohms_body(f, phi, apar, bpar, collog, collision_moments)

    collog_dummy = jnp.zeros_like(phi)
    moments_dummy = jnp.zeros((*phi.shape, 3, int(f.shape[1])), dtype=f.dtype)

    @jax.shard_map(
        mesh=mesh,
        in_specs=(
            f_spec,
            P("phi", None),
            P("phi", None),
            P("phi", None),
            _field_partition_spec_for_rank(collog_dummy.ndim),
            _field_partition_spec_for_rank(moments_dummy.ndim),
        ),
        out_specs=field_spec,
        axis_names=axis_names,
        check_vma=False,
    )
    def ohms_body(f_local, phi_local, apar_local, bpar_local, collog_local, moments_local):
        return component_body(f_local, phi_local, apar_local, bpar_local, collog_local, moments_local)

    return ohms_body(f, phi, apar, bpar, collog_dummy, moments_dummy)


def static_rhs_mu_chunk_sharded_spmd(stage_state, static: JaxStaticContext, layout, mu_start, *, mu_size: int | None = None):
    """Compute a local-mu static RHS chunk for instrumentation/low-memory execution."""

    from jax import lax
    from jax.sharding import PartitionSpec as P

    mesh = _runtime_mesh_from_layout(layout)
    _require_supported_runtime_layout(layout, context="static_rhs_mu_chunk_sharded_spmd")
    _require_divisible_species(stage_state.f, mesh, context="static_rhs_mu_chunk_sharded_spmd")
    _require_divisible_vp(stage_state.f, mesh, context="static_rhs_mu_chunk_sharded_spmd")
    _require_divisible_mu(stage_state.f, mesh, context="static_rhs_mu_chunk_sharded_spmd")

    f = stage_state.f
    mu_partitions = _runtime_axis_size(mesh, "mu")
    local_mu_size = int(f.shape[-1]) // mu_partitions
    mu_size = local_mu_size if mu_size is None else int(mu_size)
    if mu_size <= 0:
        raise ValueError(f"mu_size must be positive; got {mu_size}")
    if mu_size > local_mu_size:
        raise ValueError(f"mu_size cannot exceed local mu size; got mu_size={mu_size}, local_mu_size={local_mu_size}")
    phi = _field_state_to_compressed(stage_state.phi, static)
    apar = _field_state_to_compressed(stage_state.apar, static)
    bpar = _field_state_to_compressed(stage_state.bpar, static)
    phi_partitions = _runtime_axis_size(mesh, "phi")
    vp_partitions = _runtime_axis_size(mesh, "vp")
    sp_partitions = _runtime_axis_size(mesh, "sp")
    n_phi = int(f.shape[0])
    if n_phi % phi_partitions != 0:
        raise ValueError(
            "static_rhs_mu_chunk_sharded_spmd requires n_phi divisible by phi_partitions; "
            f"got n_phi={n_phi}, phi_partitions={phi_partitions}"
        )
    local_phi_size = n_phi // phi_partitions
    halo = PHI_STATIC_RHS_HALO_WIDTH
    if phi_partitions > 1 and local_phi_size < halo:
        raise ValueError(
            "static_rhs_mu_chunk_sharded_spmd requires at least "
            f"{halo} local phi planes per shard; got local_size={local_phi_size}"
        )

    f_spec = _runtime_f_partition_spec(mesh)
    mu_chunk_spec = P("phi", "sp", None, "vp", None)
    axis_names = _runtime_axis_names(mesh)

    @jax.shard_map(
        mesh=mesh,
        in_specs=(f_spec, P("phi", None), P("phi", None), P("phi", None), P()),
        out_specs=mu_chunk_spec,
        axis_names=axis_names,
        check_vma=False,
    )
    def static_mu_body(f_local, phi_local, apar_local, bpar_local, mu_start_local):
        local_sp = int(f_local.shape[1])
        local_vp = int(f_local.shape[-2])
        local_mu = int(f_local.shape[-1])
        mu_start_local = jnp.asarray(mu_start_local, dtype=jnp.int32)

        if sp_partitions > 1:
            species_start = lax.axis_index("sp") * local_sp
            static_species_params = lax.dynamic_slice_in_dim(
                static.static_species_params,
                species_start,
                local_sp,
                axis=0,
            )
        else:
            static_species_params = static.static_species_params

        static_arrays = _local_velocity_arrays(static.static_arrays, mesh, local_vp, local_mu)
        static_arrays = _local_mu_arrays(static_arrays, mu_start_local, mu_size)
        static_mu = static._replace(static_arrays=static_arrays)
        f_mu_local = lax.dynamic_slice_in_dim(f_local, mu_start_local, mu_size, axis=-1)

        dfdvp_mu_local = None
        hyp_vp_mu_local = None
        if vp_partitions > 1:
            f_vp_window = _with_vp_halos(f_mu_local, vp_partitions=vp_partitions)
            vp_spacing = static.ohms_arrays["vp"][1] - static.ohms_arrays["vp"][0]
            vp_pair = jnp.asarray([0.0, vp_spacing], dtype=f_local.dtype)
            dfdvp_window = centered_derivative_4th(f_vp_window, vp_pair)
            hyp_window = hyperdiffusion_4th(f_vp_window, static.static_prefactors["prefac_hyp_vp"])
            vp_slice = slice(VP_STENCIL_HALO_WIDTH, VP_STENCIL_HALO_WIDTH + local_vp)
            dfdvp_mu_local = dfdvp_window[..., vp_slice, :]
            hyp_vp_mu_local = hyp_window[..., vp_slice, :]

        if phi_partitions > 1:
            prev_perm = tuple((source, (source + 1) % phi_partitions) for source in range(phi_partitions))
            next_perm = tuple((source, (source - 1) % phi_partitions) for source in range(phi_partitions))
            prev_halos = lax.ppermute(
                (f_local[-halo:], phi_local[-halo:], apar_local[-halo:], bpar_local[-halo:]),
                axis_name="phi",
                perm=prev_perm,
            )
            next_halos = lax.ppermute(
                (f_local[:halo], phi_local[:halo], apar_local[:halo], bpar_local[:halo]),
                axis_name="phi",
                perm=next_perm,
            )
            f_window = jnp.concatenate([prev_halos[0], f_local, next_halos[0]], axis=0)
            phi_window = jnp.concatenate([prev_halos[1], phi_local, next_halos[1]], axis=0)
            apar_window = jnp.concatenate([prev_halos[2], apar_local, next_halos[2]], axis=0)
            bpar_window = jnp.concatenate([prev_halos[3], bpar_local, next_halos[3]], axis=0)
            kwargs = {}
            if dfdvp_mu_local is not None:
                dummy_halo = jnp.zeros_like(dfdvp_mu_local[:halo])
                kwargs["dfdvp_window"] = jnp.concatenate([dummy_halo, dfdvp_mu_local, dummy_halo], axis=0)
                kwargs["hyp_vp_window"] = jnp.concatenate(
                    [jnp.zeros_like(hyp_vp_mu_local[:halo]), hyp_vp_mu_local, jnp.zeros_like(hyp_vp_mu_local[:halo])],
                    axis=0,
                )
            return static_rhs_phi_window(
                lax.dynamic_slice_in_dim(f_window, mu_start_local, mu_size, axis=-1),
                phi_window,
                apar_window,
                bpar_window,
                static_mu,
                local_size=local_phi_size,
                static_species_params=static_species_params,
                **kwargs,
            )

        kwargs = {}
        if dfdvp_mu_local is not None:
            kwargs["dfdvp"] = dfdvp_mu_local
            kwargs["hyp_vp"] = hyp_vp_mu_local
        return static_rhs(
            f_mu_local,
            phi_local,
            apar_local,
            bpar_local,
            static_mu,
            static_species_params=static_species_params,
            **kwargs,
        )

    return static_mu_body(f, phi, apar, bpar, mu_start)


def ohm_b_project_mu_chunk_sharded_spmd(df_mu, static: JaxStaticContext, layout, mu_start):
    """Project one local-mu RHS chunk into the low-dimensional Ohm RHS buffer."""

    from jax import lax
    from jax.sharding import PartitionSpec as P

    mesh = _runtime_mesh_from_layout(layout)
    _require_supported_runtime_layout(layout, context="ohm_b_project_mu_chunk_sharded_spmd")
    sp_partitions = _runtime_axis_size(mesh, "sp")
    vp_partitions = _runtime_axis_size(mesh, "vp")
    mu_partitions = _runtime_axis_size(mesh, "mu")
    _require_divisible_species(df_mu, mesh, context="ohm_b_project_mu_chunk_sharded_spmd")
    _require_divisible_vp(df_mu, mesh, context="ohm_b_project_mu_chunk_sharded_spmd")
    global_mu_size = int(static.ohms_arrays["mu_weights"].shape[0])
    if global_mu_size % mu_partitions != 0:
        raise ValueError(
            "ohm_b_project_mu_chunk_sharded_spmd requires mu grid divisible by mu_partitions; "
            f"got n_mu={global_mu_size}, mu_partitions={mu_partitions}"
        )
    local_mu_shard_size = global_mu_size // mu_partitions

    mu_chunk_spec = P("phi", "sp", None, "vp", None)
    field_spec = _field_partition_spec_for_rank(df_mu.ndim - 3)

    @jax.shard_map(
        mesh=mesh,
        in_specs=(mu_chunk_spec, P()),
        out_specs=field_spec,
        axis_names=_runtime_axis_names(mesh),
        check_vma=False,
    )
    def project_body(df_local, mu_start_local):
        local_sp = int(df_local.shape[1])
        local_vp = int(df_local.shape[-2])
        local_mu = int(df_local.shape[-1])
        if sp_partitions > 1:
            species_start = lax.axis_index("sp") * local_sp
            arrays_local = _local_species_arrays(
                static.ohms_arrays,
                species_start,
                local_sp,
                _OHMS_SPECIES_ARRAY_KEYS,
            )
        else:
            arrays_local = static.ohms_arrays
        if vp_partitions > 1:
            arrays_local = _local_vp_arrays(arrays_local, lax.axis_index("vp") * local_vp, local_vp)
        mu_start_local = jnp.asarray(mu_start_local, dtype=jnp.int32)
        if mu_partitions > 1:
            mu_start_global = lax.axis_index("mu") * local_mu_shard_size + mu_start_local
        else:
            mu_start_global = mu_start_local
        arrays_local = _local_mu_arrays(arrays_local, mu_start_global, local_mu)
        b_prefactors = arrays_local["b_prefactors"]
        prefac_bps = arrays_local["prefac_bps"]
        vp = arrays_local["vp"]
        vp_weights = arrays_local["vp_weights"]
        mu_weights = arrays_local["mu_weights"]
        quadrature = make_velocity_quadrature(vp, jnp.ones_like(mu_weights), vp_weights, mu_weights)
        velocity_area_vp = velocity_moment_weights(quadrature, GYRO_VP_MOMENT_BASIS)[0]
        velocity_area_vp2 = velocity_area_vp * vp[:, None]
        b_base = _reduce_species_velocity_layout(
            df_local,
            b_prefactors,
            velocity_area_vp,
        )
        b_curl = _reduce_species_velocity_layout(
            df_local,
            b_prefactors,
            velocity_area_vp2,
            species_factor=prefac_bps,
        )
        b_ohm = _finish_ohm_b_input(
            b_base,
            b_curl,
            arrays_local["abs_b"],
            arrays_local["curl_normb_y"],
            arrays_local["is_compute"],
        )
        return _psum_over_active_reduction_axes(b_ohm, mesh)

    return project_body(df_mu, mu_start)


def static_ohm_b_local_components_sharded_spmd(stage_state, static: JaxStaticContext, layout):
    """Project static RHS to low-dimensional Ohm-b components without a collective.

    This is the sectioned-runtime fast path for the static Ohm RHS.  It keeps
    the phi halo exchange inside the static RHS executable, but returns local
    ``b_base``/``b_curl`` contributions with explicit runtime reduction axes.
    The cross-axis reduction is performed by
    ``finish_static_ohm_b_components_sharded_spmd`` in a separate executable.
    """

    from jax import lax
    from jax.sharding import PartitionSpec as P

    mesh = _runtime_mesh_from_layout(layout)
    _require_supported_runtime_layout(layout, context="static_ohm_b_local_components_sharded_spmd")
    if _runtime_axis_size(mesh, "vp") > 1:
        raise NotImplementedError("static_ohm_b_local_components_sharded_spmd currently supports vp_partitions=1 only")
    _require_divisible_species(stage_state.f, mesh, context="static_ohm_b_local_components_sharded_spmd")
    _require_divisible_mu(stage_state.f, mesh, context="static_ohm_b_local_components_sharded_spmd")

    f = stage_state.f
    phi = _field_state_to_compressed(stage_state.phi, static)
    apar = _field_state_to_compressed(stage_state.apar, static)
    bpar = _field_state_to_compressed(stage_state.bpar, static)
    phi_partitions = _runtime_axis_size(mesh, "phi")
    sp_partitions = _runtime_axis_size(mesh, "sp")
    n_phi = int(f.shape[0])
    if n_phi % phi_partitions != 0:
        raise ValueError(
            "static_ohm_b_local_components_sharded_spmd requires n_phi divisible by phi_partitions; "
            f"got n_phi={n_phi}, phi_partitions={phi_partitions}"
        )
    local_phi_size = n_phi // phi_partitions
    halo = PHI_STATIC_RHS_HALO_WIDTH
    if phi_partitions > 1 and local_phi_size < halo:
        raise ValueError(
            "static_ohm_b_local_components_sharded_spmd requires at least "
            f"{halo} local phi planes per shard; got local_size={local_phi_size}"
        )

    f_spec = _runtime_f_partition_spec(mesh)
    component_spec = P("sp", "vp", "mu", "phi", None)
    axis_names = _runtime_axis_names(mesh)

    @jax.shard_map(
        mesh=mesh,
        in_specs=(f_spec, P("phi", None), P("phi", None), P("phi", None)),
        out_specs=(component_spec, component_spec),
        axis_names=axis_names,
        check_vma=False,
    )
    def component_body(f_local, phi_local, apar_local, bpar_local):
        local_sp = int(f_local.shape[1])
        local_vp = int(f_local.shape[-2])
        local_mu = int(f_local.shape[-1])
        if sp_partitions > 1:
            species_start = lax.axis_index("sp") * local_sp
            ohms_arrays = _local_species_arrays(
                static.ohms_arrays,
                species_start,
                local_sp,
                _OHMS_SPECIES_ARRAY_KEYS,
            )
            static_species_params = lax.dynamic_slice_in_dim(
                static.static_species_params,
                species_start,
                local_sp,
                axis=0,
            )
        else:
            ohms_arrays = static.ohms_arrays
            static_species_params = static.static_species_params

        ohms_arrays = _local_velocity_arrays(ohms_arrays, mesh, local_vp, local_mu)
        static_arrays = _local_velocity_arrays(static.static_arrays, mesh, local_vp, local_mu)
        b_prefactors = ohms_arrays["b_prefactors"]
        prefac_bps = ohms_arrays["prefac_bps"]
        vp = ohms_arrays["vp"]
        vp_weights = ohms_arrays["vp_weights"]
        mu_weights = ohms_arrays["mu_weights"]
        quadrature = make_velocity_quadrature(vp, jnp.ones_like(mu_weights), vp_weights, mu_weights)
        velocity_area_vp = velocity_moment_weights(quadrature, GYRO_VP_MOMENT_BASIS)[0]
        velocity_area_vp2 = velocity_area_vp * vp[:, None]

        if phi_partitions > 1:
            prev_perm = tuple((source, (source + 1) % phi_partitions) for source in range(phi_partitions))
            next_perm = tuple((source, (source - 1) % phi_partitions) for source in range(phi_partitions))
            prev_halos = lax.ppermute(
                (f_local[-halo:], phi_local[-halo:], apar_local[-halo:], bpar_local[-halo:]),
                axis_name="phi",
                perm=prev_perm,
            )
            next_halos = lax.ppermute(
                (f_local[:halo], phi_local[:halo], apar_local[:halo], bpar_local[:halo]),
                axis_name="phi",
                perm=next_perm,
            )
            f_window = jnp.concatenate([prev_halos[0], f_local, next_halos[0]], axis=0)
            phi_window = jnp.concatenate([prev_halos[1], phi_local, next_halos[1]], axis=0)
            apar_window = jnp.concatenate([prev_halos[2], apar_local, next_halos[2]], axis=0)
            bpar_window = jnp.concatenate([prev_halos[3], bpar_local, next_halos[3]], axis=0)
        else:
            f_window = f_local
            phi_window = phi_local
            apar_window = apar_local
            bpar_window = bpar_local

        def static_mu_rhs(mu_index):
            arrays_mu = _local_mu_arrays(static_arrays, mu_index, 1)
            static_mu = static._replace(static_arrays=arrays_mu)
            if phi_partitions > 1:
                return static_rhs_phi_window(
                    lax.dynamic_slice_in_dim(f_window, mu_index, 1, axis=-1),
                    phi_window,
                    apar_window,
                    bpar_window,
                    static_mu,
                    local_size=local_phi_size,
                    static_species_params=static_species_params,
                )
            return static_rhs(
                lax.dynamic_slice_in_dim(f_local, mu_index, 1, axis=-1),
                phi_local,
                apar_local,
                bpar_local,
                static_mu,
                static_species_params=static_species_params,
            )

        def body(mu_index, carry):
            b_base_acc, b_curl_acc = carry
            df_mu = static_mu_rhs(mu_index)
            weights_mu = lax.dynamic_slice_in_dim(velocity_area_vp, mu_index, 1, axis=1)
            weights_vp_mu = lax.dynamic_slice_in_dim(velocity_area_vp2, mu_index, 1, axis=1)
            b_base_mu = _reduce_species_velocity_layout(
                df_mu,
                b_prefactors,
                weights_mu,
            )
            b_curl_mu = _reduce_species_velocity_layout(
                df_mu,
                b_prefactors,
                weights_vp_mu,
                species_factor=prefac_bps,
            )
            return b_base_acc + b_base_mu, b_curl_acc + b_curl_mu

        zero_df_mu = jnp.zeros_like(lax.dynamic_slice_in_dim(f_local, 0, 1, axis=-1))
        zero_weights_mu = lax.dynamic_slice_in_dim(velocity_area_vp, 0, 1, axis=1)
        zero_weights_vp_mu = lax.dynamic_slice_in_dim(velocity_area_vp2, 0, 1, axis=1)
        zero_b_base = _reduce_species_velocity_layout(
            zero_df_mu,
            b_prefactors,
            zero_weights_mu,
        )
        zero_b_curl = _reduce_species_velocity_layout(
            zero_df_mu,
            b_prefactors,
            zero_weights_vp_mu,
            species_factor=prefac_bps,
        )
        b_base, b_curl = lax.fori_loop(
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(local_mu, dtype=jnp.int32),
            body,
            (zero_b_base, zero_b_curl),
        )
        return b_base[None, None, None, ...], b_curl[None, None, None, ...]

    return component_body(f, phi, apar, bpar)


def finish_static_ohm_b_components_sharded_spmd(b_base_parts, b_curl_parts, static: JaxStaticContext, layout):
    """Reduce local static Ohm-b components and finish the physical RHS buffer."""

    from jax.sharding import PartitionSpec as P

    mesh = _runtime_mesh_from_layout(layout)
    _require_supported_runtime_layout(layout, context="finish_static_ohm_b_components_sharded_spmd")
    component_spec = P("sp", "vp", "mu", "phi", None)
    field_spec = _field_partition_spec_for_rank(b_base_parts.ndim - 3)

    @jax.shard_map(
        mesh=mesh,
        in_specs=(component_spec, component_spec),
        out_specs=field_spec,
        axis_names=_runtime_axis_names(mesh),
        check_vma=False,
    )
    def finish_body(b_base_local, b_curl_local):
        b_base = jnp.sum(b_base_local, axis=(0, 1, 2))
        b_curl = jnp.sum(b_curl_local, axis=(0, 1, 2))
        b_ohm = _finish_ohm_b_input(
            b_base,
            b_curl,
            static.ohms_arrays["abs_b"],
            static.ohms_arrays["curl_normb_y"],
            static.ohms_arrays["is_compute"],
        )
        return _psum_over_active_reduction_axes(b_ohm, mesh)

    return finish_body(b_base_parts, b_curl_parts)


def static_ohm_b_vp_terms_reduced(f, phi, apar, bpar, static: JaxStaticContext):
    """Reduce the static Ohm-b ``vp_adv * dfdvp + hyp_vp`` contribution.

    This is the first analytic-moment component for static Ohm-b.  It applies
    the exact discrete adjoints of the zero-padded ``vp`` derivative and
    hyperdiffusion stencils, so the output matches projecting the materialized
    ``vp_adv`` and ``hyp_vp`` terms but avoids constructing those 5D arrays.
    """

    from .static_operator import prepare_field_terms_toroidal

    phi = _field_state_to_compressed(phi, static)
    apar = _field_state_to_compressed(apar, static)
    bpar = _field_state_to_compressed(bpar, static)
    arrays = static.static_arrays
    prefactors = static.static_prefactors
    ohms_arrays = static.ohms_arrays
    vp = arrays["vp"]
    mu = arrays["mu"]
    vp_weights = ohms_arrays["vp_weights"]
    mu_weights = ohms_arrays["mu_weights"]
    quadrature = make_velocity_quadrature(vp, jnp.ones_like(mu_weights), vp_weights, mu_weights)
    velocity_area_vp = velocity_moment_weights(quadrature, GYRO_VP_MOMENT_BASIS)[0]
    velocity_area_vp2 = velocity_area_vp * vp[:, None]

    species_params_stack = static.static_species_params
    b_prefactors = ohms_arrays["b_prefactors"]
    ohm_prefac_bps = ohms_arrays["prefac_bps"]

    def species_body(species_index, species_params):
        mass, charge, temp_scaling, prefac_bpar, with_em_flutter_param = species_params
        prefac_bps = jnp.sqrt(2.0 * mass * temp_scaling) * prefactors["rho_over_l"] / charge
        prefac_orth = prefactors["rho_over_l"] / charge
        prefac_par = 1.0 / jnp.sqrt(2.0 * mass * temp_scaling)
        prefac_flutter_vp = with_em_flutter_param * prefactors["rho_over_l"] / jnp.sqrt(
            2.0 * mass * temp_scaling
        )
        f_species = f[:, species_index]

        def phi_body(phi_index):
            field_terms = prepare_field_terms_toroidal(
                phi,
                apar,
                bpar,
                phi_index,
                arrays,
                prefactors,
                with_bpar=True,
                with_nlin_polarization=True,
            )
            grad_h_x = (
                temp_scaling * mu[None, :] * arrays["dabs_bdx"][:, None]
                + charge * field_terms["dphidx"][:, None]
                + mass * field_terms["dh2dx"][:, None]
                + prefac_bpar * mu[None, :] * field_terms["dbpdx"][:, None]
            )
            grad_h_y = (
                temp_scaling * mu[None, :] * arrays["dabs_bdy"][:, None]
                + charge * field_terms["dphidy"][:, None]
                + mass * field_terms["dh2dy"][:, None]
                + prefac_bpar * mu[None, :] * field_terms["dbpdy"][:, None]
            )
            grad_h_z = (
                temp_scaling * mu[None, :] * arrays["dabs_bdz"][:, None]
                + charge * field_terms["dphidz"][:, None]
                + mass * field_terms["dh2dz"][:, None]
                + prefac_bpar * mu[None, :] * field_terms["dbpdz"][:, None]
            )
            curvature_grad = (
                -arrays["dgyzdy_over_g"][:, None] * grad_h_x
                + (arrays["dgyzdx_over_g"] - arrays["dgyxdz_over_g"])[:, None] * grad_h_y
                + arrays["dgyxdy_over_g"][:, None] * grad_h_z
            )
            flutter_grad = (
                grad_h_x * (field_terms["dadz"] - arrays["gyz"] * field_terms["dady"])[:, None]
                + grad_h_z * (arrays["gyx"] * field_terms["dady"] - field_terms["dadx"])[:, None]
                + grad_h_y * (arrays["gyz"] * field_terms["dadx"] - arrays["gyx"] * field_terms["dadz"])[:, None]
            )
            vp_adv_coeff = (
                prefac_par * arrays["abs_b"][:, None, None] * grad_h_y[:, None, :]
                - prefac_orth * curvature_grad[:, None, :] * vp[None, :, None]
                - prefac_flutter_vp * arrays["inv_g"][:, None, None] * flutter_grad[:, None, :]
            )
            bps = arrays["abs_b"][:, None, None] + prefac_bps * arrays["curl_normb_y"][:, None, None] * vp[
                None, :, None
            ]
            is_compute = arrays["is_compute"][:, None, None]
            base_adv_weight = (
                b_prefactors[species_index]
                * velocity_area_vp[None, :, :]
                * is_compute
                * vp_adv_coeff
                / bps
            )
            curl_adv_weight = (
                b_prefactors[species_index]
                * ohm_prefac_bps[species_index]
                * velocity_area_vp2[None, :, :]
                * is_compute
                * vp_adv_coeff
                / bps
            )
            base_hyp_weight = b_prefactors[species_index] * velocity_area_vp[None, :, :] * is_compute
            curl_hyp_weight = (
                b_prefactors[species_index]
                * ohm_prefac_bps[species_index]
                * velocity_area_vp2[None, :, :]
                * is_compute
            )
            f_plane = f_species[phi_index]

            def reduce_with(weight):
                return lambda target_v, source: jnp.einsum("mvl,mvl->m", source, weight[:, target_v, :])

            base_adv = shifted_derivative_reduction(
                f_plane,
                vp,
                reduce_with(base_adv_weight),
            )
            curl_adv = shifted_derivative_reduction(
                f_plane,
                vp,
                reduce_with(curl_adv_weight),
            )
            base_hyp = shifted_hyperdiffusion_reduction(
                f_plane,
                prefactors["prefac_hyp_vp"],
                reduce_with(base_hyp_weight),
            )
            curl_hyp = shifted_hyperdiffusion_reduction(
                f_plane,
                prefactors["prefac_hyp_vp"],
                reduce_with(curl_hyp_weight),
            )
            return base_adv + base_hyp, curl_adv + curl_hyp

        return jax.vmap(phi_body)(jnp.arange(f.shape[0]))

    base_by_species, curl_by_species = jax.vmap(species_body)(jnp.arange(f.shape[1]), species_params_stack)
    return jnp.sum(base_by_species, axis=0), jnp.sum(curl_by_species, axis=0)


def static_ohm_b_spatial_derivative_terms_reduced(f, phi, apar, bpar, static: JaxStaticContext):
    """Reduce static Ohm-b terms proportional to ``dfdx``, ``dfdy`` and ``dfdz``.

    This covers the linear spatial-derivative pieces of ``bx_adv`` and
    ``bs_adv`` in ``static_species_kernel``.  It intentionally excludes the
    Arakawa bracket and hyperdiffusion/buffer terms, which are separate
    analytic-moment blocks.
    """

    from .static_operator import prepare_field_terms_toroidal

    phi = _field_state_to_compressed(phi, static)
    apar = _field_state_to_compressed(apar, static)
    bpar = _field_state_to_compressed(bpar, static)
    arrays = static.static_arrays
    prefactors = static.static_prefactors
    ohms_arrays = static.ohms_arrays
    vp = arrays["vp"]
    mu = arrays["mu"]
    vp_weights = ohms_arrays["vp_weights"]
    mu_weights = ohms_arrays["mu_weights"]
    quadrature = make_velocity_quadrature(vp, jnp.ones_like(mu_weights), vp_weights, mu_weights)
    velocity_area_vp = velocity_moment_weights(quadrature, GYRO_VP_MOMENT_BASIS)[0]
    velocity_area_vp2 = velocity_area_vp * vp[:, None]

    species_params_stack = static.static_species_params
    b_prefactors = ohms_arrays["b_prefactors"]
    ohm_prefac_bps = ohms_arrays["prefac_bps"]
    xz_offsets = (
        (2, -1.0 / 12.0),
        (1, 2.0 / 3.0),
        (-1, -2.0 / 3.0),
        (-2, 1.0 / 12.0),
    )
    y_terms = (
        ("mm", "cd_mm", -2),
        ("m", "cd_m", -1),
        ("p", "cd_p", 1),
        ("pp", "cd_pp", 2),
    )

    def map_apply_plane(values, mapping):
        gathered = values[mapping["indices"]]
        return jnp.sum(mapping["data"][:, :, None, None] * gathered, axis=1)

    def reduce_with(weight):
        return lambda source: jnp.einsum("mvl,mvl->m", source, weight)

    def xz_reduce(f_plane, weight_x, weight_z):
        base_x = None
        base_z = None
        for offset, coefficient in xz_offsets:
            x_source = f_plane[arrays["neighbor"][(offset, 0)]]
            z_source = f_plane[arrays["neighbor"][(0, offset)]]
            x_term = prefactors["prefac_cd_xz"] * coefficient * reduce_with(weight_x)(x_source)
            z_term = prefactors["prefac_cd_xz"] * coefficient * reduce_with(weight_z)(z_source)
            base_x = x_term if base_x is None else base_x + x_term
            base_z = z_term if base_z is None else base_z + z_term
        return base_x, base_z

    def y_reduce(f_species, phi_index, weight_y):
        out = reduce_with(weight_y * arrays["y_prefac"]["cd_o"][:, None, None])(f_species[phi_index])
        for map_name, prefac_name, phi_offset in y_terms:
            source_phi = f_species[(phi_index + phi_offset) % f.shape[0]]
            mapped = map_apply_plane(source_phi, arrays["maps"][map_name])
            out = out + reduce_with(weight_y * arrays["y_prefac"][prefac_name][:, None, None])(mapped)
        return out

    def species_body(species_index, species_params):
        mass, charge, temp_scaling, prefac_bpar, with_em_flutter_param = species_params
        prefac_bps = jnp.sqrt(2.0 * mass * temp_scaling) * prefactors["rho_over_l"] / charge
        prefac_orth = prefactors["rho_over_l"] / charge
        prefac_par = 1.0 / jnp.sqrt(2.0 * mass * temp_scaling)
        prefac_flutter_xyz = with_em_flutter_param * jnp.sqrt(2.0 * temp_scaling / mass) * charge
        f_species = f[:, species_index]

        def phi_body(phi_index):
            field_terms = prepare_field_terms_toroidal(
                phi,
                apar,
                bpar,
                phi_index,
                arrays,
                prefactors,
                with_bpar=True,
                with_nlin_polarization=True,
            )
            grad_h_x = (
                temp_scaling * mu[None, :] * arrays["dabs_bdx"][:, None]
                + charge * field_terms["dphidx"][:, None]
                + mass * field_terms["dh2dx"][:, None]
                + prefac_bpar * mu[None, :] * field_terms["dbpdx"][:, None]
            )
            grad_h_y = (
                temp_scaling * mu[None, :] * arrays["dabs_bdy"][:, None]
                + charge * field_terms["dphidy"][:, None]
                + mass * field_terms["dh2dy"][:, None]
                + prefac_bpar * mu[None, :] * field_terms["dbpdy"][:, None]
            )
            grad_h_z = (
                temp_scaling * mu[None, :] * arrays["dabs_bdz"][:, None]
                + charge * field_terms["dphidz"][:, None]
                + mass * field_terms["dh2dz"][:, None]
                + prefac_bpar * mu[None, :] * field_terms["dbpdz"][:, None]
            )
            vp_grid = vp[None, :, None]
            grad_h_y_flutter = grad_h_y[:, None, :] - prefac_flutter_xyz * field_terms["dady"][
                :, None, None
            ] * vp_grid
            bx_x_coeff = -(
                temp_scaling * mu[None, None, :] * arrays["dabs_bdz"][:, None, None]
                - arrays["gyz"][:, None, None] * grad_h_y_flutter
            )
            bx_z_coeff = -(
                -temp_scaling * mu[None, None, :] * arrays["dabs_bdx"][:, None, None]
                + arrays["gyx"][:, None, None] * grad_h_y_flutter
            )
            bx_y_coeff = -(
                -arrays["gyx"][:, None, None]
                * (grad_h_z[:, None, :] - prefac_flutter_xyz * field_terms["dadz"][:, None, None] * vp_grid)
                + arrays["gyz"][:, None, None]
                * (grad_h_x[:, None, :] - prefac_flutter_xyz * field_terms["dadx"][:, None, None] * vp_grid)
            )
            bx_x_coeff = prefac_orth * arrays["inv_g"][:, None, None] * bx_x_coeff
            bx_y_coeff = prefac_orth * arrays["inv_g"][:, None, None] * bx_y_coeff
            bx_z_coeff = prefac_orth * arrays["inv_g"][:, None, None] * bx_z_coeff
            bs_x_coeff = (
                2.0
                * temp_scaling
                * prefac_orth
                * vp_grid
                * vp_grid
                * (-arrays["dgyzdy_over_g"][:, None, None])
            )
            bs_y_coeff = temp_scaling * (
                -2.0 * prefac_par * arrays["abs_b"][:, None, None] * vp_grid
                + 2.0
                * prefac_orth
                * vp_grid
                * vp_grid
                * (arrays["dgyzdx_over_g"] - arrays["dgyxdz_over_g"])[:, None, None]
            )
            bs_z_coeff = (
                2.0
                * temp_scaling
                * prefac_orth
                * vp_grid
                * vp_grid
                * arrays["dgyxdy_over_g"][:, None, None]
            )
            bps = arrays["abs_b"][:, None, None] + prefac_bps * arrays["curl_normb_y"][:, None, None] * vp_grid
            scale = arrays["is_compute"][:, None, None] / bps
            coeff_x = scale * (bx_x_coeff + bs_x_coeff)
            coeff_y = scale * (bx_y_coeff + bs_y_coeff)
            coeff_z = scale * (bx_z_coeff + bs_z_coeff)
            base_prefactor = b_prefactors[species_index] * velocity_area_vp[None, :, :]
            curl_prefactor = (
                b_prefactors[species_index] * ohm_prefac_bps[species_index] * velocity_area_vp2[None, :, :]
            )
            base_weight_x = base_prefactor * coeff_x
            base_weight_y = base_prefactor * coeff_y
            base_weight_z = base_prefactor * coeff_z
            curl_weight_x = curl_prefactor * coeff_x
            curl_weight_y = curl_prefactor * coeff_y
            curl_weight_z = curl_prefactor * coeff_z
            f_plane = f_species[phi_index]
            base_x, base_z = xz_reduce(f_plane, base_weight_x, base_weight_z)
            curl_x, curl_z = xz_reduce(f_plane, curl_weight_x, curl_weight_z)
            base_y = y_reduce(f_species, phi_index, base_weight_y)
            curl_y = y_reduce(f_species, phi_index, curl_weight_y)
            return base_x + base_y + base_z, curl_x + curl_y + curl_z

        return jax.vmap(phi_body)(jnp.arange(f.shape[0]))

    base_by_species, curl_by_species = jax.vmap(species_body)(jnp.arange(f.shape[1]), species_params_stack)
    return jnp.sum(base_by_species, axis=0), jnp.sum(curl_by_species, axis=0)


def static_ohm_b_diffusion_terms_reduced(f, static: JaxStaticContext):
    """Reduce static Ohm-b ``hyp_xz + hyp_y + buffer diffusion`` contributions."""

    arrays = static.static_arrays
    prefactors = static.static_prefactors
    ohms_arrays = static.ohms_arrays
    vp = arrays["vp"]
    vp_weights = ohms_arrays["vp_weights"]
    mu_weights = ohms_arrays["mu_weights"]
    quadrature = make_velocity_quadrature(vp, jnp.ones_like(mu_weights), vp_weights, mu_weights)
    velocity_area_vp = velocity_moment_weights(quadrature, GYRO_VP_MOMENT_BASIS)[0]
    velocity_area_vp2 = velocity_area_vp * vp[:, None]
    b_prefactors = ohms_arrays["b_prefactors"]
    prefac_bps = ohms_arrays["prefac_bps"]
    hyp_xz_terms = (
        ((-2, 0), 1.0),
        ((-1, 0), -8.0),
        ((-1, 1), 2.0),
        ((0, 0), 20.0),
        ((1, -1), 2.0),
        ((1, 0), -8.0),
        ((2, 0), 1.0),
        ((0, -2), 1.0),
        ((0, -1), -8.0),
        ((-1, -1), 2.0),
        ((1, 1), 2.0),
        ((0, 1), -8.0),
        ((0, 2), 1.0),
    )
    buffer_terms = (
        ((-1, 0), 1.0),
        ((1, 0), 1.0),
        ((0, -1), 1.0),
        ((0, 1), 1.0),
        ((0, 0), -4.0),
    )
    y_terms = (
        ("mm", "hyp_mm", -2),
        ("m", "hyp_m", -1),
        ("p", "hyp_p", 1),
        ("pp", "hyp_pp", 2),
    )

    def map_apply_plane(values, mapping):
        gathered = values[mapping["indices"]]
        return jnp.sum(mapping["data"][:, :, None, None] * gathered, axis=1)

    def reduce_with(weight):
        return lambda source: jnp.einsum("mvl,mvl->m", source, weight)

    def neighbor_source(f_plane, offset):
        if offset == (0, 0):
            return f_plane
        return f_plane[arrays["neighbor"][offset]]

    def xz_diffusion_reduce(f_plane, weight):
        out = None
        for offset, coefficient in hyp_xz_terms:
            source = neighbor_source(f_plane, offset)
            term = -prefactors["prefac_hyp_xz"] * coefficient * reduce_with(weight)(source)
            out = term if out is None else out + term
        buffer_weight = arrays["prefac_buffer"][:, None, None] * weight
        for offset, coefficient in buffer_terms:
            source = neighbor_source(f_plane, offset)
            term = coefficient * reduce_with(buffer_weight)(source)
            out = term if out is None else out + term
        return out

    def y_hyper_reduce(f_species, phi_index, weight):
        out = reduce_with(-weight * arrays["y_prefac"]["hyp_o"][:, None, None])(f_species[phi_index])
        for map_name, prefac_name, phi_offset in y_terms:
            source_phi = f_species[(phi_index + phi_offset) % f.shape[0]]
            mapped = map_apply_plane(source_phi, arrays["maps"][map_name])
            out = out + reduce_with(-weight * arrays["y_prefac"][prefac_name][:, None, None])(mapped)
        return out

    def species_body(species_index):
        f_species = f[:, species_index]
        base_weight = b_prefactors[species_index] * velocity_area_vp[None, :, :] * arrays["is_compute"][:, None, None]
        curl_weight = (
            b_prefactors[species_index]
            * prefac_bps[species_index]
            * velocity_area_vp2[None, :, :]
            * arrays["is_compute"][:, None, None]
        )

        def phi_body(phi_index):
            f_plane = f_species[phi_index]
            base = xz_diffusion_reduce(f_plane, base_weight)
            curl = xz_diffusion_reduce(f_plane, curl_weight)
            base = base + y_hyper_reduce(f_species, phi_index, base_weight)
            curl = curl + y_hyper_reduce(f_species, phi_index, curl_weight)
            return base, curl

        return jax.vmap(phi_body)(jnp.arange(f.shape[0]))

    base_by_species, curl_by_species = jax.vmap(species_body)(jnp.arange(f.shape[1]))
    return jnp.sum(base_by_species, axis=0), jnp.sum(curl_by_species, axis=0)


def static_ohm_b_arakawa_terms_reduced(f, phi, apar, bpar, static: JaxStaticContext):
    """Reduce the static Ohm-b Arakawa bracket contribution."""

    from .static_operator import prepare_field_terms_toroidal

    phi = _field_state_to_compressed(phi, static)
    apar = _field_state_to_compressed(apar, static)
    bpar = _field_state_to_compressed(bpar, static)
    arrays = static.static_arrays
    prefactors = static.static_prefactors
    ohms_arrays = static.ohms_arrays
    vp = arrays["vp"]
    mu = arrays["mu"]
    vp_weights = ohms_arrays["vp_weights"]
    mu_weights = ohms_arrays["mu_weights"]
    quadrature = make_velocity_quadrature(vp, jnp.ones_like(mu_weights), vp_weights, mu_weights)
    velocity_area_vp = velocity_moment_weights(quadrature, GYRO_VP_MOMENT_BASIS)[0]
    velocity_area_vp2 = velocity_area_vp * vp[:, None]
    species_params_stack = static.static_species_params
    b_prefactors = ohms_arrays["b_prefactors"]
    ohm_prefac_bps = ohms_arrays["prefac_bps"]
    arakawa_offsets = (
        (0, 1),
        (0, -1),
        (1, 0),
        (-1, 0),
        (1, 1),
        (1, -1),
        (-1, 1),
        (-1, -1),
    )

    def reduce_with(weight):
        return lambda source: jnp.einsum("mvl,mvl->m", source, weight)

    def arakawa_coefficients(zeta_base):
        z = {(ox, oz): zeta_base[arrays["neighbor"][(ox, oz)]] for ox in (-1, 0, 1) for oz in (-1, 0, 1)}
        return {
            (0, 1): (z[(1, 0)] - z[(-1, 0)]) + (z[(1, 1)] - z[(-1, 1)]),
            (0, -1): -(z[(1, 0)] - z[(-1, 0)]) + (z[(-1, -1)] - z[(1, -1)]),
            (1, 0): -(z[(0, 1)] - z[(0, -1)]) - z[(1, 1)] + z[(1, -1)],
            (-1, 0): (z[(0, 1)] - z[(0, -1)]) - z[(-1, -1)] + z[(-1, 1)],
            (1, 1): z[(1, 0)] - z[(0, 1)],
            (1, -1): -z[(1, 0)] + z[(0, -1)],
            (-1, 1): -z[(-1, 0)] + z[(0, 1)],
            (-1, -1): z[(-1, 0)] - z[(0, -1)],
        }

    def species_body(species_index, species_params):
        mass, charge, _temp_scaling, prefac_bpar, with_em_flutter_param = species_params
        prefac_bps = ohm_prefac_bps[species_index]
        prefac_orth = prefactors["rho_over_l"] / charge
        prefac_flutter_xyz = with_em_flutter_param * jnp.sqrt(2.0 * species_params[2] / mass) * charge
        f_species = f[:, species_index]

        def phi_body(phi_index):
            field_terms = prepare_field_terms_toroidal(
                phi,
                apar,
                bpar,
                phi_index,
                arrays,
                prefactors,
                with_bpar=True,
                with_nlin_polarization=True,
            )
            zeta_base = (
                charge * phi[phi_index, :, None, None]
                - prefac_flutter_xyz * apar[phi_index, :, None, None] * vp[None, :, None]
                + mass * field_terms["h2"][:, None, None]
                + prefac_bpar * bpar[phi_index, :, None, None] * mu[None, None, :]
            )
            coefficients = arakawa_coefficients(zeta_base)
            bps = arrays["abs_b"][:, None, None] + prefac_bps * arrays["curl_normb_y"][:, None, None] * vp[
                None, :, None
            ]
            common = (
                prefactors["prefac_arakawa"]
                * prefac_orth
                * arrays["inv_g"][:, None, None]
                * arrays["is_compute"][:, None, None]
                / bps
            )
            base_common = b_prefactors[species_index] * velocity_area_vp[None, :, :] * common
            curl_common = (
                b_prefactors[species_index] * prefac_bps * velocity_area_vp2[None, :, :] * common
            )
            f_plane = f_species[phi_index]
            base = None
            curl = None
            for offset in arakawa_offsets:
                source = f_plane[arrays["neighbor"][offset]]
                base_term = reduce_with(base_common * coefficients[offset])(source)
                curl_term = reduce_with(curl_common * coefficients[offset])(source)
                base = base_term if base is None else base + base_term
                curl = curl_term if curl is None else curl + curl_term
            return base, curl

        return jax.vmap(phi_body)(jnp.arange(f.shape[0]))

    base_by_species, curl_by_species = jax.vmap(species_body)(jnp.arange(f.shape[1]), species_params_stack)
    return jnp.sum(base_by_species, axis=0), jnp.sum(curl_by_species, axis=0)


def static_ohm_b_analytic_terms_reduced(f, phi, apar, bpar, static: JaxStaticContext):
    """Compute the full static Ohm-b input from analytic moment reductions."""

    vp_base, vp_curl = static_ohm_b_vp_terms_reduced(f, phi, apar, bpar, static)
    spatial_base, spatial_curl = static_ohm_b_spatial_derivative_terms_reduced(f, phi, apar, bpar, static)
    diffusion_base, diffusion_curl = static_ohm_b_diffusion_terms_reduced(f, static)
    arakawa_base, arakawa_curl = static_ohm_b_arakawa_terms_reduced(f, phi, apar, bpar, static)
    b_base = vp_base + spatial_base + diffusion_base + arakawa_base
    b_curl = vp_curl + spatial_curl + diffusion_curl + arakawa_curl
    return _finish_ohm_b_input(
        b_base,
        b_curl,
        static.ohms_arrays["abs_b"],
        static.ohms_arrays["curl_normb_y"],
        static.ohms_arrays["is_compute"],
    )


def static_ohm_b_analytic_terms_sharded_spmd(stage_state, static: JaxStaticContext, layout):
    """Sharded section entrypoint for analytic static Ohm-b reductions."""

    _require_supported_runtime_layout(layout, context="static_ohm_b_analytic_terms_sharded_spmd")
    return static_ohm_b_analytic_terms_reduced(
        stage_state.f,
        stage_state.phi,
        stage_state.apar,
        stage_state.bpar,
        static,
    )


def _get_ohms_inputs_from_f_kernel():
    kernel = getattr(ohms_inputs, "_from_f_kernel", None)
    if kernel is None:

        kernel = jax.jit(_ohms_inputs_from_f_kernel)
        ohms_inputs._from_f_kernel = kernel
    return kernel


def _ohms_inputs_from_f_kernel(f, df_pre_dynamic, arrays):
    return _ohms_inputs_from_f_reduced_kernel(f, df_pre_dynamic, arrays)


def _ohm_lambda_components_from_f_reduced_kernel(f, arrays):
    lambda_prefactors = arrays["lambda_prefactors"]
    prefac_bps = arrays["prefac_bps"]
    vp = arrays["vp"]
    vp_weights = arrays["vp_weights"]
    mu_weights = arrays["mu_weights"]

    quadrature = make_velocity_quadrature(vp, jnp.ones_like(mu_weights), vp_weights, mu_weights)
    velocity_area_vp = velocity_moment_weights(quadrature, GYRO_VP_MOMENT_BASIS)[0]
    velocity_area_vp2 = velocity_area_vp * vp[:, None]

    lambda_base = shifted_derivative_reduction(
        f,
        vp,
        lambda target_v, source: _reduce_species_velocity_layout(
            source,
            lambda_prefactors,
            velocity_area_vp[target_v, :],
        )
    )
    lambda_curl = shifted_derivative_reduction(
        f,
        vp,
        lambda target_v, source: _reduce_species_velocity_layout(
            source,
            lambda_prefactors,
            velocity_area_vp2[target_v, :],
            species_factor=prefac_bps,
        ),
    )
    return lambda_base, lambda_curl


def _ohm_lambda_components_from_vp_window_reduced_kernel(f_window, arrays, *, local_vp_size: int):
    lambda_prefactors = arrays["lambda_prefactors"]
    prefac_bps = arrays["prefac_bps"]
    vp = arrays["vp"]
    vp_weights = arrays["vp_weights"]
    mu_weights = arrays["mu_weights"]

    quadrature = make_velocity_quadrature(vp, jnp.ones_like(mu_weights), vp_weights, mu_weights)
    velocity_area_vp = velocity_moment_weights(quadrature, GYRO_VP_MOMENT_BASIS)[0]
    velocity_area_vp2 = velocity_area_vp * vp[:, None]
    inv_dv = 1.0 / (vp[1] - vp[0])
    halo = VP_STENCIL_HALO_WIDTH

    lambda_base = None
    lambda_curl = None
    for offset, coefficient in CENTERED_4TH_OFFSETS:
        source = f_window[..., halo + offset : halo + int(local_vp_size) + offset, :]
        base_term = coefficient * inv_dv * _reduce_species_velocity_layout(
            source,
            lambda_prefactors,
            velocity_area_vp,
        )
        curl_term = coefficient * inv_dv * _reduce_species_velocity_layout(
            source,
            lambda_prefactors,
            velocity_area_vp2,
            species_factor=prefac_bps,
        )
        lambda_base = base_term if lambda_base is None else lambda_base + base_term
        lambda_curl = curl_term if lambda_curl is None else lambda_curl + curl_term
    return lambda_base, lambda_curl


def _ohms_inputs_from_vp_window_reduced_kernel(f_window, df_pre_dynamic, arrays, *, local_vp_size: int):
    lambda_prefactors = arrays["lambda_prefactors"]
    b_prefactors = arrays["b_prefactors"]
    prefac_bps = arrays["prefac_bps"]
    abs_b = arrays["abs_b"]
    curl_normb_y = arrays["curl_normb_y"]
    is_compute = arrays["is_compute"]
    not_in_target = arrays["not_in_target"]
    vp = arrays["vp"]
    vp_weights = arrays["vp_weights"]
    mu_weights = arrays["mu_weights"]

    quadrature = make_velocity_quadrature(vp, jnp.ones_like(mu_weights), vp_weights, mu_weights)
    velocity_area_vp = velocity_moment_weights(quadrature, GYRO_VP_MOMENT_BASIS)[0]
    velocity_area_vp2 = velocity_area_vp * vp[:, None]
    inv_dv = 1.0 / (vp[1] - vp[0])
    halo = VP_STENCIL_HALO_WIDTH

    lambda_base = None
    lambda_curl = None
    for offset, coefficient in CENTERED_4TH_OFFSETS:
        source = f_window[..., halo + offset : halo + int(local_vp_size) + offset, :]
        base_term = coefficient * inv_dv * _reduce_species_velocity_layout(
            source,
            lambda_prefactors,
            velocity_area_vp,
        )
        curl_term = coefficient * inv_dv * _reduce_species_velocity_layout(
            source,
            lambda_prefactors,
            velocity_area_vp2,
            species_factor=prefac_bps,
        )
        lambda_base = base_term if lambda_base is None else lambda_base + base_term
        lambda_curl = curl_term if lambda_curl is None else lambda_curl + curl_term

    b_base = _reduce_species_velocity_layout(
        df_pre_dynamic,
        b_prefactors,
        velocity_area_vp,
    )
    b_curl = _reduce_species_velocity_layout(
        df_pre_dynamic,
        b_prefactors,
        velocity_area_vp2,
        species_factor=prefac_bps,
    )

    if _is_structured_distribution(df_pre_dynamic):
        tile_shape = df_pre_dynamic.shape[2:4]
        abs_b = _mesh_array_to_tile(abs_b, arrays, tile_shape=tile_shape)
        curl_normb_y = _mesh_array_to_tile(curl_normb_y, arrays, tile_shape=tile_shape)
        is_compute = _mesh_array_to_tile(is_compute, arrays, tile_shape=tile_shape)
        not_in_target = _mesh_array_to_tile(not_in_target, arrays, tile_shape=tile_shape)

    return _finish_ohms_inputs(
        lambda_base,
        lambda_curl,
        b_base,
        b_curl,
        abs_b,
        curl_normb_y,
        is_compute,
        not_in_target,
    )


def _ohms_inputs_from_f_reduced_kernel(f, df_pre_dynamic, arrays):
    """Compute Ohm-law inputs without materializing the full ``df/dvp`` array."""


    b_prefactors = arrays["b_prefactors"]
    prefac_bps = arrays["prefac_bps"]
    abs_b = arrays["abs_b"]
    curl_normb_y = arrays["curl_normb_y"]
    is_compute = arrays["is_compute"]
    not_in_target = arrays["not_in_target"]
    vp = arrays["vp"]
    vp_weights = arrays["vp_weights"]
    mu_weights = arrays["mu_weights"]

    quadrature = make_velocity_quadrature(vp, jnp.ones_like(mu_weights), vp_weights, mu_weights)
    velocity_area_vp = velocity_moment_weights(quadrature, GYRO_VP_MOMENT_BASIS)[0]
    velocity_area_vp2 = velocity_area_vp * vp[:, None]

    lambda_base, lambda_curl = _ohm_lambda_components_from_f_reduced_kernel(f, arrays)

    b_base = _reduce_species_velocity_layout(
        df_pre_dynamic,
        b_prefactors,
        velocity_area_vp,
    )
    b_curl = _reduce_species_velocity_layout(
        df_pre_dynamic,
        b_prefactors,
        velocity_area_vp2,
        species_factor=prefac_bps,
    )

    if _is_structured_distribution(f):
        tile_shape = f.shape[2:4]
        abs_b = _mesh_array_to_tile(abs_b, arrays, tile_shape=tile_shape)
        curl_normb_y = _mesh_array_to_tile(curl_normb_y, arrays, tile_shape=tile_shape)
        is_compute = _mesh_array_to_tile(is_compute, arrays, tile_shape=tile_shape)
        not_in_target = _mesh_array_to_tile(not_in_target, arrays, tile_shape=tile_shape)

    return _finish_ohms_inputs(
        lambda_base,
        lambda_curl,
        b_base,
        b_curl,
        abs_b,
        curl_normb_y,
        is_compute,
        not_in_target,
    )


def ohms_inputs_kernel(df_pre_dynamic, dfdvp, arrays):
    """JIT body for Ohm-law buffers.

    The PARALLAX weights contain ``bps = |B| + c_s * vp * curl(b)``.  Keeping
    this factor separated avoids reading two full ``(species, mesh, vp, mu)``
    dense weight tensors on every RK4 stage.
    """


    lambda_prefactors = arrays["lambda_prefactors"]
    b_prefactors = arrays["b_prefactors"]
    prefac_bps = arrays["prefac_bps"]
    abs_b = arrays["abs_b"]
    curl_normb_y = arrays["curl_normb_y"]
    is_compute = arrays["is_compute"]
    not_in_target = arrays["not_in_target"]
    vp = arrays["vp"]
    vp_weights = arrays["vp_weights"]
    mu_weights = arrays["mu_weights"]

    quadrature = make_velocity_quadrature(vp, jnp.ones_like(mu_weights), vp_weights, mu_weights)
    velocity_area_vp = velocity_moment_weights(quadrature, GYRO_VP_MOMENT_BASIS)[0]
    velocity_area_vp2 = velocity_area_vp * vp[:, None]

    lambda_base = _reduce_species_velocity_layout(
        dfdvp,
        lambda_prefactors,
        velocity_area_vp,
    )
    lambda_curl = _reduce_species_velocity_layout(
        dfdvp,
        lambda_prefactors,
        velocity_area_vp2,
        species_factor=prefac_bps,
    )
    b_base = _reduce_species_velocity_layout(
        df_pre_dynamic,
        b_prefactors,
        velocity_area_vp,
    )
    b_curl = _reduce_species_velocity_layout(
        df_pre_dynamic,
        b_prefactors,
        velocity_area_vp2,
        species_factor=prefac_bps,
    )

    if _is_structured_distribution(df_pre_dynamic):
        tile_shape = df_pre_dynamic.shape[2:4]
        abs_b = _mesh_array_to_tile(abs_b, arrays, tile_shape=tile_shape)
        curl_normb_y = _mesh_array_to_tile(curl_normb_y, arrays, tile_shape=tile_shape)
        is_compute = _mesh_array_to_tile(is_compute, arrays, tile_shape=tile_shape)
        not_in_target = _mesh_array_to_tile(not_in_target, arrays, tile_shape=tile_shape)

    return _finish_ohms_inputs(
        lambda_base,
        lambda_curl,
        b_base,
        b_curl,
        abs_b,
        curl_normb_y,
        is_compute,
        not_in_target,
    )


def _finish_ohms_inputs(
    lambda_base,
    lambda_curl,
    b_base,
    b_curl,
    abs_b,
    curl_normb_y,
    is_compute,
    not_in_target,
):

    lambda_full = _finish_ohm_lambda_input(
        lambda_base,
        lambda_curl,
        abs_b,
        curl_normb_y,
        is_compute,
        not_in_target,
    )
    b_full = _finish_ohm_b_input(
        b_base,
        b_curl,
        abs_b,
        curl_normb_y,
        is_compute,
    )
    return lambda_full, b_full


def _finish_ohm_lambda_input(
    lambda_base,
    lambda_curl,
    abs_b,
    curl_normb_y,
    is_compute,
    not_in_target,
):
    if lambda_base.ndim == 3:
        if abs_b.ndim != 2:
            raise ValueError("structured Ohm inputs require structured mesh factors")
        lambda_full = abs_b[None, :, :] * lambda_base + curl_normb_y[None, :, :] * lambda_curl
        lambda_full = jnp.where(is_compute[None, :, :] == 1.0, lambda_full, 0.0)
        lambda_full = jnp.where(
            (is_compute[None, :, :] != 1.0) & (not_in_target[None, :, :] == 0.0),
            1.0,
            lambda_full,
        )
        return lambda_full
    lambda_full = abs_b[None, :] * lambda_base + curl_normb_y[None, :] * lambda_curl
    lambda_full = jnp.where(is_compute[None, :] == 1.0, lambda_full, 0.0)
    lambda_full = jnp.where(
        (is_compute[None, :] != 1.0) & (not_in_target[None, :] == 0.0),
        1.0,
        lambda_full,
    )
    return lambda_full


def _finish_ohm_b_input(
    b_base,
    b_curl,
    abs_b,
    curl_normb_y,
    is_compute,
):
    if b_base.ndim == 3:
        if abs_b.ndim != 2:
            raise ValueError("structured Ohm inputs require structured mesh factors")
        b_full = abs_b[None, :, :] * b_base + curl_normb_y[None, :, :] * b_curl
        return jnp.where(is_compute[None, :, :] == 1.0, b_full, 0.0)
    b_full = abs_b[None, :] * b_base + curl_normb_y[None, :] * b_curl
    return jnp.where(is_compute[None, :] == 1.0, b_full, 0.0)


def dynamic_rhs(f, e_parallel, static: JaxStaticContext, *, dfdvp=None):
    """Compute explicit-induction Vlasov RHS for all planes."""

    arrays = static.field_input_arrays
    structured = _is_structured_distribution(f)
    if not structured:
        e_parallel = _field_state_to_compressed(e_parallel, static)
    if dfdvp is None:
        return _get_dynamic_rhs_from_f_kernel()(f, e_parallel, arrays)
    return _dynamic_rhs_from_dfdvp(f, e_parallel, dfdvp, arrays)


def _dynamic_rhs_from_dfdvp(f, e_parallel, dfdvp, arrays):
    charge = arrays["charge"]
    mass = arrays["mass"]
    temp_scaling = arrays["temp_scaling"]
    is_compute = arrays["is_compute"]
    prefac_norm = charge / jnp.sqrt(2.0 * mass * temp_scaling)
    if _is_structured_distribution(f):
        is_compute = _mesh_array_to_tile(is_compute, arrays, tile_shape=f.shape[2:4])
        return (
            prefac_norm[None, :, None, None, None, None]
            * e_parallel[:, None, :, :, None, None]
            * dfdvp
            * is_compute[None, None, :, :, None, None]
        )
    return (
        prefac_norm[None, :, None, None, None]
        * e_parallel[:, None, :, None, None]
        * dfdvp
        * is_compute[None, None, :, None, None]
    )


def dynamic_rhs_sharded_spmd(f, e_parallel, static: JaxStaticContext, layout, *, dfdvp=None):
    """Compute explicit-induction RHS with fused vp halo stencil when vp is sharded."""

    from jax import lax

    mesh = _runtime_mesh_from_layout(layout)
    _require_supported_runtime_layout(layout, context="dynamic_rhs_sharded_spmd")
    sp_partitions = _runtime_axis_size(mesh, "sp")
    vp_partitions = _runtime_axis_size(mesh, "vp")
    mu_partitions = _runtime_axis_size(mesh, "mu")
    if sp_partitions == 1 and vp_partitions == 1 and mu_partitions == 1:
        return dynamic_rhs(f, e_parallel, static, dfdvp=dfdvp)
    if dfdvp is not None or vp_partitions == 1:
        return dynamic_rhs(f, e_parallel, static, dfdvp=dfdvp)

    _require_divisible_species(f, mesh, context="dynamic_rhs_sharded_spmd")
    _require_divisible_vp(f, mesh, context="dynamic_rhs_sharded_spmd")
    _require_divisible_mu(f, mesh, context="dynamic_rhs_sharded_spmd")
    f_spec = _runtime_f_partition_spec(mesh)
    field_spec = _field_partition_spec_for_rank(e_parallel.ndim)

    @jax.shard_map(
        mesh=mesh,
        in_specs=(f_spec, field_spec),
        out_specs=f_spec,
        axis_names=_runtime_axis_names(mesh),
    )
    def dynamic_body(f_local, e_local):
        local_sp = int(f_local.shape[1])
        local_vp = int(f_local.shape[-2])
        local_mu = int(f_local.shape[-1])
        if sp_partitions > 1:
            species_start = lax.axis_index("sp") * local_sp
            arrays_local = _local_species_arrays(
                static.field_input_arrays,
                species_start,
                local_sp,
                _DYNAMIC_SPECIES_ARRAY_KEYS,
            )
        else:
            arrays_local = static.field_input_arrays
        arrays_local = _local_velocity_arrays(arrays_local, mesh, local_vp, local_mu)
        f_window = _with_vp_halos(f_local, vp_partitions=vp_partitions)
        vp_spacing = static.ohms_arrays["vp"][1] - static.ohms_arrays["vp"][0]
        vp_pair = jnp.asarray([0.0, vp_spacing], dtype=f_local.dtype)
        dfdvp_window = centered_derivative_4th(f_window, vp_pair)
        local_slice = slice(VP_STENCIL_HALO_WIDTH, VP_STENCIL_HALO_WIDTH + local_vp)
        dfdvp_local = dfdvp_window[..., local_slice, :]
        return _dynamic_rhs_from_dfdvp(f_local, e_local, dfdvp_local, arrays_local)

    return dynamic_body(f, e_parallel)


def _get_dynamic_rhs_from_f_kernel():
    kernel = getattr(dynamic_rhs, "_from_f_kernel", None)
    if kernel is None:

        kernel = jax.jit(_dynamic_rhs_from_f_kernel)
        dynamic_rhs._from_f_kernel = kernel
    return kernel


def _dynamic_rhs_from_f_kernel(f, e_parallel, arrays):

    charge = arrays["charge"]
    mass = arrays["mass"]
    temp_scaling = arrays["temp_scaling"]
    is_compute = arrays["is_compute"]
    prefac_norm = charge / jnp.sqrt(2.0 * mass * temp_scaling)
    if _is_structured_distribution(f):
        is_compute = _mesh_array_to_tile(is_compute, arrays, tile_shape=f.shape[2:4])
        prefactor = (
            prefac_norm[None, :, None, None, None, None]
            * e_parallel[:, None, :, :, None, None]
            * is_compute[None, None, :, :, None, None]
        )
        out = jnp.zeros_like(f)
        inv_dv = 1.0 / (arrays["vp"][1] - arrays["vp"][0])
        for offset, coefficient in CENTERED_4TH_OFFSETS:
            target_v, source_v = vp_shift_slices(offset)
            out = out.at[:, :, :, :, target_v, :].add(
                coefficient * inv_dv * prefactor * f[:, :, :, :, source_v, :]
            )
        return out
    prefactor = (
        prefac_norm[None, :, None, None, None]
        * e_parallel[:, None, :, None, None]
        * is_compute[None, None, :, None, None]
    )
    out = jnp.zeros_like(f)
    inv_dv = 1.0 / (arrays["vp"][1] - arrays["vp"][0])
    for offset, coefficient in CENTERED_4TH_OFFSETS:
        target_v, source_v = vp_shift_slices(offset)
        out = out.at[:, :, :, target_v, :].add(
            coefficient * inv_dv * prefactor * f[:, :, :, source_v, :]
        )
    return out


def centered_vp_derivative(f, vp):
    """Fourth-order centered derivative in parallel velocity with zero ghosts."""

    return _get_centered_vp_derivative_kernel()(f, vp)


def _get_centered_vp_derivative_kernel():
    kernel = getattr(centered_vp_derivative, "_kernel", None)
    if kernel is None:

        kernel = jax.jit(_centered_vp_derivative_kernel)
        centered_vp_derivative._kernel = kernel
    return kernel


def _centered_vp_derivative_kernel(f, vp):
    return centered_derivative_4th(f, vp)


def centered_vp_terms(f, static: JaxStaticContext):
    """Fourth-order ``vp`` derivative and hyperdiffusion terms for all planes."""

    return _get_centered_vp_terms_kernel()(f, static.ohms_arrays["vp"], static.static_prefactors["prefac_hyp_vp"])


def centered_vp_terms_sharded_spmd(f, static: JaxStaticContext, layout):
    """Fourth-order ``vp`` derivative and hyperdiffusion with non-periodic vp halos."""

    from jax import lax

    mesh = _runtime_mesh_from_layout(layout)
    _require_supported_runtime_layout(layout, context="centered_vp_terms_sharded_spmd")
    vp_partitions = _runtime_axis_size(mesh, "vp")
    if vp_partitions == 1:
        return centered_vp_terms(f, static)
    _require_divisible_vp(f, mesh, context="centered_vp_terms_sharded_spmd")
    local_vp_size = int(f.shape[-2]) // vp_partitions
    if local_vp_size < 1:
        raise ValueError(f"centered_vp_terms_sharded_spmd requires non-empty local vp shards; got {local_vp_size}")

    halo = VP_STENCIL_HALO_WIDTH
    f_spec = _runtime_f_partition_spec(mesh)
    prev_perm = tuple((source, source + 1) for source in range(vp_partitions - 1))
    next_perm = tuple((source, source - 1) for source in range(1, vp_partitions))

    @jax.shard_map(
        mesh=mesh,
        in_specs=(f_spec,),
        out_specs=(f_spec, f_spec),
        axis_names=_runtime_axis_names(mesh),
    )
    def vp_terms_body(f_local):
        left_halo = lax.ppermute(f_local[..., -halo:, :], axis_name="vp", perm=prev_perm)
        right_halo = lax.ppermute(f_local[..., :halo, :], axis_name="vp", perm=next_perm)
        f_window = jnp.concatenate([left_halo, f_local, right_halo], axis=-2)
        vp_spacing = static.ohms_arrays["vp"][1] - static.ohms_arrays["vp"][0]
        vp_pair = jnp.asarray([0.0, vp_spacing], dtype=f_local.dtype)
        dfdvp_window = centered_derivative_4th(f_window, vp_pair)
        hyp_window = hyperdiffusion_4th(f_window, static.static_prefactors["prefac_hyp_vp"])
        local_slice = slice(halo, halo + int(f_local.shape[-2]))
        return dfdvp_window[..., local_slice, :], hyp_window[..., local_slice, :]

    return vp_terms_body(f)


def _get_centered_vp_terms_kernel():
    kernel = getattr(centered_vp_terms, "_kernel", None)
    if kernel is None:

        kernel = jax.jit(_centered_vp_terms_kernel)
        centered_vp_terms._kernel = kernel
    return kernel


def _centered_vp_terms_kernel(f, vp, prefac_hyp_vp):
    return centered_derivative_4th(f, vp), hyperdiffusion_4th(f, prefac_hyp_vp)


def _field_state_to_compressed(values, static: JaxStaticContext):
    if values.ndim >= 3 and "gmg_hierarchy" in static.field_solver_arrays:
        return structured_tiles_to_compressed_fields(values, static)
    return values


def _mesh_values_like_distribution(values, f, static: JaxStaticContext):
    if _is_structured_distribution(f):
        return _mesh_array_to_tile(values, static.collision_arrays, tile_shape=f.shape[2:4])
    if values.ndim >= 3 and "gmg_hierarchy" in static.field_solver_arrays:
        return structured_tiles_to_compressed_fields(values, static)
    return values


def _is_structured_distribution(values) -> bool:
    return values.ndim == 6


def _structured_metadata(arrays):
    return arrays.get("structured")


def _mesh_array_to_tile(values, arrays, *, tile_shape=None):
    structured = _structured_metadata(arrays)
    if structured is None:
        return values
    if tile_shape is None:
        tile_shape = (int(structured["shape_i"]), int(structured["shape_j"]))
    if values.ndim >= 2 and values.shape[-2:] == tuple(tile_shape):
        return values
    leading = values.shape[:-1]
    flat = values.reshape((-1, values.shape[-1]))
    tiled = jnp.zeros(
        (
            flat.shape[0],
            int(tile_shape[0]),
            int(tile_shape[1]),
        ),
        dtype=values.dtype,
    ).at[:, structured["local_i"], structured["local_j"]].set(flat, unique_indices=True)
    return tiled.reshape(tuple(leading) + tiled.shape[1:])


def _velocity_moments_layout(values, quadrature, basis, *, phi_axis: bool):
    if values.ndim == 6:
        weights = velocity_moment_weights(quadrature, basis)
        return jnp.einsum("psijvl,kvl->psijk", values, weights, optimize=True)
    if values.ndim == 5 and phi_axis:
        return velocity_moments(values, quadrature, basis, layout=PHI_SPECIES_MESH_VP_MU)
    if values.ndim == 5:
        weights = velocity_moment_weights(quadrature, basis)
        return jnp.einsum("sijvl,kvl->sijk", values, weights, optimize=True)
    return velocity_moments(values, quadrature, basis, layout=PLANE_SPECIES_MESH_VP_MU)


def _reduce_species_velocity_layout(values, species_weights, velocity_weights, *, species_factor=None):
    if values.ndim == 6:
        if species_factor is None:
            return jnp.einsum("s,vl,psijvl->pij", species_weights, velocity_weights, values, optimize=True)
        return jnp.einsum(
            "s,s,vl,psijvl->pij",
            species_weights,
            species_factor,
            velocity_weights,
            values,
            optimize=True,
        )
    return reduce_species_velocity(
        values,
        species_weights,
        velocity_weights,
        species_factor=species_factor,
    )
