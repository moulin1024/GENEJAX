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


def _get_ohms_inputs_from_f_kernel():
    kernel = getattr(ohms_inputs, "_from_f_kernel", None)
    if kernel is None:

        kernel = jax.jit(_ohms_inputs_from_f_kernel)
        ohms_inputs._from_f_kernel = kernel
    return kernel


def _ohms_inputs_from_f_kernel(f, df_pre_dynamic, arrays):
    return _ohms_inputs_from_f_reduced_kernel(f, df_pre_dynamic, arrays)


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

    if lambda_base.ndim == 3:
        if abs_b.ndim != 2:
            raise ValueError("structured Ohm inputs require structured mesh factors")
        lambda_full = abs_b[None, :, :] * lambda_base + curl_normb_y[None, :, :] * lambda_curl
        b_full = abs_b[None, :, :] * b_base + curl_normb_y[None, :, :] * b_curl
        b_full = jnp.where(is_compute[None, :, :] == 1.0, b_full, 0.0)
        lambda_full = jnp.where(is_compute[None, :, :] == 1.0, lambda_full, 0.0)
        lambda_full = jnp.where(
            (is_compute[None, :, :] != 1.0) & (not_in_target[None, :, :] == 0.0),
            1.0,
            lambda_full,
        )
        return lambda_full, b_full
    lambda_full = abs_b[None, :] * lambda_base + curl_normb_y[None, :] * lambda_curl
    b_full = abs_b[None, :] * b_base + curl_normb_y[None, :] * b_curl
    b_full = jnp.where(is_compute[None, :] == 1.0, b_full, 0.0)
    lambda_full = jnp.where(is_compute[None, :] == 1.0, lambda_full, 0.0)
    lambda_full = jnp.where(
        (is_compute[None, :] != 1.0) & (not_in_target[None, :] == 0.0),
        1.0,
        lambda_full,
    )
    return lambda_full, b_full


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
