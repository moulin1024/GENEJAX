import jax.numpy as jnp
import numpy as np
import pytest

from genejax.jax.operators import (
    centered_vp_terms,
    centered_vp_terms_sharded_spmd,
    collision_moments,
    collision_moments_sharded_spmd,
    collision_rhs,
    collision_rhs_sharded_spmd,
    dynamic_rhs,
    dynamic_rhs_sharded_spmd,
    field_inputs,
    field_inputs_kernel,
    field_inputs_sharded_spmd,
    finish_static_ohm_b_components_sharded_spmd,
    ohm_b_project_mu_chunk_sharded_spmd,
    ohm_b_from_state_components_sharded_spmd,
    ohms_inputs,
    ohms_inputs_from_state_components_sharded_spmd,
    ohms_inputs_sharded_spmd,
    static_ohm_b_local_components_sharded_spmd,
    static_rhs_mu_chunk_sharded_spmd,
    static_rhs,
    static_rhs_phi_sharded_simulated,
    static_rhs_phi_sharded_spmd,
    static_rhs_phi_window,
    static_rhs_sharded_spmd,
)
from genejax.jax.phi_sharding import (
    PHI_STATIC_RHS_HALO_WIDTH,
    partition_axis,
    partition_phi,
    phi_window_indices,
)
from genejax.jax.sharding import RuntimeShardingConfig, make_runtime_layout
from genejax.jax.types import JaxState


def test_phi_window_indices_wrap_periodically():
    assert PHI_STATIC_RHS_HALO_WIDTH == 2
    assert phi_window_indices(8, 0, 2) == (6, 7, 0, 1, 2, 3)
    assert phi_window_indices(8, 6, 8) == (4, 5, 6, 7, 0, 1)


def test_partition_phi_builds_contiguous_local_ranges_with_halos():
    ranges = partition_phi(8, 4)

    assert [(item.start, item.stop, item.local_size) for item in ranges] == [
        (0, 2, 2),
        (2, 4, 2),
        (4, 6, 2),
        (6, 8, 2),
    ]
    assert all(item.axis == "phi" for item in ranges)
    assert [item.window_indices for item in ranges] == [
        (6, 7, 0, 1, 2, 3),
        (0, 1, 2, 3, 4, 5),
        (2, 3, 4, 5, 6, 7),
        (4, 5, 6, 7, 0, 1),
    ]


def test_partition_phi_supports_uneven_shards():
    ranges = partition_phi(10, 3)

    assert [(item.start, item.stop, item.local_size) for item in ranges] == [
        (0, 3, 3),
        (3, 6, 3),
        (6, 10, 4),
    ]
    assert ranges[0].window_indices == (8, 9, 0, 1, 2, 3, 4)
    assert ranges[-1].window_indices == (4, 5, 6, 7, 8, 9, 0, 1)


def test_partition_axis_phi_matches_partition_phi():
    generic = partition_axis("phi", 8, 4, halo_width=PHI_STATIC_RHS_HALO_WIDTH, periodic=True)
    legacy = partition_phi(8, 4)

    assert generic == legacy


def test_partition_axis_describes_non_phi_axes_without_periodic_halos():
    ranges = partition_axis("vp", 7, 3, halo_width=1, periodic=False)

    assert [(item.axis, item.start, item.stop, item.local_size) for item in ranges] == [
        ("vp", 0, 2, 2),
        ("vp", 2, 4, 2),
        ("vp", 4, 7, 3),
    ]
    assert [item.window_indices for item in ranges] == [
        (0, 1, 2),
        (1, 2, 3, 4),
        (3, 4, 5, 6),
    ]


@pytest.mark.parametrize(
    ("n_phi", "shard_count"),
    [
        (0, 1),
        (8, 0),
        (8, 9),
    ],
)
def test_partition_phi_rejects_invalid_sizes(n_phi, shard_count):
    with pytest.raises(ValueError):
        partition_phi(n_phi, shard_count)


@pytest.mark.parametrize(
    ("start", "stop"),
    [
        (-1, 2),
        (2, 2),
        (7, 9),
    ],
)
def test_phi_window_indices_rejects_invalid_ranges(start, stop):
    with pytest.raises(ValueError):
        phi_window_indices(8, start, stop)


def test_static_rhs_phi_window_rejects_non_positive_local_size_before_kernel_call():
    window = jnp.zeros((4, 1))

    with pytest.raises(ValueError, match="local_size must be positive"):
        static_rhs_phi_window(window, window, window, window, static=None, local_size=0)


def test_static_rhs_phi_window_rejects_mismatched_window_size_before_kernel_call():
    window = jnp.zeros((5, 1))

    with pytest.raises(ValueError, match="exactly two phi halo planes"):
        static_rhs_phi_window(window, window, window, window, static=None, local_size=2)


def test_static_rhs_phi_window_uses_center_kernel_when_available():
    class StaticWithCenterKernel:
        static_species_params = "species"
        static_arrays = "arrays"
        static_prefactors = "prefactors"

        def __init__(self):
            self.calls = []

        def static_toroidal_center_kernel(
            self,
            f_window,
            phi_window,
            apar_window,
            bpar_window,
            species_params,
            arrays,
            prefactors,
            *,
            local_start,
            local_size,
        ):
            self.calls.append(
                (
                    f_window.shape,
                    phi_window.shape,
                    species_params,
                    arrays,
                    prefactors,
                    local_start,
                    local_size,
                )
            )
            return f_window[local_start : local_start + local_size]

    static = StaticWithCenterKernel()
    window = jnp.arange(6.0)[:, None]

    out = static_rhs_phi_window(window, window, window, window, static=static, local_size=2)

    assert jnp.array_equal(out, window[2:4])
    assert static.calls == [((6, 1), (6, 1), "species", "arrays", "prefactors", 2, 2)]


class _StaticWithTwoHaloPhiStencil:
    field_solver_arrays = {}
    static_species_params = "species"
    static_arrays = "arrays"
    static_prefactors = "prefactors"

    def static_toroidal_kernel(
        self,
        f,
        phi,
        apar,
        bpar,
        _species_params,
        _arrays,
        _prefactors,
    ):
        field_term = _field_term(phi, apar, bpar)
        return (
            1.3 * f
            + 0.2 * jnp.roll(f, 1, axis=0)
            - 0.1 * jnp.roll(f, -1, axis=0)
            + 0.07 * jnp.roll(f, 2, axis=0)
            - 0.03 * jnp.roll(f, -2, axis=0)
            + field_term
        )

    def static_toroidal_center_kernel(
        self,
        f_window,
        phi_window,
        apar_window,
        bpar_window,
        _species_params,
        _arrays,
        _prefactors,
        *,
        local_start,
        local_size,
    ):
        start = int(local_start)
        stop = start + int(local_size)
        center = slice(start, stop)
        return (
            1.3 * f_window[center]
            + 0.2 * f_window[start - 1 : stop - 1]
            - 0.1 * f_window[start + 1 : stop + 1]
            + 0.07 * f_window[start - 2 : stop - 2]
            - 0.03 * f_window[start + 2 : stop + 2]
            + _field_term(phi_window[center], apar_window[center], bpar_window[center])
        )


def _field_term(phi, apar, bpar):
    return (0.01 * phi + 0.02 * apar - 0.005 * bpar)[:, None, :, None, None]


def _two_shard_rhs_inputs():
    f = jnp.arange(8 * 2 * 3 * 2 * 2, dtype=jnp.float32).reshape((8, 2, 3, 2, 2))
    phi = jnp.arange(8 * 3, dtype=jnp.float32).reshape((8, 3)) * 0.1
    apar = phi + 0.25
    bpar = phi - 0.5
    return f, phi, apar, bpar


def test_static_rhs_two_phi_shards_matches_unsharded_reference():
    static = _StaticWithTwoHaloPhiStencil()
    f, phi, apar, bpar = _two_shard_rhs_inputs()

    reference = static_rhs(f, phi, apar, bpar, static)
    sharded = static_rhs_phi_sharded_simulated(
        f,
        phi,
        apar,
        bpar,
        static,
        shard_count=2,
    )

    assert jnp.allclose(sharded, reference)


def test_static_rhs_two_phi_shard_map_matches_unsharded_reference_when_two_devices_available():
    import jax
    from jax.sharding import Mesh

    devices = jax.local_devices()
    if len(devices) < 2:
        pytest.skip("requires at least two local JAX devices")

    static = _StaticWithTwoHaloPhiStencil()
    f, phi, apar, bpar = _two_shard_rhs_inputs()
    mesh = Mesh(np.asarray(devices[:2], dtype=object), ("phi",))

    reference = static_rhs(f, phi, apar, bpar, static)
    sharded = static_rhs_phi_sharded_spmd(f, phi, apar, bpar, static, mesh)

    assert jnp.allclose(sharded, reference)


def test_static_rhs_phi_sp_shard_map_matches_unsharded_reference_when_four_devices_available():
    import jax
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    devices = jax.devices()
    if len(devices) < 4:
        pytest.skip("requires at least four JAX devices for 2x2 phi/species sharding")

    class StaticWithSpeciesParams(_StaticWithTwoHaloPhiStencil):
        static_species_params = jnp.arange(2.0)[:, None]

    mesh = Mesh(np.asarray(devices[:4], dtype=object).reshape((2, 2, 1, 1)), ("phi", "sp", "vp", "mu"))
    layout = make_runtime_layout(RuntimeShardingConfig(phi=2, sp=2), mesh)
    static = StaticWithSpeciesParams()
    f, phi, apar, bpar = _two_shard_rhs_inputs()
    f_sharding = NamedSharding(mesh, P("phi", "sp", None, None, None))
    field_sharding = NamedSharding(mesh, P("phi", None))

    reference = static_rhs(f, phi, apar, bpar, static)
    sharded = static_rhs_sharded_spmd(
        jax.device_put(f, f_sharding),
        jax.device_put(phi, field_sharding),
        jax.device_put(apar, field_sharding),
        jax.device_put(bpar, field_sharding),
        static,
        layout,
    )

    assert jnp.allclose(sharded, reference)


def test_collision_rhs_species_sharding_uses_global_species_values_when_four_devices_available():
    import jax
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    devices = jax.devices()
    if len(devices) < 4:
        pytest.skip("requires at least four JAX devices for 2x2 phi/species sharding")

    class _Config:
        coll_type_id = 1

    class _Static:
        config = _Config()
        collision_arrays = {}
        collision_params = {}

        def collision_kernel(self, f_stack, collog_plane, _arrays, _params):
            all_species_sum = jnp.sum(f_stack, axis=0)
            return f_stack + 0.25 * all_species_sum[None, ...] + collog_plane[:, None, None]

    mesh = Mesh(np.asarray(devices[:4], dtype=object).reshape((2, 2, 1, 1)), ("phi", "sp", "vp", "mu"))
    f = jnp.arange(4 * 2 * 3 * 2 * 2, dtype=jnp.float64).reshape((4, 2, 3, 2, 2))
    collog = jnp.arange(4 * 3, dtype=jnp.float64).reshape((4, 3)) * 0.01
    f_sharded = jax.device_put(f, NamedSharding(mesh, P("phi", "sp", None, None, None)))
    collog_sharded = jax.device_put(collog, NamedSharding(mesh, P("phi", None)))
    static = _Static()

    reference = collision_rhs(f, collog, static)
    sharded = collision_rhs(f_sharded, collog_sharded, static)

    assert jnp.allclose(sharded, reference)


def test_bgk_collision_rhs_species_sharding_matches_unsharded_when_four_devices_available():
    import jax
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from genejax.jax.collision_operator import _jax_bgk_collision_kernel

    devices = jax.devices()
    if len(devices) < 4:
        pytest.skip("requires at least four JAX devices for 2x2 phi/species sharding")

    class _Config:
        coll_type_id = 1

    class _Static:
        config = _Config()
        collision_arrays = {
            "abs_b": jnp.asarray([1.0, 1.1, 1.2], dtype=jnp.float64),
            "curl_normb_y": jnp.asarray([0.01, -0.02, 0.03], dtype=jnp.float64),
            "is_compute": jnp.ones((3,), dtype=jnp.float64),
            "vp": jnp.linspace(-1.0, 1.0, 5, dtype=jnp.float64),
            "mu": jnp.linspace(0.1, 0.7, 4, dtype=jnp.float64),
            "vp_weights": jnp.ones((5,), dtype=jnp.float64) * 0.2,
            "mu_weights": jnp.ones((4,), dtype=jnp.float64) * 0.15,
            "mass": jnp.asarray([2.0, 1.0], dtype=jnp.float64),
            "charge": jnp.asarray([1.0, -1.0], dtype=jnp.float64),
            "temp_scaling": jnp.asarray([1.0, 1.3], dtype=jnp.float64),
        }
        collision_params = {
            "rho_over_l": jnp.asarray(0.01, dtype=jnp.float64),
            "coll_ref": jnp.asarray(0.05, dtype=jnp.float64),
            "dens_floor": jnp.asarray(1.0e-12, dtype=jnp.float64),
            "temp_floor": jnp.asarray(1.0e-12, dtype=jnp.float64),
            "relx_type": jnp.asarray(0, dtype=jnp.int32),
            "electron_index": jnp.asarray(1, dtype=jnp.int32),
            "prefac_sqlambda_d": jnp.asarray(1.0e-4, dtype=jnp.float64),
            "prefac_sqlambda_db": jnp.asarray(1.0e-5, dtype=jnp.float64),
            "prefac_sqlambda_l": jnp.asarray(1.0e-6, dtype=jnp.float64),
        }
        collision_kernel = staticmethod(jax.jit(_jax_bgk_collision_kernel))

    mesh = Mesh(np.asarray(devices[:4], dtype=object).reshape((2, 2, 1, 1)), ("phi", "sp", "vp", "mu"))
    layout = make_runtime_layout(RuntimeShardingConfig(phi=2, sp=2), mesh)
    raw = jnp.arange(4 * 2 * 3 * 5 * 4, dtype=jnp.float64).reshape((4, 2, 3, 5, 4))
    f = 0.5 + raw * 1.0e-3
    collog = jnp.ones((4, 3), dtype=jnp.float64) * 3.0
    f_sharded = jax.device_put(f, NamedSharding(mesh, P("phi", "sp", None, None, None)))
    collog_sharded = jax.device_put(collog, NamedSharding(mesh, P("phi", None)))
    static = _Static()

    reference = collision_rhs(f, collog, static)
    reference_moments = collision_moments(f, static)
    sharded = collision_rhs_sharded_spmd(f_sharded, collog_sharded, static, layout)
    sharded_moments = collision_moments_sharded_spmd(f_sharded, static, layout)
    sharded_reusing_moments = collision_rhs_sharded_spmd(
        f_sharded,
        collog_sharded,
        static,
        layout,
        moments=sharded_moments,
    )

    assert jnp.all(jnp.isfinite(sharded))
    assert jnp.allclose(sharded, reference, rtol=1.0e-12, atol=1.0e-12)
    assert jnp.allclose(sharded_reusing_moments, reference, rtol=1.0e-12, atol=1.0e-12)
    assert jnp.allclose(sharded_moments, reference_moments, rtol=1.0e-12, atol=1.0e-12)


def test_bgk_collision_rhs_mu_sharding_matches_unsharded_when_two_devices_available():
    import jax
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from genejax.jax.collision_operator import _jax_bgk_collision_kernel

    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("requires at least two JAX devices for mu sharding")

    class _Config:
        coll_type_id = 1

    class _Static:
        config = _Config()
        collision_arrays = {
            "abs_b": jnp.asarray([1.0, 1.1, 1.2], dtype=jnp.float64),
            "curl_normb_y": jnp.asarray([0.01, -0.02, 0.03], dtype=jnp.float64),
            "is_compute": jnp.ones((3,), dtype=jnp.float64),
            "vp": jnp.linspace(-1.0, 1.0, 5, dtype=jnp.float64),
            "mu": jnp.linspace(0.1, 0.7, 4, dtype=jnp.float64),
            "vp_weights": jnp.ones((5,), dtype=jnp.float64) * 0.2,
            "mu_weights": jnp.ones((4,), dtype=jnp.float64) * 0.15,
            "mass": jnp.asarray([2.0, 1.0], dtype=jnp.float64),
            "charge": jnp.asarray([1.0, -1.0], dtype=jnp.float64),
            "temp_scaling": jnp.asarray([1.0, 1.3], dtype=jnp.float64),
        }
        collision_params = {
            "rho_over_l": jnp.asarray(0.01, dtype=jnp.float64),
            "coll_ref": jnp.asarray(0.05, dtype=jnp.float64),
            "dens_floor": jnp.asarray(1.0e-12, dtype=jnp.float64),
            "temp_floor": jnp.asarray(1.0e-12, dtype=jnp.float64),
            "relx_type": jnp.asarray(0, dtype=jnp.int32),
            "electron_index": jnp.asarray(1, dtype=jnp.int32),
            "prefac_sqlambda_d": jnp.asarray(1.0e-4, dtype=jnp.float64),
            "prefac_sqlambda_db": jnp.asarray(1.0e-5, dtype=jnp.float64),
            "prefac_sqlambda_l": jnp.asarray(1.0e-6, dtype=jnp.float64),
        }
        collision_kernel = staticmethod(jax.jit(_jax_bgk_collision_kernel))

    mesh = Mesh(np.asarray(devices[:2], dtype=object).reshape((1, 1, 1, 2)), ("phi", "sp", "vp", "mu"))
    layout = make_runtime_layout(RuntimeShardingConfig(mu=2), mesh)
    raw = jnp.arange(4 * 2 * 3 * 5 * 4, dtype=jnp.float64).reshape((4, 2, 3, 5, 4))
    f = 0.5 + raw * 1.0e-3
    collog = jnp.ones((4, 3), dtype=jnp.float64) * 3.0
    f_sharded = jax.device_put(f, NamedSharding(mesh, P("phi", "sp", None, "vp", "mu")))
    collog_sharded = jax.device_put(collog, NamedSharding(mesh, P("phi", None)))
    static = _Static()

    reference = collision_rhs(f, collog, static)
    reference_moments = collision_moments(f, static)
    sharded = collision_rhs_sharded_spmd(f_sharded, collog_sharded, static, layout)
    sharded_moments = collision_moments_sharded_spmd(f_sharded, static, layout)

    assert jnp.all(jnp.isfinite(sharded))
    assert jnp.allclose(sharded, reference, rtol=1.0e-12, atol=1.0e-12)
    assert jnp.allclose(sharded_moments, reference_moments, rtol=1.0e-12, atol=1.0e-12)


def test_field_and_ohms_species_sharding_match_unsharded_when_four_devices_available():
    import jax
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    devices = jax.devices()
    if len(devices) < 4:
        pytest.skip("requires at least four JAX devices for 2x2 phi/species sharding")

    vp = jnp.linspace(-1.0, 1.0, 5, dtype=jnp.float64)
    mu = jnp.linspace(0.1, 0.7, 4, dtype=jnp.float64)
    vp_weights = jnp.ones((5,), dtype=jnp.float64) * 0.2
    mu_weights = jnp.ones((4,), dtype=jnp.float64) * 0.15
    abs_b = jnp.asarray([1.0, 1.1, 1.2], dtype=jnp.float64)
    curl = jnp.asarray([0.01, -0.02, 0.03], dtype=jnp.float64)
    is_compute = jnp.ones((3,), dtype=jnp.float64)

    class _Static:
        field_inputs_kernel = staticmethod(field_inputs_kernel)
        field_input_arrays = {
            "jacobian": jnp.asarray([0.9, 1.0, 1.1], dtype=jnp.float64),
            "abs_b": abs_b,
            "curl_normb_y": curl,
            "is_compute": is_compute,
            "charge": jnp.asarray([1.0, -1.0], dtype=jnp.float64),
            "prefac_co_qn": jnp.asarray([0.2, 0.3], dtype=jnp.float64),
            "prefac_b_amp": jnp.asarray([0.4, 0.5], dtype=jnp.float64),
            "prefac_b_bpar": jnp.asarray([-0.1, -0.2], dtype=jnp.float64),
            "prefac_bps": jnp.asarray([0.01, -0.02], dtype=jnp.float64),
            "vp": vp,
            "mu": mu,
            "vp_weights": vp_weights,
            "mu_weights": mu_weights,
        }
        ohms_arrays = {
            "lambda_prefactors": jnp.asarray([0.6, 0.7], dtype=jnp.float64),
            "b_prefactors": jnp.asarray([-0.3, 0.4], dtype=jnp.float64),
            "prefac_bps": field_input_arrays["prefac_bps"],
            "abs_b": abs_b,
            "curl_normb_y": curl,
            "is_compute": is_compute,
            "not_in_target": jnp.zeros((3,), dtype=jnp.float64),
            "vp": vp,
            "vp_weights": vp_weights,
            "mu_weights": mu_weights,
        }

    mesh = Mesh(np.asarray(devices[:4], dtype=object).reshape((2, 2, 1, 1)), ("phi", "sp", "vp", "mu"))
    layout = make_runtime_layout(RuntimeShardingConfig(phi=2, sp=2), mesh)
    raw = jnp.arange(4 * 2 * 3 * 5 * 4, dtype=jnp.float64).reshape((4, 2, 3, 5, 4))
    f = 0.5 + raw * 1.0e-3
    df = f * 0.125
    f_sharded = jax.device_put(f, NamedSharding(mesh, P("phi", "sp", None, None, None)))
    df_sharded = jax.device_put(df, NamedSharding(mesh, P("phi", "sp", None, None, None)))
    static = _Static()

    reference_fields = field_inputs(f, static)
    sharded_fields = field_inputs_sharded_spmd(f_sharded, static, layout)
    assert jnp.allclose(sharded_fields.co_qn, reference_fields.co_qn, rtol=1.0e-12, atol=1.0e-12)
    assert jnp.allclose(sharded_fields.b_qn, reference_fields.b_qn, rtol=1.0e-12, atol=1.0e-12)
    assert jnp.allclose(sharded_fields.b_amps_law, reference_fields.b_amps_law, rtol=1.0e-12, atol=1.0e-12)
    assert jnp.allclose(sharded_fields.b_bpar, reference_fields.b_bpar, rtol=1.0e-12, atol=1.0e-12)

    reference_ohms = ohms_inputs(f, df, static)
    sharded_ohms = ohms_inputs_sharded_spmd(f_sharded, df_sharded, static, layout)
    assert jnp.allclose(sharded_ohms[0], reference_ohms[0], rtol=1.0e-12, atol=1.0e-12)
    assert jnp.allclose(sharded_ohms[1], reference_ohms[1], rtol=1.0e-12, atol=1.0e-12)


def test_component_ohm_buffers_match_full_pre_dynamic_path_when_four_devices_available():
    import jax
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    devices = jax.devices()
    if len(devices) < 4:
        pytest.skip("requires at least four JAX devices for 2x2 phi/species sharding")

    vp = jnp.linspace(-1.0, 1.0, 5, dtype=jnp.float64)
    mu = jnp.linspace(0.1, 0.7, 4, dtype=jnp.float64)
    vp_weights = jnp.ones((5,), dtype=jnp.float64) * 0.2
    mu_weights = jnp.ones((4,), dtype=jnp.float64) * 0.15
    abs_b = jnp.asarray([1.0, 1.1, 1.2], dtype=jnp.float64)
    curl = jnp.asarray([0.01, -0.02, 0.03], dtype=jnp.float64)
    is_compute = jnp.ones((3,), dtype=jnp.float64)

    class _Config:
        coll_type_id = 0

    class _Static:
        config = _Config()
        field_solver_arrays = {}
        static_prefactors = {}
        static_species_params = jnp.asarray([0.2, -0.1], dtype=jnp.float64)
        _base_static_arrays = {
            "vp": vp,
            "mu": mu,
            "vp_weights": vp_weights,
            "mu_weights": mu_weights,
        }
        collision_arrays = _base_static_arrays
        ohms_arrays = {
            "lambda_prefactors": jnp.asarray([0.6, 0.7], dtype=jnp.float64),
            "b_prefactors": jnp.asarray([-0.3, 0.4], dtype=jnp.float64),
            "prefac_bps": jnp.asarray([0.01, -0.02], dtype=jnp.float64),
            "abs_b": abs_b,
            "curl_normb_y": curl,
            "is_compute": is_compute,
            "not_in_target": jnp.zeros((3,), dtype=jnp.float64),
            "vp": vp,
            "vp_weights": vp_weights,
            "mu_weights": mu_weights,
        }

        def __init__(self, *, static_arrays=None):
            self.static_arrays = self._base_static_arrays if static_arrays is None else static_arrays

        def _replace(self, **kwargs):
            return _Static(static_arrays=kwargs.get("static_arrays", self.static_arrays))

        def static_toroidal_kernel(self, f, phi, apar, bpar, species_params, arrays, _prefactors):
            field_term = (0.01 * phi + 0.02 * apar - 0.005 * bpar)[:, None, :, None, None]
            species_term = species_params[None, :, None, None, None]
            vp_term = 0.02 * arrays["vp"][None, None, None, :, None]
            mu_term = 0.03 * arrays["mu"][None, None, None, None, :]
            return 0.125 * f + field_term + species_term + vp_term + mu_term

        def static_toroidal_center_kernel(
            self,
            f_window,
            phi_window,
            apar_window,
            bpar_window,
            species_params,
            arrays,
            prefactors,
            *,
            local_start,
            local_size,
        ):
            start = int(local_start)
            stop = start + int(local_size)
            return self.static_toroidal_kernel(
                f_window[start:stop],
                phi_window[start:stop],
                apar_window[start:stop],
                bpar_window[start:stop],
                species_params,
                arrays,
                prefactors,
            )

    mesh = Mesh(np.asarray(devices[:4], dtype=object).reshape((2, 2, 1, 1)), ("phi", "sp", "vp", "mu"))
    layout = make_runtime_layout(RuntimeShardingConfig(phi=2, sp=2), mesh)
    raw = jnp.arange(4 * 2 * 3 * 5 * 4, dtype=jnp.float64).reshape((4, 2, 3, 5, 4))
    f = 0.5 + raw * 1.0e-3
    phi = jnp.arange(4 * 3, dtype=jnp.float64).reshape((4, 3)) * 0.01
    apar = phi + 0.2
    bpar = phi - 0.1
    f_sharded = jax.device_put(f, NamedSharding(mesh, P("phi", "sp", None, "vp", "mu")))
    field_sharding = NamedSharding(mesh, P("phi", None))
    state = JaxState(
        time=jnp.asarray(0.0),
        step_index=jnp.asarray(0),
        phi=jax.device_put(phi, field_sharding),
        apar=jax.device_put(apar, field_sharding),
        bpar=jax.device_put(bpar, field_sharding),
        f=f_sharded,
    )
    static = _Static()

    full_pre_dynamic = static_rhs_sharded_spmd(state.f, state.phi, state.apar, state.bpar, static, layout)
    expected = ohms_inputs_sharded_spmd(state.f, full_pre_dynamic, static, layout)
    actual = ohms_inputs_from_state_components_sharded_spmd(state, static, layout)
    static_components = static_ohm_b_local_components_sharded_spmd(state, static, layout)
    projected_static = finish_static_ohm_b_components_sharded_spmd(
        static_components[0],
        static_components[1],
        static,
        layout,
    )
    expected_static = ohms_inputs_sharded_spmd(state.f, full_pre_dynamic, static, layout)[1]

    assert jnp.allclose(actual[0], expected[0], rtol=1.0e-6, atol=1.0e-7)
    assert jnp.allclose(actual[1], expected[1], rtol=1.0e-6, atol=1.0e-7)
    assert jnp.allclose(projected_static, expected_static, rtol=1.0e-6, atol=1.0e-7)


def test_field_and_ohms_mu_sharding_match_unsharded_when_two_devices_available():
    import jax
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("requires at least two JAX devices for mu sharding")

    vp = jnp.linspace(-1.0, 1.0, 5, dtype=jnp.float64)
    mu = jnp.linspace(0.1, 0.7, 4, dtype=jnp.float64)
    vp_weights = jnp.ones((5,), dtype=jnp.float64) * 0.2
    mu_weights = jnp.ones((4,), dtype=jnp.float64) * 0.15
    abs_b = jnp.asarray([1.0, 1.1, 1.2], dtype=jnp.float64)
    curl = jnp.asarray([0.01, -0.02, 0.03], dtype=jnp.float64)
    is_compute = jnp.ones((3,), dtype=jnp.float64)

    class _Static:
        field_inputs_kernel = staticmethod(field_inputs_kernel)
        field_input_arrays = {
            "jacobian": jnp.asarray([0.9, 1.0, 1.1], dtype=jnp.float64),
            "abs_b": abs_b,
            "curl_normb_y": curl,
            "is_compute": is_compute,
            "charge": jnp.asarray([1.0, -1.0], dtype=jnp.float64),
            "prefac_co_qn": jnp.asarray([0.2, 0.3], dtype=jnp.float64),
            "prefac_b_amp": jnp.asarray([0.4, 0.5], dtype=jnp.float64),
            "prefac_b_bpar": jnp.asarray([-0.1, -0.2], dtype=jnp.float64),
            "prefac_bps": jnp.asarray([0.01, -0.02], dtype=jnp.float64),
            "vp": vp,
            "mu": mu,
            "vp_weights": vp_weights,
            "mu_weights": mu_weights,
        }
        ohms_arrays = {
            "lambda_prefactors": jnp.asarray([0.6, 0.7], dtype=jnp.float64),
            "b_prefactors": jnp.asarray([-0.3, 0.4], dtype=jnp.float64),
            "prefac_bps": field_input_arrays["prefac_bps"],
            "abs_b": abs_b,
            "curl_normb_y": curl,
            "is_compute": is_compute,
            "not_in_target": jnp.zeros((3,), dtype=jnp.float64),
            "vp": vp,
            "vp_weights": vp_weights,
            "mu_weights": mu_weights,
        }

    mesh = Mesh(np.asarray(devices[:2], dtype=object).reshape((1, 1, 1, 2)), ("phi", "sp", "vp", "mu"))
    layout = make_runtime_layout(RuntimeShardingConfig(mu=2), mesh)
    raw = jnp.arange(4 * 2 * 3 * 5 * 4, dtype=jnp.float64).reshape((4, 2, 3, 5, 4))
    f = 0.5 + raw * 1.0e-3
    df = f * 0.125
    f_sharded = jax.device_put(f, NamedSharding(mesh, P("phi", "sp", None, "vp", "mu")))
    df_sharded = jax.device_put(df, NamedSharding(mesh, P("phi", "sp", None, "vp", "mu")))
    static = _Static()

    reference_fields = field_inputs(f, static)
    sharded_fields = field_inputs_sharded_spmd(f_sharded, static, layout)
    assert jnp.allclose(sharded_fields.co_qn, reference_fields.co_qn, rtol=1.0e-12, atol=1.0e-12)
    assert jnp.allclose(sharded_fields.b_qn, reference_fields.b_qn, rtol=1.0e-12, atol=1.0e-12)
    assert jnp.allclose(sharded_fields.b_amps_law, reference_fields.b_amps_law, rtol=1.0e-12, atol=1.0e-12)
    assert jnp.allclose(sharded_fields.b_bpar, reference_fields.b_bpar, rtol=1.0e-12, atol=1.0e-12)

    reference_ohms = ohms_inputs(f, df, static)
    sharded_ohms = ohms_inputs_sharded_spmd(f_sharded, df_sharded, static, layout)
    assert jnp.allclose(sharded_ohms[0], reference_ohms[0], rtol=1.0e-12, atol=1.0e-12)
    assert jnp.allclose(sharded_ohms[1], reference_ohms[1], rtol=1.0e-12, atol=1.0e-12)


def test_centered_vp_terms_vp_sharding_matches_unsharded_when_two_devices_available():
    import jax
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("requires at least two JAX devices for vp sharding")

    class _Static:
        ohms_arrays = {
            "vp": jnp.linspace(-1.5, 1.5, 8, dtype=jnp.float64),
        }
        static_prefactors = {
            "prefac_hyp_vp": jnp.asarray(0.025, dtype=jnp.float64),
        }

    mesh = Mesh(np.asarray(devices[:2], dtype=object).reshape((1, 1, 2, 1)), ("phi", "sp", "vp", "mu"))
    layout = make_runtime_layout(RuntimeShardingConfig(vp=2), mesh)
    raw = jnp.arange(4 * 2 * 3 * 8 * 4, dtype=jnp.float64).reshape((4, 2, 3, 8, 4))
    f = 0.5 + raw * 1.0e-3
    f_sharded = jax.device_put(f, NamedSharding(mesh, P("phi", "sp", None, "vp", "mu")))
    static = _Static()

    reference_dfdvp, reference_hyp = centered_vp_terms(f, static)
    sharded_dfdvp, sharded_hyp = centered_vp_terms_sharded_spmd(f_sharded, static, layout)

    assert jnp.allclose(sharded_dfdvp, reference_dfdvp, rtol=1.0e-12, atol=1.0e-12)
    assert jnp.allclose(sharded_hyp, reference_hyp, rtol=1.0e-12, atol=1.0e-12)


def test_static_rhs_vp_sharding_matches_unsharded_when_two_devices_available():
    import jax
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("requires at least two JAX devices for vp sharding")

    class _Static:
        field_solver_arrays = {}
        static_species_params = jnp.arange(2.0)[:, None]

        def __init__(self, static_arrays=None):
            self.static_arrays = {
                "vp": jnp.linspace(-1.5, 1.5, 8, dtype=jnp.float64),
            } if static_arrays is None else static_arrays
            self.ohms_arrays = {"vp": jnp.linspace(-1.5, 1.5, 8, dtype=jnp.float64)}
            self.static_prefactors = {"prefac_hyp_vp": jnp.asarray(0.025, dtype=jnp.float64)}

        def _replace(self, **kwargs):
            return _Static(static_arrays=kwargs.get("static_arrays", self.static_arrays))

        def static_toroidal_kernel(self, f, phi, apar, bpar, species_params, arrays, prefactors):
            dfdvp, hyp_vp = centered_vp_terms(f, self)
            return self.static_toroidal_kernel_with_vp_terms(
                f,
                phi,
                apar,
                bpar,
                dfdvp,
                hyp_vp,
                species_params,
                arrays,
                prefactors,
            )

        def static_toroidal_kernel_with_vp_terms(
            self,
            f,
            phi,
            apar,
            bpar,
            dfdvp,
            hyp_vp,
            _species_params,
            _arrays,
            _prefactors,
        ):
            return f + 0.2 * dfdvp - 0.1 * hyp_vp + _field_term(phi, apar, bpar)

    mesh = Mesh(np.asarray(devices[:2], dtype=object).reshape((1, 1, 2, 1)), ("phi", "sp", "vp", "mu"))
    layout = make_runtime_layout(RuntimeShardingConfig(vp=2), mesh)
    raw = jnp.arange(4 * 2 * 3 * 8 * 4, dtype=jnp.float64).reshape((4, 2, 3, 8, 4))
    f = 0.5 + raw * 1.0e-3
    phi = jnp.arange(4 * 3, dtype=jnp.float64).reshape((4, 3)) * 0.1
    apar = phi + 0.25
    bpar = phi - 0.5
    f_sharded = jax.device_put(f, NamedSharding(mesh, P("phi", "sp", None, "vp", "mu")))
    field_sharded = NamedSharding(mesh, P("phi", None))
    static = _Static()

    reference = static_rhs(f, phi, apar, bpar, static)
    sharded = static_rhs_sharded_spmd(
        f_sharded,
        jax.device_put(phi, field_sharded),
        jax.device_put(apar, field_sharded),
        jax.device_put(bpar, field_sharded),
        static,
        layout,
    )

    assert jnp.allclose(sharded, reference, rtol=1.0e-12, atol=1.0e-12)


def test_dynamic_rhs_vp_sharding_matches_unsharded_when_two_devices_available():
    import jax
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("requires at least two JAX devices for vp sharding")

    class _Static:
        field_solver_arrays = {}
        field_input_arrays = {
            "charge": jnp.asarray([1.0, -1.0], dtype=jnp.float64),
            "mass": jnp.asarray([2.0, 1.0], dtype=jnp.float64),
            "temp_scaling": jnp.asarray([1.0, 1.3], dtype=jnp.float64),
            "is_compute": jnp.ones((3,), dtype=jnp.float64),
            "vp": jnp.linspace(-1.5, 1.5, 8, dtype=jnp.float64),
            "vp_weights": jnp.ones((8,), dtype=jnp.float64) * 0.125,
            "mu": jnp.linspace(0.1, 0.7, 4, dtype=jnp.float64),
            "mu_weights": jnp.ones((4,), dtype=jnp.float64) * 0.15,
        }
        ohms_arrays = {
            "vp": field_input_arrays["vp"],
        }

    mesh = Mesh(np.asarray(devices[:2], dtype=object).reshape((1, 1, 2, 1)), ("phi", "sp", "vp", "mu"))
    layout = make_runtime_layout(RuntimeShardingConfig(vp=2), mesh)
    raw = jnp.arange(4 * 2 * 3 * 8 * 4, dtype=jnp.float64).reshape((4, 2, 3, 8, 4))
    f = 0.5 + raw * 1.0e-3
    e_parallel = jnp.arange(4 * 3, dtype=jnp.float64).reshape((4, 3)) * 0.01
    f_sharded = jax.device_put(f, NamedSharding(mesh, P("phi", "sp", None, "vp", "mu")))
    e_sharded = jax.device_put(e_parallel, NamedSharding(mesh, P("phi", None)))
    static = _Static()

    reference = dynamic_rhs(f, e_parallel, static)
    sharded = dynamic_rhs_sharded_spmd(f_sharded, e_sharded, static, layout)

    assert jnp.allclose(sharded, reference, rtol=1.0e-12, atol=1.0e-12)


def test_bgk_collision_rhs_vp_sharding_matches_unsharded_when_two_devices_available():
    import jax
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from genejax.jax.collision_operator import _jax_bgk_collision_kernel

    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("requires at least two JAX devices for vp sharding")

    class _Config:
        coll_type_id = 1

    class _Static:
        config = _Config()
        collision_arrays = {
            "abs_b": jnp.asarray([1.0, 1.1, 1.2], dtype=jnp.float64),
            "curl_normb_y": jnp.asarray([0.01, -0.02, 0.03], dtype=jnp.float64),
            "is_compute": jnp.ones((3,), dtype=jnp.float64),
            "vp": jnp.linspace(-1.0, 1.0, 8, dtype=jnp.float64),
            "mu": jnp.linspace(0.1, 0.7, 4, dtype=jnp.float64),
            "vp_weights": jnp.ones((8,), dtype=jnp.float64) * 0.125,
            "mu_weights": jnp.ones((4,), dtype=jnp.float64) * 0.15,
            "mass": jnp.asarray([2.0, 1.0], dtype=jnp.float64),
            "charge": jnp.asarray([1.0, -1.0], dtype=jnp.float64),
            "temp_scaling": jnp.asarray([1.0, 1.3], dtype=jnp.float64),
        }
        collision_params = {
            "rho_over_l": jnp.asarray(0.01, dtype=jnp.float64),
            "coll_ref": jnp.asarray(0.05, dtype=jnp.float64),
            "dens_floor": jnp.asarray(1.0e-12, dtype=jnp.float64),
            "temp_floor": jnp.asarray(1.0e-12, dtype=jnp.float64),
            "relx_type": jnp.asarray(0, dtype=jnp.int32),
            "electron_index": jnp.asarray(1, dtype=jnp.int32),
            "prefac_sqlambda_d": jnp.asarray(1.0e-4, dtype=jnp.float64),
            "prefac_sqlambda_db": jnp.asarray(1.0e-5, dtype=jnp.float64),
            "prefac_sqlambda_l": jnp.asarray(1.0e-6, dtype=jnp.float64),
        }
        collision_kernel = staticmethod(jax.jit(_jax_bgk_collision_kernel))

    mesh = Mesh(np.asarray(devices[:2], dtype=object).reshape((1, 1, 2, 1)), ("phi", "sp", "vp", "mu"))
    layout = make_runtime_layout(RuntimeShardingConfig(vp=2), mesh)
    raw = jnp.arange(4 * 2 * 3 * 8 * 4, dtype=jnp.float64).reshape((4, 2, 3, 8, 4))
    f = 0.5 + raw * 1.0e-3
    collog = jnp.ones((4, 3), dtype=jnp.float64) * 3.0
    f_sharded = jax.device_put(f, NamedSharding(mesh, P("phi", "sp", None, "vp", "mu")))
    collog_sharded = jax.device_put(collog, NamedSharding(mesh, P("phi", None)))
    static = _Static()

    reference = collision_rhs(f, collog, static)
    reference_moments = collision_moments(f, static)
    sharded = collision_rhs_sharded_spmd(f_sharded, collog_sharded, static, layout)
    sharded_moments = collision_moments_sharded_spmd(f_sharded, static, layout)

    assert jnp.all(jnp.isfinite(sharded))
    assert jnp.allclose(sharded, reference, rtol=1.0e-12, atol=1.0e-12)
    assert jnp.allclose(sharded_moments, reference_moments, rtol=1.0e-12, atol=1.0e-12)


def test_field_and_ohms_vp_sharding_match_unsharded_when_two_devices_available():
    import jax
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("requires at least two JAX devices for vp sharding")

    vp = jnp.linspace(-1.0, 1.0, 8, dtype=jnp.float64)
    mu = jnp.linspace(0.1, 0.7, 4, dtype=jnp.float64)
    vp_weights = jnp.ones((8,), dtype=jnp.float64) * 0.125
    mu_weights = jnp.ones((4,), dtype=jnp.float64) * 0.15
    abs_b = jnp.asarray([1.0, 1.1, 1.2], dtype=jnp.float64)
    curl = jnp.asarray([0.01, -0.02, 0.03], dtype=jnp.float64)
    is_compute = jnp.ones((3,), dtype=jnp.float64)

    class _Static:
        field_inputs_kernel = staticmethod(field_inputs_kernel)
        static_prefactors = {
            "prefac_hyp_vp": jnp.asarray(0.0, dtype=jnp.float64),
        }
        field_input_arrays = {
            "jacobian": jnp.asarray([0.9, 1.0, 1.1], dtype=jnp.float64),
            "abs_b": abs_b,
            "curl_normb_y": curl,
            "is_compute": is_compute,
            "charge": jnp.asarray([1.0, -1.0], dtype=jnp.float64),
            "prefac_co_qn": jnp.asarray([0.2, 0.3], dtype=jnp.float64),
            "prefac_b_amp": jnp.asarray([0.4, 0.5], dtype=jnp.float64),
            "prefac_b_bpar": jnp.asarray([-0.1, -0.2], dtype=jnp.float64),
            "prefac_bps": jnp.asarray([0.01, -0.02], dtype=jnp.float64),
            "vp": vp,
            "mu": mu,
            "vp_weights": vp_weights,
            "mu_weights": mu_weights,
        }
        ohms_arrays = {
            "lambda_prefactors": jnp.asarray([0.6, 0.7], dtype=jnp.float64),
            "b_prefactors": jnp.asarray([-0.3, 0.4], dtype=jnp.float64),
            "prefac_bps": field_input_arrays["prefac_bps"],
            "abs_b": abs_b,
            "curl_normb_y": curl,
            "is_compute": is_compute,
            "not_in_target": jnp.zeros((3,), dtype=jnp.float64),
            "vp": vp,
            "vp_weights": vp_weights,
            "mu_weights": mu_weights,
        }

    mesh = Mesh(np.asarray(devices[:2], dtype=object).reshape((1, 1, 2, 1)), ("phi", "sp", "vp", "mu"))
    layout = make_runtime_layout(RuntimeShardingConfig(vp=2), mesh)
    raw = jnp.arange(4 * 2 * 3 * 8 * 4, dtype=jnp.float64).reshape((4, 2, 3, 8, 4))
    f = 0.5 + raw * 1.0e-3
    df = f * 0.125
    f_sharded = jax.device_put(f, NamedSharding(mesh, P("phi", "sp", None, "vp", "mu")))
    df_sharded = jax.device_put(df, NamedSharding(mesh, P("phi", "sp", None, "vp", "mu")))
    static = _Static()

    reference_fields = field_inputs(f, static)
    sharded_fields = field_inputs_sharded_spmd(f_sharded, static, layout)
    assert jnp.allclose(sharded_fields.co_qn, reference_fields.co_qn, rtol=1.0e-12, atol=1.0e-12)
    assert jnp.allclose(sharded_fields.b_qn, reference_fields.b_qn, rtol=1.0e-12, atol=1.0e-12)
    assert jnp.allclose(sharded_fields.b_amps_law, reference_fields.b_amps_law, rtol=1.0e-12, atol=1.0e-12)
    assert jnp.allclose(sharded_fields.b_bpar, reference_fields.b_bpar, rtol=1.0e-12, atol=1.0e-12)

    reference_ohms = ohms_inputs(f, df, static)
    sharded_ohms = ohms_inputs_sharded_spmd(f_sharded, df_sharded, static, layout)
    assert jnp.allclose(sharded_ohms[0], reference_ohms[0], rtol=1.0e-12, atol=1.0e-12)
    assert jnp.allclose(sharded_ohms[1], reference_ohms[1], rtol=1.0e-12, atol=1.0e-12)


def test_split_static_ohm_b_supports_vp_mu_sharding_when_four_devices_available():
    import jax
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    devices = jax.devices()
    if len(devices) < 4:
        pytest.skip("requires at least four JAX devices for 2x2 vp/mu sharding")

    vp = jnp.linspace(-1.0, 1.0, 8, dtype=jnp.float64)
    mu = jnp.linspace(0.1, 0.7, 4, dtype=jnp.float64)
    vp_weights = jnp.ones((8,), dtype=jnp.float64) * 0.125
    mu_weights = jnp.ones((4,), dtype=jnp.float64) * 0.15
    abs_b = jnp.asarray([1.0, 1.1, 1.2], dtype=jnp.float64)
    curl = jnp.asarray([0.01, -0.02, 0.03], dtype=jnp.float64)
    is_compute = jnp.ones((3,), dtype=jnp.float64)

    class _Static:
        field_solver_arrays = {}
        static_species_params = jnp.asarray([0.2, -0.1], dtype=jnp.float64)
        static_prefactors = {
            "prefac_hyp_vp": jnp.asarray(0.025, dtype=jnp.float64),
        }

        def __init__(self, static_arrays=None):
            self.static_arrays = {
                "vp": vp,
                "mu": mu,
                "vp_weights": vp_weights,
                "mu_weights": mu_weights,
            } if static_arrays is None else static_arrays
            self.ohms_arrays = {
                "lambda_prefactors": jnp.asarray([0.6, 0.7], dtype=jnp.float64),
                "b_prefactors": jnp.asarray([-0.3, 0.4], dtype=jnp.float64),
                "prefac_bps": jnp.asarray([0.01, -0.02], dtype=jnp.float64),
                "abs_b": abs_b,
                "curl_normb_y": curl,
                "is_compute": is_compute,
                "not_in_target": jnp.zeros((3,), dtype=jnp.float64),
                "vp": vp,
                "mu": mu,
                "vp_weights": vp_weights,
                "mu_weights": mu_weights,
            }

        def _replace(self, **kwargs):
            return _Static(static_arrays=kwargs.get("static_arrays", self.static_arrays))

        def static_toroidal_kernel(self, f, phi, apar, bpar, species_params, arrays, prefactors):
            dfdvp, hyp_vp = centered_vp_terms(f, self)
            return self.static_toroidal_kernel_with_vp_terms(
                f,
                phi,
                apar,
                bpar,
                dfdvp,
                hyp_vp,
                species_params,
                arrays,
                prefactors,
            )

        def static_toroidal_kernel_with_vp_terms(
            self,
            f,
            phi,
            apar,
            bpar,
            dfdvp,
            hyp_vp,
            species_params,
            arrays,
            prefactors,
        ):
            field_term = (0.01 * phi + 0.02 * apar - 0.005 * bpar)[:, None, :, None, None]
            species_term = species_params[None, :, None, None, None]
            vp_term = 0.02 * arrays["vp"][None, None, None, :, None]
            mu_term = 0.03 * arrays["mu"][None, None, None, None, :]
            return (
                0.125 * f
                + field_term
                + species_term
                + vp_term
                + mu_term
                + 0.2 * dfdvp
                - 0.1 * hyp_vp
                + 0.01 * prefactors["prefac_hyp_vp"] * f
            )

    mesh = Mesh(np.asarray(devices[:4], dtype=object).reshape((1, 1, 2, 2)), ("phi", "sp", "vp", "mu"))
    layout = make_runtime_layout(RuntimeShardingConfig(vp=2, mu=2), mesh)
    raw = jnp.arange(4 * 2 * 3 * 8 * 4, dtype=jnp.float64).reshape((4, 2, 3, 8, 4))
    f = 0.5 + raw * 1.0e-3
    phi = jnp.arange(4 * 3, dtype=jnp.float64).reshape((4, 3)) * 0.01
    apar = phi + 0.2
    bpar = phi - 0.1
    f_sharded = jax.device_put(f, NamedSharding(mesh, P("phi", "sp", None, "vp", "mu")))
    field_sharding = NamedSharding(mesh, P("phi", None))
    state = JaxState(
        time=jnp.asarray(0.0),
        step_index=jnp.asarray(0),
        phi=jax.device_put(phi, field_sharding),
        apar=jax.device_put(apar, field_sharding),
        bpar=jax.device_put(bpar, field_sharding),
        f=f_sharded,
    )
    static = _Static()

    full_static = static_rhs_sharded_spmd(state.f, state.phi, state.apar, state.bpar, static, layout)
    expected_static_b = ohms_inputs_sharded_spmd(state.f, full_static, static, layout)[1]
    actual_static_b = jnp.zeros_like(expected_static_b)
    for mu_start in range(2):
        static_mu = static_rhs_mu_chunk_sharded_spmd(
            state,
            static,
            layout,
            jnp.asarray(mu_start, dtype=jnp.int32),
            mu_size=1,
        )
        actual_static_b = actual_static_b + ohm_b_project_mu_chunk_sharded_spmd(
            static_mu,
            static,
            layout,
            jnp.asarray(mu_start, dtype=jnp.int32),
        )

    assert jnp.allclose(actual_static_b, expected_static_b, rtol=1.0e-12, atol=1.0e-12)

    static_mu_chunk = static_rhs_mu_chunk_sharded_spmd(
        state,
        static,
        layout,
        jnp.asarray(0, dtype=jnp.int32),
        mu_size=2,
    )
    actual_chunked_static_b = ohm_b_project_mu_chunk_sharded_spmd(
        static_mu_chunk,
        static,
        layout,
        jnp.asarray(0, dtype=jnp.int32),
    )

    assert jnp.allclose(actual_chunked_static_b, expected_static_b, rtol=1.0e-12, atol=1.0e-12)


def test_collision_ohm_b_component_supports_vp_mu_sharding_when_four_devices_available():
    import jax
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from genejax.jax.collision_operator import _jax_bgk_collision_kernel

    devices = jax.devices()
    if len(devices) < 4:
        pytest.skip("requires at least four JAX devices for 2x2 vp/mu sharding")

    vp = jnp.linspace(-1.0, 1.0, 8, dtype=jnp.float64)
    mu = jnp.linspace(0.1, 0.7, 4, dtype=jnp.float64)
    vp_weights = jnp.ones((8,), dtype=jnp.float64) * 0.125
    mu_weights = jnp.ones((4,), dtype=jnp.float64) * 0.15
    abs_b = jnp.asarray([1.0, 1.1, 1.2], dtype=jnp.float64)
    curl = jnp.asarray([0.01, -0.02, 0.03], dtype=jnp.float64)
    is_compute = jnp.ones((3,), dtype=jnp.float64)

    class _Config:
        coll_type_id = 1

    class _Static:
        config = _Config()
        field_solver_arrays = {}
        ohms_arrays = {
            "lambda_prefactors": jnp.asarray([0.6, 0.7], dtype=jnp.float64),
            "b_prefactors": jnp.asarray([-0.3, 0.4], dtype=jnp.float64),
            "prefac_bps": jnp.asarray([0.01, -0.02], dtype=jnp.float64),
            "abs_b": abs_b,
            "curl_normb_y": curl,
            "is_compute": is_compute,
            "not_in_target": jnp.zeros((3,), dtype=jnp.float64),
            "vp": vp,
            "vp_weights": vp_weights,
            "mu_weights": mu_weights,
        }
        collision_arrays = {
            "abs_b": abs_b,
            "curl_normb_y": curl,
            "is_compute": is_compute,
            "vp": vp,
            "mu": mu,
            "vp_weights": vp_weights,
            "mu_weights": mu_weights,
            "mass": jnp.asarray([2.0, 1.0], dtype=jnp.float64),
            "charge": jnp.asarray([1.0, -1.0], dtype=jnp.float64),
            "temp_scaling": jnp.asarray([1.0, 1.3], dtype=jnp.float64),
        }
        collision_params = {
            "rho_over_l": jnp.asarray(0.01, dtype=jnp.float64),
            "coll_ref": jnp.asarray(0.05, dtype=jnp.float64),
            "dens_floor": jnp.asarray(1.0e-12, dtype=jnp.float64),
            "temp_floor": jnp.asarray(1.0e-12, dtype=jnp.float64),
            "relx_type": jnp.asarray(0, dtype=jnp.int32),
            "electron_index": jnp.asarray(1, dtype=jnp.int32),
            "prefac_sqlambda_d": jnp.asarray(1.0e-4, dtype=jnp.float64),
            "prefac_sqlambda_db": jnp.asarray(1.0e-5, dtype=jnp.float64),
            "prefac_sqlambda_l": jnp.asarray(1.0e-6, dtype=jnp.float64),
        }
        collision_kernel = staticmethod(jax.jit(_jax_bgk_collision_kernel))

    mesh = Mesh(np.asarray(devices[:4], dtype=object).reshape((1, 1, 2, 2)), ("phi", "sp", "vp", "mu"))
    layout = make_runtime_layout(RuntimeShardingConfig(vp=2, mu=2), mesh)
    raw = jnp.arange(4 * 2 * 3 * 8 * 4, dtype=jnp.float64).reshape((4, 2, 3, 8, 4))
    f = 0.5 + raw * 1.0e-3
    collog = jnp.ones((4, 3), dtype=jnp.float64) * 3.0
    f_sharded = jax.device_put(f, NamedSharding(mesh, P("phi", "sp", None, "vp", "mu")))
    field_sharding = NamedSharding(mesh, P("phi", None))
    state = JaxState(
        time=jnp.asarray(0.0),
        step_index=jnp.asarray(0),
        phi=jax.device_put(jnp.zeros((4, 3), dtype=jnp.float64), field_sharding),
        apar=jax.device_put(jnp.zeros((4, 3), dtype=jnp.float64), field_sharding),
        bpar=jax.device_put(jnp.zeros((4, 3), dtype=jnp.float64), field_sharding),
        f=f_sharded,
    )
    collog_sharded = jax.device_put(collog, field_sharding)
    static = _Static()

    moments = collision_moments_sharded_spmd(state.f, static, layout)
    collision_df = collision_rhs_sharded_spmd(state.f, collog_sharded, static, layout, moments=moments)
    expected = ohms_inputs_sharded_spmd(state.f, collision_df, static, layout)[1]
    actual = ohm_b_from_state_components_sharded_spmd(
        state,
        static,
        layout,
        collog=collog_sharded,
        collision_moments=moments,
        component="collision",
    )

    assert jnp.allclose(actual, expected, rtol=1.0e-12, atol=1.0e-12)
