import jax.numpy as jnp
import numpy as np
import pytest

from genejax.jax.operators import (
    static_rhs,
    static_rhs_phi_sharded_simulated,
    static_rhs_phi_sharded_spmd,
    static_rhs_phi_window,
)
from genejax.jax.phi_sharding import (
    PHI_STATIC_RHS_HALO_WIDTH,
    partition_phi,
    phi_window_indices,
)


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
