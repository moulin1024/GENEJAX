import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, PartitionSpec as P
try:
    from jax import shard_map
except ImportError:
    from jax.experimental.shard_map import shard_map
from genejax.backend.jax.phi_species import phi_halos


@pytest.mark.parametrize("parts,local_phi", [(1, 1), (2, 1), (2, 2), (2, 5),
                                             (3, 2), (4, 1), (4, 2), (4, 5),
                                             (8, 1), (8, 2), (8, 5)])
@pytest.mark.parametrize("selection", ["conditional", "dataflow"])
@pytest.mark.parametrize("ndim", [3, 5])
def test_paired_halos_preserve_periodic_plane_order(parts, local_phi, selection, ndim):
    if jax.local_device_count() < parts:
        pytest.skip("requires up to four devices")
    mesh = Mesh(np.asarray(jax.devices()[:parts]), ("phi",))
    value = jnp.arange(parts * local_phi * 6).reshape(parts * local_phi, 2, 3)
    if ndim == 5:
        value = value.reshape(parts * local_phi, 1, 2, 1, 3)
    results = []
    for schedule in ("ring", "paired", "striped"):
        fn = jax.jit(shard_map(lambda x: phi_halos(x, parts, schedule=schedule, selection=selection),
            mesh=mesh, in_specs=P("phi"), out_specs=(P("phi"), P("phi")), check_rep=False))
        results.append(fn(value))
    for direction, offset in ((0, -2), (1, local_phi)):
        indices = np.asarray([(rank * local_phi + offset + i) % value.shape[0]
                              for rank in range(parts) for i in range(2)])
        expected = np.asarray(value)[indices]
        for result in results:
            np.testing.assert_array_equal(result[direction], expected)
