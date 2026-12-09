import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import sparse
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from jax.experimental.shard_map import shard_map
from genejax.sharding.rz_partition import balanced_graph_partition, rows_for_graph


@pytest.mark.parametrize("parts", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("bucketed", [True, False])
def test_rz_sparse_halo_and_padding(parts, bucketed):
    if jax.device_count() < parts:
        pytest.skip("requires up to sixteen devices")
    n = 35
    coordinates = np.stack(np.divmod(np.arange(n), 7), axis=1)
    rows = np.repeat(np.arange(n), 3)
    cols = np.stack((np.arange(n), (np.arange(n) + 1) % n, (np.arange(n) + 9) % n), axis=1).ravel()
    graph = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    groups = balanced_graph_partition(coordinates, graph, parts)
    plan = rows_for_graph(groups, graph)
    if not bucketed:
        from genejax.sharding.rz_partition import RZRows
        plan = RZRows.build(groups, [np.unique(graph[ids].indices) for ids in groups], n,
                            bucket_by_capacity=False)
    np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(n))
    assert max(map(len, groups)) - min(map(len, groups)) <= 1
    source = np.arange(n * 6, dtype=float).reshape(n, 2, 3)
    packed = source[plan.owned_ids] * plan.owned_valid[..., None, None]
    mesh = Mesh(np.asarray(jax.devices()[:parts]), ("rz",))
    sharding = NamedSharding(mesh, P("rz"))
    f = jax.device_put(packed.reshape(parts * plan.width, 2, 3), sharding)
    fn = jax.jit(shard_map(lambda x: plan.exchange(x, axis=0), mesh=mesh,
                           in_specs=P("rz"), out_specs=P("rz"), check_rep=False))
    result = np.asarray(fn(f)).reshape(parts, plan.extended_width, 2, 3)
    expected = source[plan.extended_ids] * plan.extended_valid[..., None, None]
    np.testing.assert_array_equal(result, expected)
    hlo = fn.lower(f).compile().as_text()
    assert "all-gather(" not in hlo
    assert "all-reduce(" not in hlo


def test_rz_invalid_partition_counts():
    for parts in (0, 3, 8):
        with pytest.raises(ValueError, match="power of two"):
            balanced_graph_partition(np.zeros((4, 2)), sparse.eye(4).tocsr(), parts)


def test_balanced_csr_padding_preserves_operator_and_bounds_row_work():
    from genejax.backend.jax.rz import balanced_csr_tables
    rng = np.random.default_rng(417)
    matrices = [sparse.random(17, 17, density=density, random_state=rng, format="csr")
                for density in (0., .03, .2, .8)]
    tables = balanced_csr_tables(matrices)
    capacity = max(m.nnz for m in matrices)
    for rank, matrix in enumerate(matrices):
        actual = sparse.csr_matrix((tables["csr_data"][rank], tables["csr_indices"][rank],
                                    tables["csr_indptr"][rank]), shape=matrix.shape)
        np.testing.assert_array_equal(actual.toarray(), matrix.toarray())
        assert actual.has_sorted_indices
        added = np.diff(actual.indptr) - np.diff(matrix.indptr)
        assert added.max() - added.min() <= 1
        assert actual.nnz == capacity
