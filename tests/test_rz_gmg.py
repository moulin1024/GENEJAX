import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import sparse
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from jax.experimental.shard_map import shard_map

from genejax.sharding.rz_partition import balanced_graph_partition
from genejax.field_solver.gmg.rz import DistributedGMG
from genejax.field_solver.gmg import solve_field_operator_gmg_batched
from genejax.field_solver.hierarchy import jaxify_hierarchy, make_static_from_levels
from genejax.field_solver.operators import field_matvec_batched
from genejax.field_solver.stage.policies import GMGPolicy
from genejax.field_solver.validation.annulus_mms import (
    AnnulusMMSConfig, build_annulus_hierarchy, build_jax_operators, manufactured_exact)


@pytest.mark.parametrize("parts", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("compact", [False, True])
def test_rz_gmg_manufactured_solution_and_agglomeration(parts, compact):
    if jax.device_count() < parts:
        pytest.skip("requires up to sixteen devices")
    config = AnnulusMMSConfig(n=24, levels=3, batch_size=2, rtol=1.e-10, maxiter=120)
    host = build_annulus_hierarchy(config)
    levels = jaxify_hierarchy(tuple(host), jnp)
    static = make_static_from_levels(levels, jnp, presweeps=4, postsweeps=4, coarsest_sweeps=20)
    operators = build_jax_operators(host, static, config, jnp)
    batched = tuple({key: jnp.stack([value, value]) for key, value in level.items()} for level in operators)
    if compact:
        batched = tuple({"coeffs": {
            "coeffs_base": entry["coeffs"][0].at[:, 4].add(-.731),
            "lambda": jnp.full(entry["coeffs"].shape[:2], .731)}, "diag": entry["diag"]}
            for entry in batched)
    base = jnp.asarray(manufactured_exact(host[0], config))
    exact = jnp.stack([base, 1.125 * base])
    rhs = field_matvec_batched(batched[0]["coeffs"], exact, static)
    n = len(base)
    fes = np.asarray(levels[0]["fes"]) - 1
    graph = sparse.csr_matrix((np.ones(fes.size),
                              (np.repeat(np.asarray(levels[0]["inner0"]), 5), fes.ravel())), shape=(n, n))
    coords = np.stack((host[0]["cart_i"], host[0]["cart_j"]), axis=1)
    groups = balanced_graph_partition(coords, graph, parts)
    solver = DistributedGMG(static, groups, minimum_coarse_rows=64)
    assert solver.levels[-1].active <= solver.levels[0].active
    rows = solver.finest.rows
    policy = GMGPolicy(tol=1.e-10, atol=1.e-12, maxiter=120, presweeps=4, postsweeps=4, coarsest_sweeps=20)
    batch = {"coeffs": batched[0]["coeffs"], "rhs": rhs, "diag": batched[0]["diag"], "level_operators": batched}
    mesh = Mesh(np.asarray(jax.devices()[:parts]), ("rz",))
    guess = jax.device_put(jnp.zeros((2, parts * rows.width)), NamedSharding(mesh, P(None, "rz")))
    fn = jax.jit(shard_map(lambda x: solver.solve(batch, x, policy), mesh=mesh,
                           in_specs=P(None, "rz"), out_specs=(P(None, "rz"), P()), check_rep=False))
    actual, diagnostics = fn(guess)
    packed = np.asarray(actual).reshape(2, parts, rows.width)
    expected = np.asarray(exact)[:, rows.owned_ids] * rows.owned_valid[None]
    np.testing.assert_allclose(packed, expected, atol=1.e-7, rtol=1.e-7)
    assert float(diagnostics[1]) < 5.e-10
    native, _ = jax.jit(lambda: solve_field_operator_gmg_batched(
        batched[0]["coeffs"], rhs, batched[0]["diag"], static, level_operators=batched,
        tol=policy.tol, atol=policy.atol, maxiter=policy.maxiter,
        gmg_presweeps=4, gmg_postsweeps=4, gmg_coarsest_sweeps=20))()
    wanted = np.asarray(native)[:, rows.owned_ids] * rows.owned_valid[None]
    np.testing.assert_allclose(packed, wanted, atol=1.e-8, rtol=1.e-8)
    hlo = fn.lower(guess).compile().as_text()
    assert "all-gather(" not in hlo, "iterative solver must not gather full RZ vectors"
