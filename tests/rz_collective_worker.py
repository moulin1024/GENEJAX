"""GPU regression: mixed zero/nonzero field teams must initialize collectives.

Four adjacent phi devices on each host deliberately disagree on whether the
initial guess is converged. This exercises XLA's first-call rendezvous, which
CPU-only tests cannot detect. Takes the RZ partition count from device count.
"""
import os
import numpy as np
import jax
import jax.numpy as jnp
from scipy import sparse
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from genejax.backend.jax.compat import shard_map

jax.distributed.initialize(coordinator_address=os.environ["GENEJAX_COORDINATOR"],
    num_processes=int(os.environ["SLURM_NTASKS"]), process_id=int(os.environ["SLURM_PROCID"]),
    local_device_ids=tuple(range(4)))
from genejax.sharding.rz_partition import balanced_graph_partition
from genejax.field_solver.gmg.rz import DistributedGMG
from genejax.field_solver.hierarchy import jaxify_hierarchy, make_static_from_levels
from genejax.field_solver.operators import field_matvec_batched
from genejax.field_solver.stage.policies import GMGPolicy
from genejax.field_solver.validation.annulus_mms import (
    AnnulusMMSConfig, build_annulus_hierarchy, build_jax_operators, manufactured_exact)

if os.environ.get("GENEJAX_RZ_NEGATIVE_CONTROL") == "1":
    # Deliberately restore the pre-fix behavior in this diagnostic process
    # only. It should time out on GPU; never used by production stepping.
    import genejax.field_solver.gmg.rz as rz_module
    original_krylov = rz_module.bicgstab_batched
    def old_krylov(*args, **kwargs):
        kwargs["initialize_collectives"] = False
        return original_krylov(*args, **kwargs)
    rz_module.bicgstab_batched = old_krylov

parts = jax.device_count() // 4
config = AnnulusMMSConfig(n=24, levels=3, batch_size=2, rtol=1.e-10, maxiter=120)
host = build_annulus_hierarchy(config)
levels = jaxify_hierarchy(tuple(host), jnp)
static = make_static_from_levels(levels, jnp, presweeps=4, postsweeps=4, coarsest_sweeps=20)
operators = build_jax_operators(host, static, config, jnp)
batched = tuple({key: jnp.stack([value, value]) for key, value in level.items()} for level in operators)
base = jnp.asarray(manufactured_exact(host[0], config))
exact = jnp.stack([base, 1.125 * base])
rhs = field_matvec_batched(batched[0]["coeffs"], exact, static)
fes, inner = np.asarray(levels[0]["fes"]) - 1, np.asarray(levels[0]["inner0"])
graph = sparse.csr_matrix((np.ones(fes.size), (np.repeat(inner, 5), fes.ravel())), shape=(len(base), len(base)))
groups = balanced_graph_partition(np.stack((host[0]["cart_i"], host[0]["cart_j"]), axis=1), graph, parts)
solver = DistributedGMG(static, groups, minimum_coarse_rows=64)
rows = solver.finest.rows
devices = sorted(jax.devices(), key=lambda device: (device.process_index, device.id))
mesh = Mesh(np.asarray(devices).reshape(parts, 4).T, ("phi", "rz"))
policy = GMGPolicy(tol=1.e-10, atol=1.e-12, maxiter=120, presweeps=4, postsweeps=4, coarsest_sweeps=20)
def solve(guess, offset):
    active = (jax.lax.axis_index("phi") + offset) % 2 == 1
    batch = {"coeffs": batched[0]["coeffs"], "diag": batched[0]["diag"],
             "rhs": jnp.where(active, rhs, 0.), "level_operators": batched}
    value, diagnostics = solver.solve(batch, guess, policy)
    return value, diagnostics[None]
fn = jax.jit(shard_map(solve, mesh=mesh, in_specs=(P("phi", "rz"), P()),
                       out_specs=(P("phi", "rz"), P("phi")), check_rep=False))
shape = (8, parts * rows.width)
guess = jax.make_array_from_callback(shape, NamedSharding(mesh, P("phi", "rz")),
    lambda index: np.zeros(tuple((sl.stop or n) - (sl.start or 0) for sl, n in zip(index, shape))))
for offset in (0, 1):
    actual, diagnostic = fn(guess, offset)
    jax.block_until_ready((actual, diagnostic))
    expected = np.asarray(exact)[:, rows.owned_ids].reshape(2, -1) * rows.owned_valid.ravel()[None]
    for shard in actual.addressable_shards:
        phi = (shard.index[0].start or 0) // 2
        wanted = expected[:, shard.index[1]] if (phi + offset) % 2 else np.zeros_like(expected[:, shard.index[1]])
        np.testing.assert_allclose(shard.data, wanted, rtol=1.e-7, atol=1.e-7)
    for shard in diagnostic.addressable_shards:
        phi = shard.index[0].start or 0
        if (phi + offset) % 2 == 0:
            np.testing.assert_array_equal(shard.data, np.zeros_like(shard.data))
    print(f"mixed converged/unconverged collective gate passed: offset={offset}", flush=True)
jax.distributed.shutdown()
