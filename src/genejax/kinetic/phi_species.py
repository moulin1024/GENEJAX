"""Mesh-local production static RHS with one phi halo exchange per call."""

from functools import partial

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P


def mesh_local_static_kernel(static, layout):
    """Keep species local and evaluate only owned phi planes after halo exchange."""
    phi_parts = layout.mesh.shape["phi"]
    periodic = static["static_toroidal_kernel"]
    center = static["static_toroidal_center_kernel"]

    def halo(value):
        right = [(i, (i + 1) % phi_parts) for i in range(phi_parts)]
        left = [(i, (i - 1) % phi_parts) for i in range(phi_parts)]
        if value.shape[0] >= 2:
            lower = jax.lax.ppermute(value[-2:], "phi", right)
            upper = jax.lax.ppermute(value[:2], "phi", left)
        else:
            near_lower = jax.lax.ppermute(value, "phi", right)
            near_upper = jax.lax.ppermute(value, "phi", left)
            lower = jnp.concatenate((jax.lax.ppermute(near_lower, "phi", right), near_lower))
            upper = jnp.concatenate((near_upper, jax.lax.ppermute(near_upper, "phi", left)))
        return jnp.concatenate((lower, value, upper), axis=0)

    @partial(
        jax.shard_map, mesh=layout.mesh,
        in_specs=(P("phi", "species"), P("phi"), P("phi"), P("phi"), P("species"), P(), P()),
        out_specs=P("phi", "species"),
    )
    def run(f, phi, apar, bpar, species, arrays, psolvers):
        if phi_parts == 1:
            return periodic(f, phi, apar, bpar, species, arrays, psolvers)
        field_halos = halo(jnp.stack((phi, apar, bpar), axis=-1))
        return center(
            halo(f), field_halos[..., 0], field_halos[..., 1], field_halos[..., 2],
            species, arrays, psolvers, local_start=2, local_size=f.shape[0],
        )

    return run
