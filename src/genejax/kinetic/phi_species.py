"""Mesh-local production static RHS with one phi halo exchange per call."""

from functools import partial

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from genejax.backend.phi_species import phi_halos
try:
    from jax import shard_map
except ImportError:
    from jax.experimental.shard_map import shard_map


def mesh_local_static_kernel(static, layout):
    """Keep species local and evaluate only owned phi planes after halo exchange."""
    phi_parts = layout.mesh.shape["phi"]
    periodic = static["static_toroidal_kernel"]
    center = static["static_toroidal_center_kernel"]

    def halo(value):
        lower, upper = phi_halos(value, phi_parts)
        return jnp.concatenate((lower, value, upper), axis=0)

    @partial(
        shard_map, mesh=layout.mesh,
        in_specs=(P("phi", "species"), P("phi"), P("phi"), P("phi"), P("species"), P(), P()),
        out_specs=P("phi", "species"),
        check_rep=False,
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
