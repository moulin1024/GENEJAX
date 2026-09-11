"""One-host phi × species placement for the production JAX kernels."""

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec

@dataclass(frozen=True)
class LocalBlock:
    """Static ownership contract; complete mesh and velocity axes stay local."""
    phi_parts: int = 1
    species_parts: int = 1
    halo_width: int = 2


def phi_halos(value, parts):
    """Return boundary buffers only, never concatenate a copy of the interior."""
    if parts == 1:
        indices = jnp.arange(2)
        return value[(value.shape[0] - 2 + indices) % value.shape[0]], value[indices % value.shape[0]]
    right = [(i, (i + 1) % parts) for i in range(parts)]
    left = [(i, (i - 1) % parts) for i in range(parts)]
    if value.shape[0] >= 2:
        return (jax.lax.ppermute(value[-2:], "phi", right),
                jax.lax.ppermute(value[:2], "phi", left))
    lower = jax.lax.ppermute(value, "phi", right)
    upper = jax.lax.ppermute(value, "phi", left)
    return (jnp.concatenate((jax.lax.ppermute(lower, "phi", right), lower)),
            jnp.concatenate((upper, jax.lax.ppermute(upper, "phi", left))))


def stencil_tile(value, halos, index, previous=None):
    """Read five planes from owned storage plus two small boundary buffers."""
    lower, upper = halos
    n = value.shape[0]
    def read(i):
        def interior():
            if previous is None:
                return value[i]
            return jax.lax.cond(i < index, lambda: previous[2 + i - index],
                                lambda: value[i])
        return jax.lax.cond(i < 0, lambda: lower[i + 2],
            lambda: jax.lax.cond(i >= n, lambda: upper[i - n], interior))
    return jnp.stack([read(index + offset) for offset in (-2, -1, 0, 1, 2)])


@dataclass(frozen=True)
class PhiSpeciesSharding:
    mesh: Mesh

    @classmethod
    def build(cls, *, phi_parts: int, species_parts: int, species_count: int, n_phi: int):
        if phi_parts < 1 or species_parts < 1:
            raise ValueError("phi and species partition counts must be positive")
        if species_parts > 2 or species_count > 2:
            raise ValueError("species sharding supports at most 2 species (ion and electron) and 2 species partitions")
        if species_parts > species_count or species_count % species_parts:
            raise ValueError("species partitions must evenly divide the species count")
        if n_phi < phi_parts or n_phi % phi_parts:
            raise ValueError("phi partitions must evenly divide n_phi")
        if jax.process_count() != 1:
            raise ValueError("phi_species sharding currently requires one host and one JAX process")
        count = phi_parts * species_parts
        devices = jax.local_devices()
        if len(devices) < count:
            raise ValueError(f"JAX exposes {len(devices)} local devices, but {count} are required")
        return cls(Mesh(np.asarray(devices[:count]).reshape(phi_parts, species_parts), ("phi", "species")))

    @property
    def distribution(self):
        return NamedSharding(self.mesh, PartitionSpec("phi", "species", None, None, None))

    @property
    def fields(self):
        return NamedSharding(self.mesh, PartitionSpec("phi", None))

    def place_state(self, state):
        return replace(
            state,
            distribution=jax.device_put(state.distribution, self.distribution),
            fields=replace(state.fields, **{
                name: jax.device_put(getattr(state.fields, name), self.fields)
                for name in ("phi", "apar", "bpar", "epar")
                if getattr(state.fields, name) is not None
            }),
        )
