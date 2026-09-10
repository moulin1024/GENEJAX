"""One-host phi × species placement for the production JAX kernels."""

from dataclasses import dataclass, replace

import jax
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec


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
