"""Global phi × species placement, optionally extended with mu ownership."""

from dataclasses import dataclass, replace
from functools import cache
import os

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec

_PHI_HALO_SCHEDULE = os.environ.get("GENEJAX_PHI_HALO_SCHEDULE", "ring")
if _PHI_HALO_SCHEDULE not in {"ring", "paired", "striped"}:
    raise ValueError("GENEJAX_PHI_HALO_SCHEDULE must be ring, paired or striped")
_PHI_HALO_SELECT = os.environ.get("GENEJAX_PHI_HALO_SELECT", "conditional")
if _PHI_HALO_SELECT not in {"conditional", "dataflow"}:
    raise ValueError("GENEJAX_PHI_HALO_SELECT must be conditional or dataflow")


@cache
def _reshard_to(sharding):
    return jax.jit(lambda value: value, out_shardings=sharding)

@dataclass(frozen=True)
class LocalBlock:
    """Static ownership contract; mesh and vp stay local, mu may be partitioned."""
    phi_parts: int = 1
    species_parts: int = 1
    halo_width: int = 2
    mu_parts: int = 1


def _striped_odd_exchange(value, parts):
    """Route a paired halo over two NICs using four adjacent phi ranks/node.

    Ranks 0/3 modulo four own off-node edges; 1/2 relay half of those
    messages. All four NICs carry one half-halo, with three half-halo NVLink
    permutations for packing, local edges, and reassembly. Only boundary
    buffers participate; arithmetic and distribution ownership are unchanged.
    Other placements remain numerically valid, but may not save network time.
    """
    rank = jax.lax.axis_index("phi")
    boundary = (rank % 4 == 0) | (rank % 4 == 3)
    buddies = [(i, i ^ 1) for i in range(parts)]
    local_edges = [(i, 4 * (i // 4) + 3 - i % 4) for i in range(parts)]
    remote_edges = [(i, (4 * (i // 4) + 3 - i % 4
                         + (-4 if i % 4 < 2 else 4)) % parts) for i in range(parts)]
    # Split a contiguous leading plane dimension instead of strided velocity
    # columns: both halves then have identical layouts without transpose work.
    first, second = value[:1], value[1:]
    relayed = jax.lax.ppermute(second, "phi", buddies)
    remote = jax.lax.ppermute(jnp.where(boundary, first, relayed), "phi", remote_edges)
    local = jax.lax.ppermute(jnp.where(boundary, relayed, first), "phi", local_edges)
    recv_first = jnp.where(boundary, remote, local)
    recv_second = jax.lax.ppermute(jnp.where(boundary, local, remote), "phi", buddies)
    return jnp.concatenate((recv_first, recv_second), axis=0)


def phi_halos(value, parts, *, schedule=None, selection=None):
    """Return boundary buffers only, never concatenate a copy of the interior."""
    selection = _PHI_HALO_SELECT if selection is None else selection
    if selection not in {"conditional", "dataflow"}:
        raise ValueError("halo selection must be conditional or dataflow")
    if parts == 1:
        indices = jnp.arange(2)
        return value[(value.shape[0] - 2 + indices) % value.shape[0]], value[indices % value.shape[0]]
    schedule = _PHI_HALO_SCHEDULE if schedule is None else schedule
    if schedule not in {"ring", "paired", "striped"}:
        raise ValueError("halo schedule must be ring, paired or striped")
    striped = schedule == "striped" and parts >= 8 and parts % 4 == 0 and value.ndim >= 5
    if schedule in {"paired", "striped"} and parts % 2 == 0 and value.shape[0] >= 2:
        # Two matchings of the periodic ring. Each matching exchanges BOTH
        # directions across its edges, so inter-host send and receive can
        # progress concurrently instead of occupying separate directional
        # rounds. Payload remains exactly two owned boundary planes.
        odd = jax.lax.axis_index("phi") % 2 == 1
        even_edges = [(i, i ^ 1) for i in range(parts)]
        odd_edges = [(i, (i + (1 if i % 2 else -1)) % parts)
                     for i in range(parts)]
        if value.ndim < 5 or selection == "dataflow":
            # Keep field-sized selection in GPU dataflow. A host-controlled
            # conditional between async halo starts and local field consumers
            # can obstruct latency hiding. The opt-in distribution path
            # makes this tradeoff explicit: two selected boundary outputs,
            # never an extra copy of the full interior.
            recv_even = jax.lax.ppermute(jnp.where(odd, value[:2], value[-2:]),
                                       "phi", even_edges)
            send_odd = jnp.where(odd, value[-2:], value[:2])
            recv_odd = (_striped_odd_exchange(send_odd, parts) if striped else
                        jax.lax.ppermute(send_odd, "phi", odd_edges))
            return (jnp.where(odd, recv_even, recv_odd),
                    jnp.where(odd, recv_odd, recv_even))
        send_even = jax.lax.cond(odd, lambda: value[:2], lambda: value[-2:])
        send_odd = jax.lax.cond(odd, lambda: value[-2:], lambda: value[:2])
        recv_even = jax.lax.ppermute(send_even, "phi", even_edges)
        recv_odd = (_striped_odd_exchange(send_odd, parts) if striped else
                    jax.lax.ppermute(send_odd, "phi", odd_edges))
        return jax.lax.cond(odd, lambda: (recv_even, recv_odd),
                            lambda: (recv_odd, recv_even))
    right = [(i, (i + 1) % parts) for i in range(parts)]
    left = [(i, (i - 1) % parts) for i in range(parts)]
    if value.shape[0] >= 2:
        return (jax.lax.ppermute(value[-2:], "phi", right),
                jax.lax.ppermute(value[:2], "phi", left))
    lower = jax.lax.ppermute(value, "phi", right)
    upper = jax.lax.ppermute(value, "phi", left)
    return (jnp.concatenate((jax.lax.ppermute(lower, "phi", right), lower)),
            jnp.concatenate((upper, jax.lax.ppermute(upper, "phi", left))))


def stencil_tile(value, halos, index, previous=None, *, stack=True):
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
    planes = tuple(read(index + offset) for offset in (-2, -1, 0, 1, 2))
    return jnp.stack(planes) if stack else planes


@dataclass(frozen=True)
class PhiSpeciesSharding:
    mesh: Mesh

    @classmethod
    def build(cls, *, phi_parts: int, species_parts: int, species_count: int, n_phi: int,
              mu_parts: int = 1, n_mu: int | None = None):
        if phi_parts < 1 or species_parts < 1 or mu_parts < 1:
            raise ValueError("phi, species and mu partition counts must be positive")
        if mu_parts > 1 and (n_mu is None or n_mu < mu_parts or n_mu % mu_parts):
            raise ValueError("mu partitions must evenly divide n_mu")
        if species_parts > 2 or species_count > 2:
            raise ValueError("species sharding supports at most 2 species (ion and electron) and 2 species partitions")
        if species_parts > species_count or species_count % species_parts:
            raise ValueError("species partitions must evenly divide the species count")
        if n_phi < phi_parts or n_phi % phi_parts:
            raise ValueError("phi partitions must evenly divide n_phi")
        count = phi_parts * species_parts * mu_parts
        devices = sorted(jax.devices(), key=lambda d: (d.process_index, d.id))
        if jax.process_count() > 1 and len(devices) != count:
            raise ValueError("distributed phi_species must use all initialized devices")
        if len(devices) < count:
            raise ValueError(f"JAX exposes {len(devices)} devices, but {count} are required")
        order = os.environ.get("GENEJAX_MU_MESH_ORDER", "phi_mu_species")
        if order == "phi_mu_species":
            device_grid = np.asarray(devices[:count]).reshape(phi_parts, mu_parts, species_parts)
        elif order == "mu_phi_species":
            # Place the large phi-distribution exchange on NVLink where
            # possible; move the small mu-moment reduction across hosts.
            device_grid = np.asarray(devices[:count]).reshape(mu_parts, phi_parts, species_parts).transpose(1, 0, 2)
        elif order == "species_mu_phi":
            # Four adjacent phi owners per GH200 node. This trades remote
            # species moments for fewer inter-host distribution-halo edges.
            device_grid = np.asarray(devices[:count]).reshape(species_parts, mu_parts, phi_parts).transpose(2, 1, 0)
        else:
            raise ValueError("GENEJAX_MU_MESH_ORDER must be phi_mu_species, mu_phi_species or species_mu_phi")
        if mu_parts == 1:
            # Keep the public two-axis contract while honoring physical
            # placement. In particular, species_mu_phi groups four adjacent
            # phi ranks per GH200 node even when mu is not partitioned.
            return cls(Mesh(device_grid[:, 0, :], ("phi", "species")))
        return cls(Mesh(device_grid, ("phi", "mu", "species")))

    @property
    def distribution(self):
        return NamedSharding(self.mesh, self.distribution_spec)

    @property
    def distribution_spec(self):
        return PartitionSpec("phi", "species", None, None,
                             "mu" if "mu" in self.mesh.shape else None)

    @property
    def fields(self):
        return NamedSharding(self.mesh, PartitionSpec("phi", None))

    def place_state(self, state):
        return replace(
            state,
            distribution=self.place_array(state.distribution, self.distribution),
            fields=replace(state.fields, **{
                name: self.place_array(getattr(state.fields, name), self.fields)
                for name in ("phi", "apar", "bpar", "epar")
                if getattr(state.fields, name) is not None
            }),
        )

    @staticmethod
    def place_array(value, sharding):
        if isinstance(value, jax.Array) and not value.is_fully_addressable:
            return _reshard_to(sharding)(value)
        if jax.process_count() == 1:
            return jax.device_put(value, sharding)
        host = np.asarray(value)
        return jax.make_array_from_callback(host.shape, sharding, lambda index: host[index])
