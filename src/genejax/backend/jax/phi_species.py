"""Global phi × vp × mu × species placement with owned velocity tiles."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cache

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from genejax.model.policies import ShardingTransportPolicy
from genejax.sharding import (
    AxisShardingSpec,
    ProcessInfo,
    ShardingLayout,
    ShardingSpec,
    resolve_sharding_layout,
    single_process_layout,
)


@cache
def _reshard_to(sharding):
    return jax.jit(lambda value: value, out_shardings=sharding)

@dataclass(frozen=True)
class LocalBlock:
    """Static ownership contract; RZ stays local, velocity may be partitioned."""
    phi_parts: int = 1
    species_parts: int = 1
    halo_width: int = 2
    mu_parts: int = 1
    vp_parts: int = 1


def vp_halos(value, parts):
    """Two vp cells per edge, with zero ghosts only at global endpoints.

    Exchange the whole owned phi block before any donated stage is updated.
    Even/odd matchings keep both directions of an edge in one transfer.
    """
    if value.shape[-2] < 2:
        raise ValueError("vp halos require at least two owned velocity cells")
    if parts == 1:
        zeros = jnp.zeros_like(value[..., :2, :])
        return zeros, zeros
    if parts % 2:
        return (jax.lax.ppermute(value[..., -2:, :], "vp", [(i, i + 1) for i in range(parts - 1)]),
                jax.lax.ppermute(value[..., :2, :], "vp", [(i + 1, i) for i in range(parts - 1)]))
    odd = jax.lax.axis_index("vp") % 2 == 1
    even_edges = [(i, i ^ 1) for i in range(parts)]
    odd_edges = [(i, i + (1 if i % 2 else -1)) for i in range(1, parts - 1)]
    even = jax.lax.ppermute(jnp.where(odd, value[..., :2, :], value[..., -2:, :]), "vp", even_edges)
    other = (jax.lax.ppermute(jnp.where(odd, value[..., -2:, :], value[..., :2, :]), "vp", odd_edges)
             if odd_edges else jnp.zeros_like(even))
    return jnp.where(odd, even, other), jnp.where(odd, other, even)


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


def phi_halos(value, parts, *, schedule=None, selection=None, transport_policy: ShardingTransportPolicy | None = None):
    """Return boundary buffers only, never concatenate a copy of the interior."""
    if selection is None or schedule is None:
        resolved = ShardingTransportPolicy.from_env() if transport_policy is None else transport_policy
        selection = resolved.phi_halo_select if selection is None else selection
        schedule = resolved.phi_halo_schedule if schedule is None else schedule
    if selection not in {"conditional", "dataflow"}:
        raise ValueError("halo selection must be conditional or dataflow")
    if parts == 1:
        indices = jnp.arange(2)
        return value[(value.shape[0] - 2 + indices) % value.shape[0]], value[indices % value.shape[0]]
    if schedule not in {"ring", "paired", "striped"}:
        raise ValueError("halo schedule must be ring, paired or striped")
    if parts == 2 and value.shape[0] >= 2:
        edges = [(0, 1), (1, 0)]
        if value.shape[0] == 2:
            recv = jax.lax.ppermute(value, "phi", edges)
            return recv, recv
        if value.ndim >= 5:
            # Zero-copy ppermute directly on contiguous boundary slices avoids
            # concatenating/slicing full 5D halo buffers and allows XLA's LHS
            # to overlap both NVLink P2P transfers independently behind compute.
            return (
                jax.lax.ppermute(value[-2:], "phi", edges),
                jax.lax.ppermute(value[:2], "phi", edges),
            )
        packed = jnp.concatenate((value[-2:], value[:2]), axis=0)
        recv = jax.lax.ppermute(packed, "phi", edges)
        return recv[:2], recv[2:]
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


def _resolve_backend_layout(
    *,
    phi_parts: int,
    species_parts: int,
    rz_parts: int = 1,
    vp_parts: int = 1,
    mu_parts: int = 1,
    n_phi: int,
    species_count: int,
    n_mesh: int | None = None,
    n_vp: int | None = None,
    n_mu: int | None = None,
) -> ShardingLayout:
    spec = ShardingSpec(
        axes=(
            AxisShardingSpec("phi", parts=phi_parts, halo_width=2),
            AxisShardingSpec("species", parts=species_parts, halo_width=0),
            AxisShardingSpec("mesh", parts=rz_parts, halo_width=1 if rz_parts > 1 else 0),
            AxisShardingSpec("v_parallel", parts=vp_parts, halo_width=2),
            AxisShardingSpec("mu", parts=mu_parts, halo_width=0),
        )
    )
    axis_sizes = {
        "phi": int(n_phi),
        "species": int(species_count),
        "mesh": int(n_mesh) if n_mesh is not None else max(int(rz_parts), 1),
        "v_parallel": int(n_vp) if n_vp is not None else max(int(vp_parts), 1),
        "mu": int(n_mu) if n_mu is not None else max(int(mu_parts), 1),
    }
    count = phi_parts * species_parts * rz_parts * vp_parts * mu_parts
    return resolve_sharding_layout(spec, axis_sizes, ProcessInfo(0, count))


@dataclass(frozen=True)
class PhiSpeciesSharding:
    """Unified JAX device mesh and sharding contract for 1-device and multi-axis runs."""

    mesh: Mesh
    sharding_layout: ShardingLayout | None = field(default=None, kw_only=True)

    @classmethod
    def single_device(
        cls,
        *,
        device=None,
        axis_sizes: Mapping[str, int] | None = None,
    ) -> "PhiSpeciesSharding":
        """Build a 1-partition layout on one device (Claim 3.1: single-process as layout)."""
        dev = jax.local_devices()[0] if device is None else device
        layout = (
            single_process_layout(axis_sizes, halo_widths={"phi": 2, "v_parallel": 2})
            if axis_sizes is not None
            else None
        )
        return cls(Mesh(np.asarray([[dev]]), ("phi", "species")), sharding_layout=layout)

    @classmethod
    def build(cls, *, phi_parts: int, species_parts: int, species_count: int, n_phi: int,
              mu_parts: int = 1, n_mu: int | None = None,
              vp_parts: int = 1, n_vp: int | None = None,
              n_mesh: int | None = None,
              transport_policy: ShardingTransportPolicy | None = None):
        if vp_parts < 1:
            raise ValueError("vp partition count must be positive")
        if vp_parts > 1 and (n_vp is None or n_vp % vp_parts or n_vp // vp_parts < 2):
            raise ValueError("vp partitions must evenly divide n_vp with at least two cells per shard")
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
        count = phi_parts * species_parts * mu_parts * vp_parts
        devices = sorted(jax.devices(), key=lambda d: (d.process_index, d.id))
        if jax.process_count() > 1 and len(devices) != count:
            raise ValueError("distributed phi_species must use all initialized devices")
        if len(devices) < count:
            raise ValueError(f"JAX exposes {len(devices)} devices, but {count} are required")
        resolved_layout = _resolve_backend_layout(
            phi_parts=phi_parts,
            species_parts=species_parts,
            vp_parts=vp_parts,
            mu_parts=mu_parts,
            n_phi=n_phi,
            species_count=species_count,
            n_mesh=n_mesh,
            n_vp=n_vp,
            n_mu=n_mu,
        )
        resolved_transport = (
            ShardingTransportPolicy.from_env() if transport_policy is None else transport_policy
        )
        if vp_parts > 1:
            axes = ("phi", "vp", "mu", "species")
            sizes = dict(zip(axes, (phi_parts, vp_parts, mu_parts, species_parts), strict=True))
            placement = resolved_transport.vp_mesh_order
            if placement == "phi_vp_2x2":
                if phi_parts % 2 or vp_parts % 2:
                    raise ValueError("phi_vp_2x2 placement requires even phi and vp partitions")
                # Four consecutive devices: a 2-phi x 2-vp rectangle. Balance
                # the two halo directions over GH200's four GPUs/NICs instead
                # of concentrating every off-node edge in one mesh axis.
                grid = np.asarray(devices[:count]).reshape(
                    species_parts, mu_parts, vp_parts // 2, phi_parts // 2, 2, 2)
                grid = grid.transpose(3, 4, 2, 5, 1, 0).reshape(
                    phi_parts, vp_parts, mu_parts, species_parts)
                return cls(Mesh(grid, axes), sharding_layout=resolved_layout)
            order = tuple(placement.split("_"))
            if len(order) != 4 or set(order) != set(axes):
                raise ValueError("GENEJAX_VP_MESH_ORDER must permute phi, vp, mu, species or be phi_vp_2x2")
            grid = np.asarray(devices[:count]).reshape(*(sizes[a] for a in order))
            return cls(
                Mesh(grid.transpose(*(order.index(a) for a in axes)), axes),
                sharding_layout=resolved_layout,
            )
        order = resolved_transport.mu_mesh_order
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
            return cls(Mesh(device_grid[:, 0, :], ("phi", "species")), sharding_layout=resolved_layout)
        return cls(Mesh(device_grid, ("phi", "mu", "species")), sharding_layout=resolved_layout)

    @property
    def is_single_device(self) -> bool:
        return int(self.mesh.size) == 1 and "rz" not in self.mesh.shape

    @property
    def block(self) -> LocalBlock:
        return LocalBlock(
            phi_parts=int(self.mesh.shape.get("phi", 1)),
            species_parts=int(self.mesh.shape.get("species", 1)),
            mu_parts=int(self.mesh.shape.get("mu", 1)),
            vp_parts=int(self.mesh.shape.get("vp", 1)),
        )

    @property
    def sharding_spec(self) -> ShardingSpec:
        rz_parts = int(self.mesh.shape.get("rz", 1))
        return ShardingSpec(
            axes=(
                AxisShardingSpec("phi", parts=self.block.phi_parts, halo_width=self.block.halo_width),
                AxisShardingSpec("species", parts=self.block.species_parts, halo_width=0),
                AxisShardingSpec("mesh", parts=rz_parts, halo_width=1 if rz_parts > 1 else 0),
                AxisShardingSpec("v_parallel", parts=self.block.vp_parts, halo_width=2),
                AxisShardingSpec("mu", parts=self.block.mu_parts, halo_width=0),
            )
        )

    @property
    def distribution(self):
        return NamedSharding(self.mesh, self.distribution_spec)

    @property
    def distribution_spec(self):
        return PartitionSpec("phi", "species", None, "vp" if "vp" in self.mesh.shape else None,
                             "mu" if "mu" in self.mesh.shape else None)

    @property
    def fields(self):
        return NamedSharding(self.mesh, PartitionSpec("phi", None))

    @property
    def field_spec(self):
        return PartitionSpec("phi")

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
