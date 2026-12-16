"""Host-side spatial ownership and sparse, explicitly scheduled RZ halos.

Global row IDs remain the numerical identity. Packed rows are only a storage
layout; padding and partition boundaries never become physical boundaries.
"""
from dataclasses import dataclass

import numpy as np
from scipy import sparse


def balanced_graph_partition(coordinates, graph, parts):
    """Balanced recursive coordinate cuts, selected by actual graph traffic.

Choose between R and Z median cuts using the worst unique remote-row count.
Unlike a rectangular partition this accounts for field-line interpolation.
It is deterministic, requires no optional partitioner, and preserves balance.
"""
    n = len(coordinates)
    if parts < 1 or parts & (parts - 1) or parts > n:
        raise ValueError("RZ partitions must be a power of two, not exceeding the row count")
    groups = [np.arange(n, dtype=np.int32)]
    while len(groups) < parts:
        children = []
        for ids in groups:
            candidates = []
            for axis in range(2):
                ordered = ids[np.argsort(coordinates[ids, axis], kind="stable")]
                a, b = np.array_split(ordered, 2)
                ab, ba = graph[a][:, b], graph[b][:, a]
                cost = (max(np.unique(ab.indices).size / len(a), np.unique(ba.indices).size / len(b)),
                        ab.nnz + ba.nnz)
                candidates.append((cost, a, b))
            _, a, b = min(candidates, key=lambda item: item[0])
            children.extend((np.sort(a), np.sort(b)))
        groups = children
    return tuple(groups)


@dataclass(frozen=True)
class HaloRound:
    """One edge-colored round of pairwise RZ boundary ppermute transfers."""

    pairs: tuple
    send: np.ndarray
    receive: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True)
class RZRows:
    """Equal-capacity owned/ghost rows and pairwise boundary-only transfers."""
    owned_ids: np.ndarray
    owned_valid: np.ndarray
    extended_ids: np.ndarray
    extended_valid: np.ndarray
    rounds: tuple
    n_global: int

    @property
    def parts(self):
        return self.owned_ids.shape[0]

    @property
    def width(self):
        return self.owned_ids.shape[1]

    @property
    def extended_width(self):
        return self.extended_ids.shape[1]

    @classmethod
    def build(cls, groups, required, n_global, *, bucket_by_capacity=True):
        parts = len(groups)
        width = max(map(len, groups))
        owner = np.empty(n_global, np.int32)
        position = np.empty(n_global, np.int32)
        for rank, ids in enumerate(groups):
            owner[ids], position[ids] = rank, np.arange(len(ids))
        ghosts = [np.setdiff1d(np.unique(ids), groups[r]) for r, ids in enumerate(required)]
        extended_width = width + max(map(len, ghosts), default=0)
        owned = np.zeros((parts, width), np.int32)
        own_valid = np.zeros_like(owned, dtype=bool)
        extended = np.zeros((parts, extended_width), np.int32)
        ext_valid = np.zeros_like(extended, dtype=bool)
        requests = {}
        for rank, ids in enumerate(groups):
            owned[rank, :len(ids)] = ids
            own_valid[rank, :len(ids)] = True
            extended[rank, :width] = owned[rank]
            ext_valid[rank, :width] = own_valid[rank]
            extended[rank, width:width + len(ghosts[rank])] = ghosts[rank]
            ext_valid[rank, width:width + len(ghosts[rank])] = True
            for peer in np.unique(owner[ghosts[rank]]):
                selected = np.flatnonzero(owner[ghosts[rank]] == peer)
                requests[(int(peer), rank)] = (position[ghosts[rank][selected]], width + selected)
        # Bucket edge sizes before coloring. Empty/nonparticipating ranks do
        # not appear in ppermute's pairs, rather than transmitting zero masks.
        buckets = {}
        edges = sorted({tuple(sorted(edge)) for edge in requests})
        for a, b in edges:
            count = max(len(requests.get((a, b), ((), ()))[0]),
                        len(requests.get((b, a), ((), ()))[0]))
            capacity = 1 << (count - 1).bit_length()
            colors = buckets.setdefault(capacity if bucket_by_capacity else 0, [])
            for color in colors:
                if all(a not in edge and b not in edge for edge in color):
                    color.append((a, b))
                    break
            else:
                colors.append([(a, b)])
        rounds = []
        for bucket_capacity, colors in sorted(buckets.items()):
            for color in colors:
                capacity = bucket_capacity
                if not capacity:
                    # Scalar field vectors favor fewer latency-bearing rounds
                    # over tight byte buckets. Kinetic halos keep byte buckets.
                    count = max(len(requests.get(edge, ((), ()))[0])
                                for a, b in color for edge in ((a, b), (b, a)))
                    capacity = 1 << (count - 1).bit_length()
                send = np.zeros((parts, capacity), np.int32)
                receive = np.zeros_like(send)
                valid = np.zeros_like(send, dtype=bool)
                pairs = []
                for a, b in color:
                    for src, dst in ((a, b), (b, a)):
                        if (src, dst) not in requests:
                            continue
                        indices, slots = requests[(src, dst)]
                        send[src, :len(indices)] = indices
                        receive[dst, :len(slots)] = slots
                        valid[dst, :len(slots)] = True
                        pairs.append((src, dst))
                rounds.append(HaloRound(tuple(pairs), send, receive, valid))
        return cls(owned, own_valid, extended, ext_valid, tuple(rounds), n_global)

    def rank_array(self, values):
        import jax
        import jax.numpy as jnp

        rank = jax.lax.axis_index("rz")
        return jnp.asarray(values)[rank]

    def take(self, values, *, axis=0, extended=False):
        import jax.numpy as jnp

        ids = self.rank_array(self.extended_ids if extended else self.owned_ids)
        return jnp.take(values, ids, axis=axis)

    def mask(self, values, *, axis=0, extended=False):
        import jax.numpy as jnp

        valid = self.rank_array(self.extended_valid if extended else self.owned_valid)
        shape = [1] * values.ndim
        shape[axis] = len(valid)
        return jnp.where(valid.reshape(shape), values, 0)

    def exchange(self, values, *, axis, include_owned=True):
        """Populate owned + unique ghost rows without gathering an RZ domain."""
        import jax
        import jax.numpy as jnp

        x = jnp.moveaxis(values, axis, 0)
        x = self.mask(x)
        capacity = self.extended_width if include_owned else self.extended_width - self.width
        out = jnp.zeros((capacity, *x.shape[1:]), x.dtype)
        if include_owned:
            out = out.at[:self.width].set(x)
        for transfer in self.rounds:
            send = x[self.rank_array(transfer.send)]
            received = jax.lax.ppermute(send, "rz", transfer.pairs)
            valid = self.rank_array(transfer.valid).reshape((-1,) + (1,) * (x.ndim - 1))
            # Each real destination occurs once. Padded slots add exact zero
            # to row zero and do not overwrite its owned value.
            slots = self.rank_array(transfer.receive)
            if not include_owned:
                slots = jnp.maximum(0, slots - self.width)
            out = out.at[slots].add(jnp.where(valid, received, 0))
        return jnp.moveaxis(out, 0, axis)

    def statistics(self):
        own = self.owned_valid.sum(axis=1)
        ghost = self.extended_valid.sum(axis=1) - own
        ratio = np.divide(ghost, own, out=np.zeros_like(ghost, dtype=float), where=own > 0)
        return {"parts": self.parts, "owned_min": int(own.min()), "owned_max": int(own.max()),
                "ghost_mean_ratio": float(np.mean(ratio)), "ghost_max_ratio": float(np.max(ratio)),
                "rounds": len(self.rounds), "owned_capacity": self.width,
                "extended_capacity": self.extended_width}


def dependency_graph(neighbors, maps, n):
    """Assemble the binary CSR stencil + field-line map adjacency graph over ``n`` rows."""
    rows, cols = [], []
    for ids in neighbors.values():
        rows.append(np.arange(n))
        cols.append(np.asarray(ids))
    for matrix in maps.values():
        rows.append(np.repeat(np.arange(n), np.diff(matrix.indptr)))
        cols.append(matrix.indices)
    graph = sparse.csr_matrix((np.ones(sum(map(len, rows)), dtype=np.int8),
                               (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    graph.data[:] = 1
    return graph


def rows_for_graph(groups, graph, *, depth=1):
    """Expand owned RZ partitions by ``depth`` graph hops and build an ``RZRows`` schedule."""
    required = []
    for ids in groups:
        needed = ids
        for _ in range(depth):
            needed = np.union1d(needed, graph[needed].indices)
        required.append(needed)
    return RZRows.build(groups, required, graph.shape[0])
