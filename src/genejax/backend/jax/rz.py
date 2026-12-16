"""Kinetic RZ ownership and the independent field-plane ownership contract."""
import weakref
from dataclasses import dataclass

import jax
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from scipy import sparse

from genejax.backend.jax.phi_species import PhiSpeciesSharding, _resolve_backend_layout
from genejax.sharding.rz_partition import balanced_graph_partition, dependency_graph, rows_for_graph

_PLANS = {}


def balanced_csr_tables(matrices):
    """Equal nnz capacities without a pathological long zero-filled last row.

    Padding is distributed evenly over rows and inserted before real entries,
    preserving sorted column indices and all nonzero coefficients.
    """
    parts, width = len(matrices), matrices[0].shape[0]
    nnz = max(m.nnz for m in matrices)
    data = np.zeros((parts, nnz), np.float64)
    indices = np.zeros((parts, nnz), np.int32)
    indptr = np.zeros((parts, width + 1), np.int32)
    for rank, matrix in enumerate(matrices):
        quotient, remainder = divmod(nnz - matrix.nnz, width)
        padding = np.full(width, quotient, np.int32)
        padding[:remainder] += 1
        cumulative = np.concatenate(([0], np.cumsum(padding)))
        indptr[rank] = matrix.indptr + cumulative
        slots = np.arange(matrix.nnz) + np.repeat(cumulative[1:], np.diff(matrix.indptr))
        data[rank, slots] = matrix.data
        indices[rank, slots] = matrix.indices
    return dict(csr_data=data, csr_indices=indices, csr_indptr=indptr)


class RZModelPlan:
    """Static graph-partitioned RZ ownership, 1-ring distribution halos, and 2-ring field halos."""

    def __init__(self, model, parts):
        arrays = model.kinetic_static_arrays["static"]["static_arrays"]
        n = int(model.mesh["n_mesh"])
        maps = {}
        for name, m in arrays["maps"].items():
            if "csr_data" in m:
                maps[name] = sparse.csr_matrix((np.asarray(m["csr_data"]), np.asarray(m["csr_indices"]),
                                                np.asarray(m["csr_indptr"])), shape=(n, n), copy=True)
            else:
                idx, data = np.asarray(m["indices"]), np.asarray(m["data"])
                maps[name] = sparse.csr_matrix((data.ravel(), (np.repeat(np.arange(n), idx.shape[1]), idx.ravel())), shape=(n, n))
            maps[name].eliminate_zeros()
        neighbors = {key: np.asarray(value) for key, value in arrays["neighbor"].items()}
        graph = dependency_graph(neighbors, maps, n)
        finest = model.field_static.field_solver_arrays["levels"][0]
        coords = np.stack((np.asarray(finest["cart_i"]), np.asarray(finest["cart_j"])), axis=1)
        self.groups = balanced_graph_partition(coords, graph, parts)
        self.distribution = rows_for_graph(self.groups, graph)
        # Nonlinear polarization differentiates h2, itself built from field
        # derivatives. Field halos therefore include a second dependency ring.
        self.fields = rows_for_graph(self.groups, graph, depth=2)
        self.n_global = n
        self.packed_size = self.distribution.width * parts
        packed_positions = np.empty(n, np.int32)
        for rank, ids in enumerate(self.groups):
            packed_positions[ids] = rank * self.distribution.width + np.arange(len(ids))
        self.global_to_packed = packed_positions
        reverse = []
        for rank in range(parts):
            table = np.full(n, -1, np.int32)
            valid = self.fields.extended_valid[rank]
            table[self.fields.extended_ids[rank, valid]] = np.flatnonzero(valid)
            reverse.append(table)
        reverse = np.asarray(reverse)
        self.f_to_field = np.maximum(0, np.take_along_axis(reverse, self.distribution.extended_ids, axis=1))
        self.neighbors = {}
        field_ids = self.fields.extended_ids
        for key, values in neighbors.items():
            global_neighbors = values[field_ids]
            local = np.take_along_axis(reverse, global_neighbors, axis=1)
            self.neighbors[key] = np.where(local >= 0, local, np.arange(self.fields.extended_width)[None])
        self.maps = {}
        width = self.fields.extended_width
        for name, matrix in maps.items():
            local_matrices = []
            max_row = int(np.diff(matrix.indptr).max(initial=0))
            indices = np.zeros((parts, width, max_row), np.int32)
            weights = np.zeros(indices.shape, np.float64)
            for rank in range(parts):
                rows, cols, data = [], [], []
                for local_row in np.flatnonzero(self.fields.extended_valid[rank]):
                    row = field_ids[rank, local_row]
                    begin, end = matrix.indptr[row:row + 2]
                    target = reverse[rank, matrix.indices[begin:end]]
                    good = target >= 0
                    target, values = target[good], matrix.data[begin:end][good]
                    indices[rank, local_row, :len(target)] = target
                    weights[rank, local_row, :len(target)] = values
                    rows.extend([local_row] * len(target))
                    cols.extend(target)
                    data.extend(values)
                local_matrices.append(sparse.csr_matrix((data, (rows, cols)), shape=(width, width)))
            self.maps[name] = dict(indices=indices, data=weights, **balanced_csr_tables(local_matrices))

    def spatial_arrays(self, arrays, *, extended=False):
        rows = self.fields if extended else self.distribution
        def take(value):
            if isinstance(value, dict):
                return {key: take(item) for key, item in value.items()}
            if hasattr(value, "shape") and value.ndim and value.shape[0] == self.n_global:
                return rows.take(value, extended=extended)
            return value
        result = {key: take(value) for key, value in arrays.items() if key not in ("neighbor", "maps")}
        if "neighbor" in arrays:
            if not extended:
                raise ValueError("neighbor stencils require extended RZ geometry")
            result["neighbor"] = {key: rows.rank_array(value) for key, value in self.neighbors.items()}
        if "maps" in arrays:
            result["maps"] = {name: {key: rows.rank_array(value) for key, value in m.items()}
                              for name, m in self.maps.items()}
        return result

    def pack(self, value, axis):
        ids = self.distribution.owned_ids.ravel()
        valid = self.distribution.owned_valid.ravel()
        shape = [1] * value.ndim
        shape[axis] = len(ids)
        return np.take(value, ids, axis=axis) * valid.reshape(shape)


def model_plan(model, parts):
    """Return a weakref-cached ``RZModelPlan`` for ``(model, parts)``."""
    key = (id(model), parts)
    cached = _PLANS.get(key)
    if cached is not None and cached[0]() is model:
        return cached[1]
    plan = RZModelPlan(model, parts)
    _PLANS[key] = (weakref.ref(model, lambda _: _PLANS.pop(key, None)), plan)
    return plan


@dataclass(frozen=True)
class RZSharding(PhiSpeciesSharding):
    """Spatial RZ-partitioned JAX mesh pairing packed kinetic ownership with unique field planes."""

    rz_plan: RZModelPlan

    @classmethod
    def from_request(cls, request, model):
        if request.vp_partitions != 1:
            raise ValueError("initial RZ runtime keeps VP local; use vp_partitions=1")
        phi, rz, mu, sp = request.phi_partitions, request.rz_partitions, request.mu_partitions, request.species_partitions
        if int(model.mesh["n_phi"]) % (phi * mu * sp):
            raise ValueError("RZ field plane ownership requires phi*mu*species to divide n_phi")
        if int(model.velocity_grid.mu.size) % mu or len(model.species) % sp:
            raise ValueError("velocity/species partitions must divide their global counts")
        count = phi * rz * mu * sp
        devices = sorted(jax.devices(), key=lambda d: (d.process_index, d.id))
        if len(devices) < count or (jax.process_count() > 1 and len(devices) != count):
            raise ValueError(f"RZ layout requires {count} devices, JAX exposes {len(devices)}")
        # Adjacent phi ranks on-node initially; RZ neighbor scheduling is
        # independent of placement and can later use a 2-phi x 2-RZ tile.
        grid = np.asarray(devices[:count]).reshape(sp, mu, rz, phi).transpose(3, 2, 1, 0)
        resolved_layout = _resolve_backend_layout(
            phi_parts=phi,
            species_parts=sp,
            rz_parts=rz,
            mu_parts=mu,
            n_phi=int(model.mesh["n_phi"]),
            species_count=len(model.species),
            n_mesh=int(model.mesh["n_mesh"]),
            n_vp=int(model.velocity_grid.vp.size),
            n_mu=int(model.velocity_grid.mu.size),
        )
        return cls(
            Mesh(grid, ("phi", "rz", "mu", "species")),
            model_plan(model, rz),
            sharding_layout=resolved_layout,
        )

    @property
    def distribution_spec(self):
        return P("phi", "species", "rz", None, "mu")

    @property
    def field_spec(self):
        return P("phi", "rz")

    @property
    def fields(self):
        return NamedSharding(self.mesh, self.field_spec)

    @property
    def unique_field_spec(self):
        return P(("phi", "mu", "species"), "rz")
