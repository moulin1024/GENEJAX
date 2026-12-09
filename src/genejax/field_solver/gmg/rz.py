"""Explicit RZ-local GMG/BiCGSTAB, with sparse transfers and coarse owners.

All iterative vectors have owned-row capacity, never global RZ capacity.
Only the host setup sees global connectivity. Fine-grid dot products reduce
over the RZ team; independent plane/velocity lanes never share a Krylov norm.
"""
import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse

from genejax.field_solver.gmg.krylov import bicgstab_batched
from genejax.field_solver.gmg.smoother import resolve_smoother_unroll
from genejax.field_solver.operators import is_base_lambda_operator
from genejax.sharding.rz_partition import RZRows, balanced_graph_partition


class DistributedMap:
    """Sparse row-owned matrix, including changes in active RZ owner count."""
    def __init__(self, matrix, source_groups, target_groups):
        matrix = matrix.tocsr()
        parts = len(source_groups)
        required = [np.unique(matrix[ids].indices) for ids in target_groups]
        self.halo = RZRows.build(source_groups, required, matrix.shape[1], bucket_by_capacity=False)
        self.width = max(map(len, target_groups))
        max_nnz = max(1, int(np.diff(matrix.indptr).max(initial=0)))
        indices = np.zeros((parts, self.width, max_nnz), np.int32)
        weights = np.zeros(indices.shape, np.float64)
        for rank, ids in enumerate(target_groups):
            reverse = {int(g): i for i, g in enumerate(self.halo.extended_ids[rank])
                       if self.halo.extended_valid[rank, i]}
            local = matrix[ids]
            for row in range(len(ids)):
                begin, end = local.indptr[row:row + 2]
                count = end - begin
                indices[rank, row, :count] = [reverse[int(g)] for g in local.indices[begin:end]]
                weights[rank, row, :count] = local.data[begin:end]
        self.indices, self.weights = indices, weights

    def __call__(self, values):
        ext = self.halo.exchange(values, axis=1)
        indices = self.halo.rank_array(self.indices)
        weights = self.halo.rank_array(self.weights).astype(values.dtype)
        return jnp.sum(ext[:, indices] * weights[None], axis=-1)


def hierarchy_transfers(fine, coarse):
    """Exactly the existing inner restriction and boundary-projected prolongation."""
    nf, nc = int(fine["n_points"]), int(coarse["n_points"])
    fi, ci = np.asarray(fine["inner0"]), np.asarray(coarse["inner0"])
    if "restriction_inner" in fine:
        r = fine["restriction_inner"]
        rows, cols, data = ci[np.asarray(r["row_ids"])], fi[np.asarray(r["indices"])], np.asarray(r["values"])
    else:
        rows = ci[np.asarray(fine["inner_restriction_coarse0"])]
        cols = fi[np.asarray(fine["inner_restriction_fine0"])]
        data = np.asarray(fine["inner_restriction_weights"])
    restriction = sparse.csr_matrix((data, (rows, cols)), shape=(nc, nf))
    if "prolongation" in fine:
        p = fine["prolongation"]
        prolongation = sparse.csr_matrix((np.asarray(p["values"]), np.asarray(p["indices"]),
                                         np.asarray(p["indptr"])), shape=(nf, nc))
    else:
        prolongation = sparse.csr_matrix((np.ones(nf), (np.arange(nf), np.asarray(fine["fine_to_coarse"]))), shape=(nf, nc))
    projection = sparse.eye(nf, format="lil")
    for i, row in enumerate(np.asarray(fine["boundary0"])):
        projection.rows[row], projection.data[row] = [], []
        if int(fine["boundary_types"][i]) == 2:
            a, b = int(fine["boundary_upstream0"][i]), int(fine["boundary_upstream1"][i])
            if bool(fine["boundary_has_upstream1"][i]):
                projection[row, a] += .5
                projection[row, b] += .5
            else:
                projection[row, a] = 1.
    return restriction, (projection.tocsr() @ prolongation).tocsr()


class DistributedLevel:
    def __init__(self, level, groups, *, ghost_targets=None):
        n = int(level["n_points"])
        self.groups = groups
        self.active = sum(bool(len(g)) for g in groups)
        inner = np.asarray(level["inner0"])
        row_to_inner = np.zeros(n, np.int32)
        row_to_inner[inner] = np.arange(len(inner))
        mask = np.zeros(n, bool)
        mask[inner] = True
        cols = np.repeat(np.arange(n)[:, None], 5, axis=1)
        cols[inner] = np.asarray(level["fes"]) - 1
        if ghost_targets is not None:
            remap = np.arange(n)
            remap[np.asarray(level["ghost0"])] = ghost_targets
            cols = remap[cols]
        required = [np.unique(cols[ids]) for ids in groups]
        self.rows = RZRows.build(groups, required, n, bucket_by_capacity=False)
        self.inner = mask[self.rows.owned_ids] & self.rows.owned_valid
        self.inner_index = row_to_inner[self.rows.owned_ids]
        local_cols = np.zeros((*self.rows.owned_ids.shape, 5), np.int32)
        for rank, ids in enumerate(groups):
            reverse = {int(g): i for i, g in enumerate(self.rows.extended_ids[rank])
                       if self.rows.extended_valid[rank, i]}
            for i, gid in enumerate(ids):
                local_cols[rank, i] = [reverse[int(g)] for g in cols[gid]]
        self.cols = local_cols

    def coefficients(self, coeffs):
        index = self.rows.rank_array(self.inner_index)
        if is_base_lambda_operator(coeffs):
            # Keep the cached base and dynamic lambda separate, as in the
            # native Ohm operator. In particular, cast them independently for
            # the fp32 smoother; do not form a global batch of dense stencils.
            base, lam = coeffs["coeffs_base"], coeffs["lambda"]
            if base.shape[-2] == 0:
                return {"coeffs_base": jnp.zeros((*base.shape[:-2], self.rows.width, 5), base.dtype),
                        "lambda": jnp.zeros((*lam.shape[:-1], self.rows.width), lam.dtype)}
            return {"coeffs_base": jnp.take(base, index, axis=-2), "lambda": jnp.take(lam, index, axis=-1)}
        values = coeffs
        if values.shape[1] == 0:
            return jnp.zeros((values.shape[0], self.rows.width, 5), values.dtype)
        return values[:, index]

    def matvec(self, coeffs, values, *, inner_only=False):
        ext = self.rows.exchange(values, axis=1)
        def work():
            stencil = ext[:, self.rows.rank_array(self.cols)]
            if is_base_lambda_operator(coeffs):
                result = jnp.sum(coeffs["coeffs_base"] * stencil, axis=-1) + coeffs["lambda"] * stencil[..., 4]
            else:
                result = jnp.sum(coeffs * stencil, axis=-1)
            mask = self.rows.rank_array(self.inner)[None]
            return self.rows.mask(jnp.where(mask, result, 0 if inner_only else values), axis=1)
        # Coarse nonowners neither exchange edges nor evaluate stencil work.
        return jax.lax.cond(jax.lax.axis_index("rz") < self.active, work, lambda: jnp.zeros_like(values))

    def smooth(self, coeffs, rhs, diag, values, sweeps, *, finest, unroll=None):
        # Match the existing weighted-Jacobi arithmetic (fp32 smoother),
        # including the distinct finest-level boundary/ghost update.
        mask = self.rows.rank_array(self.inner)[None]
        valid = self.rows.rank_array(self.rows.owned_valid)[None]
        def boundary(x):
            if finest:
                return jnp.where(mask, x, jnp.where(valid, rhs, 0))
            correction = (2. / 3.) * (rhs.astype(jnp.float32) - x.astype(jnp.float32)) / diag.astype(jnp.float32)
            return jnp.where(mask, x, jnp.where(valid, x + correction.astype(x.dtype), 0))
        def body(_, x):
            ax = self.matvec(jax.tree.map(lambda c: c.astype(jnp.float32), coeffs), x.astype(jnp.float32))
            correction = (2. / 3.) * (rhs.astype(jnp.float32) - ax) / diag.astype(jnp.float32)
            return boundary(jnp.where(mask, x + correction.astype(x.dtype), x))
        return jax.lax.fori_loop(0, sweeps, body, boundary(values), unroll=resolve_smoother_unroll(unroll))


class DistributedGMG:
    """Same equations and stopping tolerances as native GMG; RZ-local vectors."""
    def __init__(self, static, fine_groups, *, minimum_coarse_rows=2048):
        self.static = static
        levels = static.field_solver_arrays["gmg_hierarchy"]
        parts = len(fine_groups)
        groups = [fine_groups]
        active = parts
        for level in levels[1:]:
            n = int(level["n_points"])
            while active > 1 and n // active < minimum_coarse_rows:
                active //= 2
            coords = np.stack((np.asarray(level["cart_i"]), np.asarray(level["cart_j"])), axis=1)
            interior = np.asarray(level["inner0"])
            fes = np.asarray(level["fes"]) - 1
            graph = sparse.csr_matrix((np.ones(fes.size), (np.repeat(interior, 5), fes.ravel())), shape=(n, n))
            owned = balanced_graph_partition(coords, graph, active)
            groups.append((*owned, *(np.empty(0, np.int32) for _ in range(parts - active))))
        self.levels = tuple(DistributedLevel(level, owned) for level, owned in zip(levels, groups, strict=True))
        arrays = static.field_solver_arrays
        targets = np.asarray(arrays["indices"])[np.asarray(arrays["ghost_positions"])]
        self.finest = DistributedLevel(levels[0], groups[0], ghost_targets=targets)
        fill = sparse.eye(int(levels[0]["n_points"]), format="lil")
        for row, target in zip(np.asarray(levels[0]["ghost0"]), targets, strict=True):
            fill.rows[row], fill.data[row] = [int(target)], [1.]
        self.fill_ghosts = DistributedMap(fill.tocsr(), groups[0], groups[0])
        restrictions, prolongations = [], []
        for index in range(len(levels) - 1):
            r, p = hierarchy_transfers(levels[index], levels[index + 1])
            restrictions.append(DistributedMap(r, groups[index], groups[index + 1]))
            prolongations.append(DistributedMap(p, groups[index + 1], groups[index]))
        self.restrictions, self.prolongations = tuple(restrictions), tuple(prolongations)

    def solve(self, batch, guess, policy, *, per_equation_diagnostics=False):
        fine = self.finest
        rows = fine.rows
        inner = rows.rank_array(fine.inner)[None]
        rhs = rows.take(batch["rhs"], axis=1)
        rhs = rows.mask(rhs, axis=1)
        coefficients = fine.coefficients(batch["coeffs"])
        boundary = jnp.where(inner, 0., rhs)
        # Physical ghosts come from their original target, not an RZ cut.
        boundary = self.fill_ghosts(boundary)
        effective_rhs = jnp.where(inner, rhs - fine.matvec(coefficients, boundary, inner_only=True), 0.)
        x0 = jnp.where(inner, guess, 0.)
        level_data = []
        dtype = jnp.float32 if policy.preconditioner_precision == "fp32" else jnp.float64
        for level, entry in zip(self.levels, batch["level_operators"], strict=True):
            source = entry.get("coeffs", entry)
            coeff = jax.tree.map(lambda c: c.astype(dtype), level.coefficients(source))
            diag = level.rows.take(entry["diag"], axis=1).astype(dtype)
            diag = jnp.where(jnp.abs(diag) > 1.e-300, diag, 1.)
            level_data.append((coeff, diag))
        arrays = self.static.field_solver_arrays
        pre = int(arrays["gmg_presweeps"] if policy.presweeps is None else policy.presweeps)
        post = int(arrays["gmg_postsweeps"] if policy.postsweeps is None else policy.postsweeps)
        coarse = int(arrays["gmg_coarsest_sweeps"] if policy.coarsest_sweeps is None else policy.coarsest_sweeps)
        def vcycle(index, b):
            level = self.levels[index]
            c, diagonal = level_data[index]
            x = jnp.zeros_like(b)
            last = index == len(self.levels) - 1
            x = level.smooth(c, b, diagonal, x, coarse if last else pre, finest=index == 0,
                             unroll=getattr(policy, "smoother_unroll", None))
            if last:
                return x
            residual = b - level.matvec(c, x)
            correction = vcycle(index + 1, self.restrictions[index](residual))
            x = x + self.prolongations[index](correction)
            return level.smooth(c, b, diagonal, x, post, finest=index == 0,
                                unroll=getattr(policy, "smoother_unroll", None))
        def preconditioner(x):
            full_rhs = self.fill_ghosts(x)
            return jnp.where(inner, vcycle(0, full_rhs.astype(dtype)).astype(x.dtype), 0.)
        def dot(a, b):
            local = jnp.sum(jnp.conj(a) * b, axis=1)
            return jax.lax.psum(local, "rz")
        def matvec(x):
            return fine.matvec(coefficients, x, inner_only=True)
        solution, iterations = bicgstab_batched(matvec, effective_rhs, x0=x0, tol=policy.tol,
            atol=policy.atol, maxiter=policy.maxiter, preconditioner=preconditioner, dot=dot,
            initialize_collectives=True)
        residual = matvec(solution) - effective_rhs
        residual_norm = jnp.sqrt(jnp.maximum(jnp.real(dot(residual, residual)), 0.))
        rhs_norm = jnp.sqrt(jnp.maximum(jnp.real(dot(effective_rhs, effective_rhs)), 0.))
        solution = self.fill_ghosts(jnp.where(inner, solution, rhs))
        per_equation = jnp.stack((residual_norm,
            residual_norm / jnp.maximum(rhs_norm, 1.e-300), iterations), axis=-1)
        diagnostics = per_equation if per_equation_diagnostics else jnp.max(per_equation, axis=0)
        return solution, diagnostics
