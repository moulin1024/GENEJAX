"""Device-resident field solves: one GPU per owned phi block, never split RZ."""
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from genejax.backend.jax.compat import shard_map
from genejax.field_solver.inputs import MaxwellFieldInputs, OhmInputs
from genejax.field_solver.stage import FieldInitialGuess
from genejax.model.policies import FieldDispatchPolicy


class PhiFieldOwner:
    """Solve local phi planes on one owner, or redundantly on every replica.

    Inputs are already velocity/species-reduced, field-sized arrays. Owner
    modes broadcast fields within each phi group; redundant mode solves on
    every replica without field-result communication. No host staging or
    global phi gather is needed. Every spatial system stays on one GPU.
    """

    def __init__(self, model, resources, layout, *, dispatch_policy: FieldDispatchPolicy | None = None,
                 split_planes: bool | None = None):
        resolved = FieldDispatchPolicy.from_env() if dispatch_policy is None else dispatch_policy
        self.model, self.resources, self.layout = model, resources, layout
        self.owner_placement = resolved.owner_placement
        self.split_planes = bool(resolved.split_field_planes) if split_planes is None else bool(split_planes)
        self.axes = tuple(name for name in ("species", "mu", "vp") if name in layout.mesh.shape)
        self._team_size = 1
        for axis in self.axes:
            self._team_size *= int(layout.mesh.shape[axis])
        fields = P("phi")
        self.maxwell = self._lift(self._maxwell, (fields,) * 6, (fields, fields, fields, P()))
        self.ohm = self._lift(self._ohm, (fields,) * 3, (fields, P()))
        # Expose the exact owner predicate for placement validation. This is
        # a tiny mesh-sized array, not a field or distribution gather.
        flag_axes = (("phi", "vp", "mu", "species") if "vp" in layout.mesh.shape
                     else ("phi", "mu" if "mu" in layout.mesh.shape else None, "species"))
        self.owner_flags = self._lift(
            lambda: self._is_owner().astype(jnp.int32).reshape((1,) * len(flag_axes)), (), P(*flag_axes))

    def _lift(self, fn, inputs, outputs):
        return jax.jit(shard_map(fn, mesh=self.layout.mesh, in_specs=inputs,
                                out_specs=outputs, check_rep=False))

    def _is_owner(self):
        if self.owner_placement == "redundant":
            return jnp.asarray(True)
        owner = jnp.asarray(True)
        for axis in self.axes:
            target = 0
            if axis == "mu" and self.owner_placement == "mu_round_robin":
                # Species remains zero. With four adjacent phi ranks/node,
                # mu=4 spreads their field solves over four hosts instead of
                # concentrating all four on the mu=0 host. Inputs/outputs are
                # already mu-replicated; no new collective or buffer is needed.
                target = jax.lax.axis_index("phi") % self.layout.mesh.shape["mu"]
            owner = owner & (jax.lax.axis_index(axis) == target)
        return owner

    def _broadcast(self, result):
        return jax.tree_util.tree_map(lambda x: jax.lax.psum(x, self.axes), result)

    def _global_diagnostic_max(self, diagnostics):
        # Reuse the moment/broadcast groups and then the phi groups. Preserve
        # the maximum over every replica without a full-mesh communicator.
        grouped = jax.lax.pmax(diagnostics, self.axes)
        # GPU AllReduceFolder otherwise combines adjacent reductions into
        # the full mesh again. This is a compiler boundary, not a host sync.
        grouped = jax.lax.optimization_barrier(grouped)
        return jax.lax.pmax(grouped, "phi")

    @staticmethod
    def _diagnostic(diag):
        return jnp.stack((diag.max_residual_norm, diag.max_relative_residual,
                          jnp.asarray(diag.iterations, dtype=jnp.float64)))

    def _team_rank(self):
        rank = jnp.asarray(0, dtype=jnp.int32)
        for axis in self.axes:
            rank = rank * int(self.layout.mesh.shape[axis]) + jax.lax.axis_index(axis)
        return rank

    def _can_split(self, n_phi_local: int) -> bool:
        return (
            self.split_planes
            and self.owner_placement != "redundant"
            and self._team_size > 1
            and n_phi_local >= self._team_size
            and n_phi_local % self._team_size == 0
        )

    def _maxwell(self, co_qn, b_qn, b_amp, b_bpar, guess_phi, guess_apar):
        def solve_slice(co, qn, amp, bp, gp, ga):
            result = self.resources.field_solver(
                MaxwellFieldInputs(co, qn, amp, bp),
                self.model.field_static, self.model.field_caches,
                initial_guess=FieldInitialGuess(phi=gp, apar=ga))
            diagnostics = jnp.stack((self._diagnostic(result.diagnostics.quasineutrality),
                                     self._diagnostic(result.diagnostics.ampere)))
            return result.phi, result.apar, result.bpar, diagnostics
        if self._can_split(co_qn.shape[0]):
            # Partition owned phi planes evenly across all species/velocity
            # replicas so every GPU in the phi team solves in parallel.
            chunk = co_qn.shape[0] // self._team_size
            start = self._team_rank() * chunk

            def sl(x):
                return jax.lax.dynamic_slice_in_dim(x, start, chunk, axis=0)

            phi_c, apar_c, bpar_c, diag_c = solve_slice(
                sl(co_qn), sl(b_qn), sl(b_amp), sl(b_bpar), sl(guess_phi), sl(guess_apar)
            )

            def gather(x):
                return jax.lax.all_gather(x, self.axes, axis=0, tiled=True)

            return (gather(phi_c), gather(apar_c), gather(bpar_c),
                    self._global_diagnostic_max(diag_c))
        def solve():
            return solve_slice(co_qn, b_qn, b_amp, b_bpar, guess_phi, guess_apar)
        def idle():
            return (jnp.zeros_like(co_qn), jnp.zeros_like(co_qn), jnp.zeros_like(co_qn),
                    jnp.zeros((2, 3), dtype=jnp.float64))
        if self.owner_placement == "redundant":
            # The source moments and guesses are already replicated across
            # mu/species. Solve locally without an owner conditional or field
            # broadcast. Only six scalar diagnostics are globally reduced.
            phi, apar, bpar, diagnostics = solve()
            return phi, apar, bpar, self._global_diagnostic_max(diagnostics)
        phi, apar, bpar, diagnostics = self._broadcast(jax.lax.cond(self._is_owner(), solve, idle))
        return phi, apar, bpar, jax.lax.pmax(diagnostics, "phi")

    def _ohm(self, lam, source, guess):
        def solve_slice(l_s, src_s, g_s):
            epar, diagnostics = self.resources.ohm_solver(OhmInputs(l_s, src_s), initial_guess=g_s)
            return epar, self._diagnostic(diagnostics)
        if self._can_split(lam.shape[0]):
            chunk = lam.shape[0] // self._team_size
            start = self._team_rank() * chunk

            def sl(x):
                return jax.lax.dynamic_slice_in_dim(x, start, chunk, axis=0)

            epar_c, diag_c = solve_slice(sl(lam), sl(source), sl(guess))
            epar = jax.lax.all_gather(epar_c, self.axes, axis=0, tiled=True)
            return epar, self._global_diagnostic_max(diag_c)
        def solve():
            return solve_slice(lam, source, guess)
        def idle():
            return jnp.zeros_like(lam), jnp.zeros(3, dtype=jnp.float64)
        if self.owner_placement == "redundant":
            epar, diagnostics = solve()
            return epar, self._global_diagnostic_max(diagnostics)
        epar, diagnostics = self._broadcast(jax.lax.cond(self._is_owner(), solve, idle))
        return epar, jax.lax.pmax(diagnostics, "phi")
