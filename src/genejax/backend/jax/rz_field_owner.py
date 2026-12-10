"""Unique plane owners with distributed RZ solves and field-sized bridges."""
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from genejax.backend.jax.compat import shard_map
from genejax.field_solver.equations import (
    assemble_ampere_request,
    assemble_ohm_request,
    assemble_quasineutrality_request,
)
from genejax.field_solver.gmg.rz import DistributedGMG
from genejax.field_solver.stage.solve import _stack_requests


class RZFieldOwner:
    def __init__(self, model, layout):
        self.model, self.layout = model, layout
        self.policy = model.policies["field"]["policy"]
        if self.policy.bpar_mode not in {"source", "zero"}:
            raise ValueError(f"unsupported RZ Bpar mode: {self.policy.bpar_mode}")
        self.solver = DistributedGMG(model.field_static, layout.rz_plan.groups)
        self.velocity_axes = ("mu", "species")
        self.lanes = layout.mesh.shape["mu"] * layout.mesh.shape["species"]
        f, u = layout.field_spec, layout.unique_field_spec
        self.maxwell = self._lift(self._maxwell, (u,) * 4 + (f,) * 2, (f, f, f, P()))
        self.ohm = self._lift(self._ohm, (u, u, f), (f, P()))

    def _lift(self, fn, inputs, outputs):
        return jax.jit(shard_map(fn, mesh=self.layout.mesh, in_specs=inputs,
                                out_specs=outputs, check_rep=False))

    def _guess(self, value):
        count = value.shape[0] // self.lanes
        lane = jax.lax.axis_index("mu") * self.layout.mesh.shape["species"] + jax.lax.axis_index("species")
        return jax.lax.dynamic_slice_in_dim(value, lane * count, count)

    def _assembly_source(self, value):
        # A field-sized gather ONCE per solve lets the initial implementation
        # reuse exactly the validated equation/coefficient restriction policy.
        # Iterative vectors/matvecs/transfers never gather global RZ arrays.
        packed = jax.lax.all_gather(value, "rz", axis=1, tiled=True)
        return packed[:, jnp.asarray(self.layout.rz_plan.global_to_packed)]

    def _replicate(self, value):
        return jax.lax.all_gather(value, self.velocity_axes, axis=0, tiled=True)

    def _diagnostics(self, value):
        # RZ norms already agree within a solver team. Reduce independent
        # plane lanes only, not the full phase-space communicator.
        return jax.lax.pmax(jax.lax.optimization_barrier(value), ("phi", *self.velocity_axes))

    def _maxwell(self, co, qn, amp, bpar, guess_phi, guess_apar):
        co, qn, amp = map(self._assembly_source, (co, qn, amp))
        static, caches = self.model.field_static, self.model.field_caches
        count = co.shape[0]
        requests = tuple(assemble_quasineutrality_request(co[i], qn[i], static, caches) for i in range(count))
        requests += tuple(assemble_ampere_request(amp[i], static, caches) for i in range(count))
        guess = jnp.concatenate((self._guess(guess_phi), self._guess(guess_apar)))
        result, diagnostic = self.solver.solve(_stack_requests(requests), guess, self.policy,
                                                per_equation_diagnostics=True)
        diagnostic = jnp.stack((jnp.max(diagnostic[:count], axis=0), jnp.max(diagnostic[count:], axis=0)))
        bpar = bpar if self.policy.bpar_mode == "source" else jnp.zeros_like(bpar)
        return (self._replicate(result[:count]), self._replicate(result[count:]),
                self._replicate(bpar), self._diagnostics(diagnostic))

    def _ohm(self, lam, source, guess):
        lam, source = map(self._assembly_source, (lam, source))
        requests = tuple(assemble_ohm_request(lam[i], source[i], self.model.field_static,
                                             self.model.field_caches) for i in range(lam.shape[0]))
        result, diagnostic = self.solver.solve(_stack_requests(requests), self._guess(guess), self.policy)
        return self._replicate(result), self._diagnostics(diagnostic)
