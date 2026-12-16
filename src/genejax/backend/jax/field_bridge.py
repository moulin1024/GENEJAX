"""Concrete JAX electromagnetic field-coupling bridge for lowered stage bundles."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import SingleDeviceSharding

from genejax.field_solver.inputs import MaxwellFieldInputs, OhmInputs
from genejax.field_solver.ohm.builders import ohm_inputs_from_distribution_kernel
from genejax.field_solver.stage import (
    EquationSolveDiagnostics,
    FieldInitialGuess,
    FieldSolveDiagnostics,
)
from genejax.model.policies import ExecutionPolicies
from genejax.state import FieldState


@jax.jit
def unpack_maxwell_diagnostics(ds: Any):
    """Unpack ``(2, 3)`` Maxwell diagnostic arrays into quasineutrality and Ampere tuples."""
    return tuple(tuple(ds[row, col] for col in range(3)) for row in range(2))


@jax.jit
def unpack_ohm_diagnostics(ds: Any):
    """Unpack a 3-element Ohm diagnostic array into ``(residual, rel_residual, iterations)``."""
    return tuple(ds[col] for col in range(3))


class JaxFieldBridge:
    """Unify RZ, phi-owner, multi-process gather, and single-device field solves."""

    def __init__(
        self,
        model: Any,
        *,
        tiles: Any,
        resources: Any,
        layout: Any = None,
        policies: ExecutionPolicies,
        minimum_memory: bool = False,
    ) -> None:
        self.static_model = model
        self.tiles = tiles
        self.resources = resources
        self.layout = tiles.layout if layout is None else layout
        self.policies = policies

        rz_sharded = "rz" in self.layout.mesh.shape
        is_multi_device = not self.layout.is_single_device
        device = self.layout.mesh.devices.flat[0]
        self.owner = SingleDeviceSharding(device)
        self.field_owner = None
        self.phi_field_owner = None
        field_solver_name = model.policies.get("field", {}).get("solver")
        on_gpu = all(d.platform == "gpu" for d in jax.local_devices())
        resolved_dispatch = policies.field_dispatch.resolve_for_runtime(
            on_gpu=on_gpu, field_solver=field_solver_name,
        )
        self.dispatch_policy = resolved_dispatch
        if rz_sharded:
            from genejax.backend.jax.hypre import HypreRZFieldOwner

            self.phi_field_owner = HypreRZFieldOwner(
                model, self.layout, hypre_policy=policies.hypre,
            )
        elif is_multi_device and resolved_dispatch.field_owners == "phi":
            from genejax.backend.jax.phi_field_owner import PhiFieldOwner

            self.phi_field_owner = PhiFieldOwner(
                model,
                resources,
                self.layout,
                dispatch_policy=resolved_dispatch,
                split_planes=bool(resolved_dispatch.split_field_planes),
            )
        elif is_multi_device and jax.process_count() > 1:
            from genejax.backend.jax.field_owner import FieldOwner

            self.field_owner = FieldOwner(device, dispatch_policy=resolved_dispatch)

        self.batch_field_dispatch = resolved_dispatch.batch_field_dispatch
        self.bpar_only = minimum_memory or rz_sharded or on_gpu or policies.physics.bpar_only
        self._stage_time: float = 0.0
        self._forced_rhs: Any | None = None

    def set_stage_time(self, stage_time: float) -> None:
        self._stage_time = float(stage_time)

    def pop_forced_rhs(self) -> Any:
        rhs = self._forced_rhs
        self._forced_rhs = None
        return rhs

    def _to_owner(self, value: Any) -> Any:
        return None if value is None else jax.device_put(value, self.owner)

    def place_fields(self, fields: FieldState) -> FieldState:
        return replace(
            fields,
            **{
                key: self.layout.place_array(getattr(fields, key), self.layout.fields)
                for key in ("phi", "apar", "bpar", "epar")
                if getattr(fields, key) is not None
            },
        )

    def solve_maxwell(self, distribution: Any, fields: FieldState) -> tuple[FieldState, Any]:
        if self.phi_field_owner is not None:
            phi, apar, bpar, ds = self.phi_field_owner.maxwell(
                *self.tiles.maxwell(distribution),
                fields.phi,
                fields.apar,
            )
            return replace(fields, phi=phi, apar=apar, bpar=bpar), FieldSolveDiagnostics(
                *[EquationSolveDiagnostics(*row) for row in unpack_maxwell_diagnostics(ds)]
            )
        if self.field_owner is not None:
            bridge = self.field_owner
            gathered = bridge.gather_many(
                (
                    *self.tiles.maxwell(distribution),
                    *(getattr(fields, k) for k in ("phi", "apar", "epar")),
                )
            )
            sources, guesses = gathered[:4], gathered[4:]

            def solve():
                result = self.resources.field_solver(
                    MaxwellFieldInputs(*map(self._to_owner, sources)),
                    self.static_model.field_static,
                    self.static_model.field_caches,
                    initial_guess=FieldInitialGuess(*map(self._to_owner, guesses)),
                )
                ds = (result.diagnostics.quasineutrality, result.diagnostics.ampere)
                diagnostics = np.asarray(
                    [[d.max_residual_norm, d.max_relative_residual, d.iterations] for d in ds],
                    dtype=np.float64,
                )
                return result.phi, result.apar, result.bpar, diagnostics

            phi, apar, bpar, ds = bridge.call(
                solve,
                (*[np.zeros_like(sources[0]) for _ in range(3)], np.zeros((2, 3))),
            )
            return self.place_fields(
                replace(fields, phi=phi, apar=apar, bpar=bpar)
            ), FieldSolveDiagnostics(
                *[EquationSolveDiagnostics(row[0], row[1], int(row[2])) for row in ds]
            )
        co_qn, b_qn, b_amps, b_bpar = map(self._to_owner, self.tiles.maxwell(distribution))
        prescribed = self.static_model.prescribed_sources
        if prescribed is not None:
            qn_src, amp_src, bpar_src = prescribed.maxwell(
                jnp.asarray(self._stage_time, dtype=jnp.float64)
            )
            b_qn = b_qn + self._to_owner(qn_src)
            b_amps = b_amps + self._to_owner(amp_src)
            b_bpar = b_bpar + self._to_owner(bpar_src)
        source = MaxwellFieldInputs(co_qn=co_qn, b_qn=b_qn, b_amps_law=b_amps, b_bpar=b_bpar)
        outputs = self.resources.field_solver(
            source,
            self.static_model.field_static,
            self.static_model.field_caches,
            initial_guess=FieldInitialGuess(
                phi=self._to_owner(fields.phi),
                apar=self._to_owner(fields.apar),
                epar=self._to_owner(fields.epar),
            ),
        )
        result = self.place_fields(
            FieldState(phi=outputs.phi, apar=outputs.apar, bpar=outputs.bpar, epar=fields.epar)
        )
        return result, outputs.diagnostics

    def solve_ohm(
        self,
        distribution: Any,
        fields: FieldState,
        log: Any,
        *,
        retain_endpoint_rhs: bool = False,
    ) -> tuple[FieldState, Any, Any | None]:
        prescribed = self.static_model.prescribed_sources
        if prescribed is not None:
            _, _, pre = self.tiles.ohm_cached(distribution, fields.phi, fields.apar, fields.bpar, log)
            t_arr = jnp.asarray(self._stage_time, dtype=jnp.float64)
            forced_pre = pre + self._to_owner(prescribed.kinetic(t_arr))
            lam, b_ohm = ohm_inputs_from_distribution_kernel(
                distribution, forced_pre, self.static_model.ohm_arrays
            )
            b_ohm = b_ohm + self._to_owner(prescribed.ohm(t_arr))
            epar, diag = self.resources.ohm_solver(
                OhmInputs(lambda_ohm=self._to_owner(lam), b_ohm=self._to_owner(b_ohm)),
                initial_guess=self._to_owner(fields.epar),
            )
            fields = self.place_fields(replace(fields, epar=epar))
            forced_rhs = self.tiles.finish_rhs(forced_pre, distribution, fields.epar)
            self._forced_rhs = forced_rhs
            return fields, diag, (forced_rhs if retain_endpoint_rhs else None)
        kernel = self.tiles.ohm_cached if retain_endpoint_rhs else self.tiles.ohm
        values = kernel(distribution, fields.phi, fields.apar, fields.bpar, log)
        if self.phi_field_owner is not None:
            epar, ds = self.phi_field_owner.ohm(*values[:2], fields.epar)
            diag = EquationSolveDiagnostics(*unpack_ohm_diagnostics(ds))
            fields = replace(fields, epar=epar)
        elif self.field_owner is None:
            source = OhmInputs(*map(self._to_owner, values[:2]))
            epar, diag = self.resources.ohm_solver(
                source,
                initial_guess=self._to_owner(fields.epar),
            )
            fields = self.place_fields(replace(fields, epar=epar))
        else:
            bridge = self.field_owner
            gathered = bridge.gather_many((*values[:2], fields.epar))
            sources, guess = gathered[:2], gathered[2]

            def solve():
                e, d = self.resources.ohm_solver(
                    OhmInputs(*map(self._to_owner, sources)),
                    initial_guess=self._to_owner(guess),
                )
                return e, np.asarray(
                    [d.max_residual_norm, d.max_relative_residual, d.iterations],
                    dtype=np.float64,
                )

            epar, ds = bridge.call(solve, (np.zeros_like(guess), np.zeros(3)))
            diag = EquationSolveDiagnostics(ds[0], ds[1], int(ds[2]))
            fields = self.place_fields(replace(fields, epar=epar))
        endpoint_rhs = None
        if retain_endpoint_rhs:
            pre = values[2]
            del values
            endpoint_rhs = self.tiles.finish_rhs(pre, distribution, fields.epar)
        return fields, diag, endpoint_rhs

    def source_bpar(self, distribution: Any, fields: FieldState) -> FieldState:
        if self.static_model.policies["field"]["policy"].bpar_mode == "source":
            bpar = (
                self.tiles.bpar(distribution)
                if self.bpar_only
                else self.tiles.maxwell(distribution)[3]
            )
            return replace(fields, bpar=bpar)
        return fields
