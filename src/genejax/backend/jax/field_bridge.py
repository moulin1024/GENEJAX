"""Concrete JAX electromagnetic field-coupling bridge for lowered stage bundles."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import numpy as np
from jax.sharding import SingleDeviceSharding

from genejax.field_solver.inputs import MaxwellFieldInputs, OhmInputs
from genejax.field_solver.stage import (
    EquationSolveDiagnostics,
    FieldInitialGuess,
    FieldSolveDiagnostics,
)
from genejax.model.policies import ExecutionPolicies
from genejax.state import FieldState


@jax.jit
def unpack_maxwell_diagnostics(ds: Any):
    return tuple(tuple(ds[row, col] for col in range(3)) for row in range(2))


@jax.jit
def unpack_ohm_diagnostics(ds: Any):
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
        self.layout = layout
        self.policies = policies

        rz_sharded = layout is not None and "rz" in layout.mesh.shape
        device = layout.mesh.devices.flat[0] if layout is not None else jax.local_devices()[0]
        self.owner = SingleDeviceSharding(device)
        self.field_owner = None
        self.phi_field_owner = None
        field_layout = policies.field_dispatch.field_owners
        field_solver_name = model.policies.get("field", {}).get("solver")
        all_gpus = all(d.platform == "gpu" for d in jax.local_devices())
        if rz_sharded:
            if field_solver_name == "hypre":
                from genejax.backend.jax.hypre_field import HypreRZFieldOwner

                self.phi_field_owner = HypreRZFieldOwner(
                    model, layout, hypre_policy=policies.hypre,
                )
            else:
                from genejax.backend.jax.rz_field_owner import RZFieldOwner

                self.phi_field_owner = RZFieldOwner(model, layout)
        elif layout is not None and (
            field_layout == "phi"
            or (
                all_gpus
                and (
                    (jax.process_count() == 1 and field_solver_name in {"gmg", "hypre"})
                    or field_solver_name == "hypre"
                )
            )
        ):
            from genejax.backend.jax.phi_field_owner import PhiFieldOwner

            auto_split = (
                policies.field_dispatch.split_field_planes
                or (
                    all_gpus
                    and policies.field_dispatch.owner_placement == "mu_zero"
                    and (jax.process_count() == 1 or field_solver_name == "hypre")
                )
            )
            self.phi_field_owner = PhiFieldOwner(
                model,
                resources,
                layout,
                dispatch_policy=policies.field_dispatch,
                split_planes=auto_split,
            )
        elif layout is not None and jax.process_count() > 1:
            from genejax.backend.jax.field_owner import FieldOwner

            self.field_owner = FieldOwner(device, dispatch_policy=policies.field_dispatch)

        self.batch_field_dispatch = policies.field_dispatch.batch_field_dispatch
        on_gpu = all(d.platform == "gpu" for d in jax.local_devices())
        self.bpar_only = minimum_memory or rz_sharded or on_gpu or policies.physics.bpar_only

    def _to_owner(self, value: Any) -> Any:
        return None if value is None else jax.device_put(value, self.owner)

    def place_fields(self, fields: FieldState) -> FieldState:
        if self.layout is None:
            return fields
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
        source = MaxwellFieldInputs(*map(self._to_owner, self.tiles.maxwell(distribution)))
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
        kernel = self.tiles.ohm_cached if retain_endpoint_rhs else self.tiles.ohm
        reuse_dfdvp = retain_endpoint_rhs and self.tiles.reuse_endpoint_dfdvp
        reuse_halos = retain_endpoint_rhs and self.tiles.reuse_vp_halos and not reuse_dfdvp
        if reuse_halos:
            kernel = self.tiles.ohm_cached_halos
        if reuse_dfdvp:
            kernel = self.tiles.ohm_cached_dfdvp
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
            derivative = values[3] if reuse_dfdvp else None
            boundary = values[3:] if reuse_halos else ()
            del values
            if reuse_dfdvp:
                endpoint_rhs = self.tiles.finish_rhs_dfdvp(pre, derivative, fields.epar)
            elif reuse_halos:
                endpoint_rhs = self.tiles.finish_rhs_halos(pre, distribution, fields.epar, *boundary)
            else:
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
