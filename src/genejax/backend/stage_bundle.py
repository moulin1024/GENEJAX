"""Backend-neutral lowering protocols bridging operators and time integrators.

These protocols formalize the target of the lowering functor ``Pi_Lambda``:
- ``FieldBridge``: Maxwell, Ohm, and source-Bpar coupling on any layout/owner.
- ``ResidualRegister``: 2N low-storage residual register (device/HBM/pinned_host).
- ``LoweredStageBundle``: unified stage execution bundle consumed by integrators.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from genejax.state import FieldState


@runtime_checkable
class FieldBridge(Protocol):
    """Lowered Maxwell/Ohm field-coupling bridge for one layout and owner policy."""

    @property
    def owner(self) -> Any:
        """Primary single-device owner placement, when applicable."""

    def place_fields(self, fields: FieldState) -> FieldState:
        """Place electromagnetic fields onto the bundle's active layout."""

    def solve_maxwell(self, distribution: Any, fields: FieldState) -> tuple[FieldState, Any]:
        """Solve quasineutrality + Ampere (+ Bpar) and return updated fields and diagnostics."""

    def solve_ohm(
        self,
        distribution: Any,
        fields: FieldState,
        log: Any,
        *,
        retain_endpoint_rhs: bool = False,
    ) -> tuple[FieldState, Any, Any | None]:
        """Solve generalized Ohm's law, optionally returning the retained endpoint RHS."""

    def source_bpar(self, distribution: Any, fields: FieldState) -> FieldState:
        """Reconstruct source-mode B_parallel at internal extrapolated stages."""


@runtime_checkable
class ResidualRegister(Protocol):
    """Low-storage residual register backing 2N Runge--Kutta stage recurrences."""

    @property
    def storage_kind(self) -> str:
        """Storage policy identifier (for example ``device``, ``hbm``, ``pinned_host``)."""

    @property
    def last_stage_timing(self) -> dict[str, float]:
        """Host-transfer breakdown from the most recent stage, if any."""

    def advance_stage(
        self,
        distribution: Any,
        residual: Any,
        stage_args: tuple[Any, ...],
        *,
        stage_index: int,
        a: float,
        b: float,
        dt: float,
        is_last: bool,
        cached_rhs: Any | None = None,
        observer: Any | None = None,
    ) -> tuple[Any, Any]:
        """Advance one LSRK stage, updating residual and distribution with buffer donation."""

    def release(self, residual: Any) -> None:
        """Explicitly release any residual handle before endpoint solves."""


@runtime_checkable
class LoweredStageBundle(Protocol):
    """Unified lowered stage execution bundle consumed by RK4/FERK4/LSRK54 integrators."""

    @property
    def operator(self) -> Any:
        """Source backend-neutral physics operator lowered into this bundle."""

    @property
    def layout(self) -> Any:
        """Resolved unified layout (single-device is a 1-partition layout)."""

    @property
    def communication_schedule(self) -> tuple[dict[str, Any], ...]:
        """Lowered active communication collectives resolved from ``operator.communication``."""

    @property
    def field_bridge(self) -> FieldBridge:
        """Lowered electromagnetic field-coupling bridge."""

    @property
    def residual_register(self) -> ResidualRegister | None:
        """Optional 2N low-storage residual register (used by FE-LSRK54)."""

    @property
    def source_bpar_mode(self) -> bool:
        """Whether B_parallel uses algebraic source reconstruction at internal stages."""

    def log_for(self, distribution: Any) -> Any:
        """Return collision logarithm handle aligned with ``distribution``."""

    def place_fields(self, fields: FieldState) -> FieldState:
        """Place electromagnetic fields onto the bundle's active layout."""

    def solve_maxwell(self, distribution: Any, fields: FieldState) -> tuple[FieldState, Any]:
        """Solve Maxwell fields for ``distribution``."""

    def solve_ohm(
        self,
        distribution: Any,
        fields: FieldState,
        log: Any,
        *,
        retain_endpoint_rhs: bool = False,
    ) -> tuple[FieldState, Any, Any | None]:
        """Solve Ohm's law for ``distribution``, optionally returning endpoint RHS."""

    def source_bpar(self, distribution: Any, fields: FieldState) -> FieldState:
        """Reconstruct source-mode B_parallel when active."""

    def rk4_first(
        self,
        original: Any,
        stage_args: tuple[Any, ...],
        weight_dt: float,
        scale_dt: float,
    ) -> tuple[Any, Any]:
        """Execute RK4 stage 1, returning ``(accumulated, next_stage)``."""

    def rk4_cached_first(
        self,
        original: Any,
        cached_rhs: Any,
        weight_dt: float,
        scale_dt: float,
    ) -> tuple[Any, Any]:
        """Consume cached endpoint RHS for RK4 stage 1, returning ``(accumulated, next_stage)``."""

    def rk4_advance(
        self,
        original: Any,
        accumulated: Any,
        stage: Any,
        stage_args: tuple[Any, ...],
        weight_dt: float,
        scale_dt: float,
    ) -> tuple[Any, Any]:
        """Execute RK4 stage 2 or 3, returning ``(accumulated, next_stage)``."""

    def rk4_final(
        self,
        stage: Any,
        accumulated: Any,
        stage_args: tuple[Any, ...],
        weight_dt: float,
    ) -> Any:
        """Execute RK4 stage 4, returning the final distribution."""

    def synchronize(self, values: Any) -> None:
        """Block until asynchronous backend outputs are ready."""
