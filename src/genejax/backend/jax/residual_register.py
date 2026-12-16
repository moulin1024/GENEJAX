"""Concrete JAX 2N residual registers for FE-LSRK54 (device/HBM and Grace pinned_host)."""

from __future__ import annotations

from typing import Any


def _observe(observer: Any | None, section: str, fn: Any, *args: Any) -> Any:
    if observer is None:
        return fn(*args)
    return observer.observe_section(section, fn, *args)


class DeviceResidualRegister:
    """Device/HBM-resident 2N residual register with donated stage updates."""

    def __init__(self, tiles: Any, *, storage_kind: str = "device") -> None:
        if storage_kind not in {"device", "hbm"}:
            raise ValueError(f"DeviceResidualRegister expects device or hbm, got {storage_kind!r}")
        self.tiles = tiles
        self._storage_kind = storage_kind
        self._last_stage_timing: dict[str, float] = {}

    @property
    def storage_kind(self) -> str:
        return self._storage_kind

    @property
    def last_stage_timing(self) -> dict[str, float]:
        return self._last_stage_timing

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
        if getattr(self.tiles, "use_kinetic_pallas", False):
            if stage_index == 0:
                if cached_rhs is not None:
                    return _observe(
                        observer,
                        "kinetic_fused",
                        self.tiles.lsrk_cached_first_fused,
                        distribution,
                        cached_rhs,
                        b,
                        dt,
                    )
                return _observe(
                    observer,
                    "kinetic_fused",
                    self.tiles.lsrk_first_fused,
                    distribution,
                    *stage_args,
                    b,
                    dt,
                )
            fn = self.tiles.lsrk_stage_fused_last if is_last else self.tiles.lsrk_stage_fused
            return _observe(
                observer,
                "kinetic_fused",
                fn,
                distribution,
                residual,
                *stage_args,
                a,
                b,
                dt,
            )
        del is_last
        if stage_index == 0:
            if cached_rhs is not None:
                # Consume the retained endpoint derivative buffer as the stage-1 register.
                residual = _observe(observer, "kinetic_fused", self.tiles.lsrk_cached_first, cached_rhs, dt)
            else:
                residual = _observe(
                    observer, "kinetic_fused", self.tiles.lsrk_first, distribution, *stage_args, dt
                )
        else:
            residual = _observe(
                observer,
                "kinetic_fused",
                self.tiles.lsrk_residual,
                distribution,
                residual,
                *stage_args,
                a,
                dt,
            )
        distribution = _observe(
            observer, "kinetic_update", self.tiles.lsrk_update, distribution, residual, b
        )
        return distribution, residual

    def release(self, residual: Any) -> None:
        del residual


class PinnedHostResidualRegister:
    """Grace CPU pinned-host streamed 2N residual register preserving async overlap."""

    def __init__(self, tiles: Any) -> None:
        self.tiles = tiles
        self.tiles.enable_lsrk_host_residual()
        self._last_stage_timing: dict[str, float] = {}

    @property
    def storage_kind(self) -> str:
        return "pinned_host"

    @property
    def last_stage_timing(self) -> dict[str, float]:
        return self._last_stage_timing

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
        del stage_index, cached_rhs
        distribution, residual = _observe(
            observer,
            "kinetic_fused",
            self.tiles.host_residual.stage,
            distribution,
            residual,
            *stage_args,
            a,
            b,
            dt,
            is_last,
        )
        self._last_stage_timing = dict(self.tiles.host_residual.last_stage_timing)
        if observer is not None:
            observer.record_host_timing(self._last_stage_timing)
        return distribution, residual

    def release(self, residual: Any) -> None:
        del residual


def build_residual_register(tiles: Any, *, storage: str) -> DeviceResidualRegister | PinnedHostResidualRegister:
    """Construct the concrete 2N residual register for ``storage``."""

    if storage == "pinned_host":
        return PinnedHostResidualRegister(tiles)
    return DeviceResidualRegister(tiles, storage_kind=storage)
