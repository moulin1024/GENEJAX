"""Backend-neutral runtime observer contracts (book Claim 9.2)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol, TypeVar, runtime_checkable

T = TypeVar("T")


@runtime_checkable
class RuntimeObserver(Protocol):
    """Consume timestep lifecycle and section timing events without driving control flow."""

    @property
    def enabled(self) -> bool:
        """Whether timing or profiling observation is active."""

    @property
    def last_timing(self) -> dict[str, float] | None:
        """Most recent completed step section timings, or ``None`` if inactive."""

    @property
    def last_host_timing(self) -> dict[str, float]:
        """Most recent completed step host-transfer timings (empty if inactive)."""

    def on_step_start(self) -> None:
        """Begin observing a timestep."""

    def observe_section(self, name: str, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """Execute ``fn(*args, **kwargs)`` under section label ``name``."""

    def record_host_timing(self, timing: dict[str, float]) -> None:
        """Accumulate host-residual transfer timing breakdown for the current step."""

    def on_step_end(self) -> None:
        """Finish observing the active timestep and finalize summary records."""


class NullObserver:
    """Zero-overhead observer used when timing and profiling are disabled."""

    enabled: bool = False
    last_timing: dict[str, float] | None = None

    def __init__(self) -> None:
        self.last_host_timing: dict[str, float] = {}

    def on_step_start(self) -> None:
        self.last_host_timing = {}

    def observe_section(self, name: str, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        return fn(*args, **kwargs)

    def record_host_timing(self, timing: dict[str, float]) -> None:
        for key, value in timing.items():
            self.last_host_timing[key] = self.last_host_timing.get(key, 0.0) + value

    def on_step_end(self) -> None:
        return None
