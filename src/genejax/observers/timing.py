"""Wall-clock step section observer replacing inline runner timing flags."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, TypeVar

from genejax.observers.contracts import NullObserver, RuntimeObserver
from genejax.runtime.profiling import synchronize

T = TypeVar("T")


class TimingObserver:
    """Synchronized per-section wall-clock observer matching ``GENEJAX_TIMING=1``."""

    enabled: bool = True

    def __init__(self) -> None:
        self._step_start: float | None = None
        self._timing: dict[str, float] = {}
        self.last_timing: dict[str, float] | None = None
        self.last_host_timing: dict[str, float] = {}

    def on_step_start(self) -> None:
        self._step_start = time.perf_counter()
        self._timing = {}
        self.last_host_timing = {}

    def observe_section(self, name: str, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        start = time.perf_counter()
        result = fn(*args, **kwargs)
        synchronize(result)
        self._timing[name] = self._timing.get(name, 0.0) + (time.perf_counter() - start)
        return result

    def record_host_timing(self, timing: dict[str, float]) -> None:
        for key, value in timing.items():
            self.last_host_timing[key] = self.last_host_timing.get(key, 0.0) + value

    def on_step_end(self) -> None:
        if self._step_start is None:
            return
        elapsed = time.perf_counter() - self._step_start
        self._timing["other"] = max(0.0, elapsed - sum(self._timing.values()))
        self.last_timing = dict(self._timing)
        self._step_start = None


def build_timing_observer(*, enabled: bool) -> RuntimeObserver:
    """Return ``TimingObserver`` when enabled, else zero-overhead ``NullObserver``."""

    return TimingObserver() if enabled else NullObserver()
