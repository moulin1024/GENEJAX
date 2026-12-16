"""Wall-clock step section and profiling observers."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, TypeVar

from genejax.observers.contracts import NullObserver, RuntimeObserver
from genejax.runtime.profiling import StepProfiler, synchronize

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


class ProfilingObserver(TimingObserver):
    """RuntimeObserver recording per-step section profiles into ``StepProfiler.records``."""

    def __init__(self) -> None:
        super().__init__()
        self.profiler = StepProfiler()
        self._calls: dict[str, int] = {}
        self._elapsed: float = 0.0

    def on_step_start(self) -> None:
        super().on_step_start()
        self._calls = {"input_synchronization": 0}
        self._timing = {"input_synchronization": 0.0}
        self._elapsed = 0.0

    def observe_section(self, name: str, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        wait_start = time.perf_counter()
        synchronize((args, kwargs))
        start = time.perf_counter()
        self._timing["input_synchronization"] += start - wait_start
        self._calls["input_synchronization"] += 1
        result = fn(*args, **kwargs)
        synchronize(result)
        self._timing[name] = self._timing.get(name, 0.0) + (time.perf_counter() - start)
        self._calls[name] = self._calls.get(name, 0) + 1
        return result

    def on_step_end(self) -> None:
        if self._step_start is None:
            return
        self._elapsed = time.perf_counter() - self._step_start
        self.last_timing = {
            **self._timing,
            "other": max(0.0, self._elapsed - sum(self._timing.values())),
        }
        self._step_start = None

    def record_step(self, step: int, sim_time: float) -> None:
        total = self._elapsed
        rest = max(0.0, total - sum(self._timing.values()))
        self.profiler.records.append(
            {
                "step": int(step),
                "time": float(sim_time),
                "seconds": {**self._timing, "rest": rest, "total": total},
                "calls": dict(self._calls),
            }
        )


def build_timing_observer(*, enabled: bool, profile: bool = False) -> RuntimeObserver:
    """Return ``ProfilingObserver``, ``TimingObserver``, or zero-overhead ``NullObserver``."""

    if profile:
        return ProfilingObserver()
    return TimingObserver() if enabled else NullObserver()
