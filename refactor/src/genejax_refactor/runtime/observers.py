"""Runtime observer contracts."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol

from genejax_refactor.runtime.events import RuntimeEvent


class RuntimeObserver(Protocol):
    """Consumer of runtime lifecycle events."""

    def emit(self, event: RuntimeEvent) -> None:
        """Consume one runtime event."""

    def close(self) -> None:
        """Release observer-owned resources."""


@dataclass(frozen=True)
class ObserverSet:
    """Ordered collection of runtime observers."""

    observers: tuple[RuntimeObserver, ...] = ()

    def emit(self, event: RuntimeEvent) -> None:
        """Dispatch one event to all observers."""

        for observer in self.observers:
            observer.emit(event)

    def emit_many(self, events: Iterable[RuntimeEvent]) -> None:
        """Dispatch events to all observers in order."""

        for event in events:
            self.emit(event)

    def close(self) -> None:
        """Close all observers in registration order."""

        for observer in self.observers:
            observer.close()


@dataclass
class EventRecorder:
    """In-memory observer that retains the full event stream."""

    events: list[RuntimeEvent] = field(default_factory=list)
    closed: bool = False

    def emit(self, event: RuntimeEvent) -> None:
        """Append one runtime event."""

        self.events.append(event)

    def close(self) -> None:
        """Mark the recorder closed without discarding events."""

        self.closed = True

    def snapshot(self) -> tuple[RuntimeEvent, ...]:
        """Return an immutable view of recorded events."""

        return tuple(self.events)


@dataclass(frozen=True)
class EventSummary:
    """Compact runtime event summary."""

    counts: tuple[tuple[str, int], ...] = ()
    total: int = 0
    last_step: int | None = None
    last_time: Any | None = None


@dataclass
class EventCounter:
    """In-memory observer that counts events and tracks the latest position."""

    total: int = 0
    last_step: int | None = None
    last_time: Any | None = None
    closed: bool = False
    _counts: dict[str, int] = field(default_factory=dict, init=False, repr=False)

    def emit(self, event: RuntimeEvent) -> None:
        """Count one runtime event."""

        self.total += 1
        self._counts[event.name] = self._counts.get(event.name, 0) + 1
        self.last_step = event.step
        if "time" in event.payload:
            self.last_time = event.payload["time"]

    def close(self) -> None:
        """Mark the counter closed without discarding the summary."""

        self.closed = True

    def summary(self) -> EventSummary:
        """Return an immutable summary of counted events."""

        return EventSummary(
            counts=tuple(self._counts.items()),
            total=self.total,
            last_step=self.last_step,
            last_time=self.last_time,
        )


def as_observer_set(
    observers: Iterable[RuntimeObserver] | ObserverSet,
) -> ObserverSet:
    """Normalize observer inputs to an ``ObserverSet``."""

    if isinstance(observers, ObserverSet):
        return observers
    return ObserverSet(tuple(observers))
