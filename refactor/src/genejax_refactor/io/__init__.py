"""Input and output records for the standalone refactor."""

from genejax_refactor.io.events import EventWriter, serialize_runtime_events
from genejax_refactor.io.reports import ReportWriter, serialize_runtime_report

__all__ = [
    "EventWriter",
    "ReportWriter",
    "serialize_runtime_events",
    "serialize_runtime_report",
]
