from __future__ import annotations

from typing import Any


def pytest_configure(config: Any) -> None:
    config._genejax_audit_summaries = []


def pytest_terminal_summary(terminalreporter: Any, exitstatus: int, config: Any) -> None:
    summaries = getattr(config, "_genejax_audit_summaries", [])
    if not summaries:
        return

    terminalreporter.section("GENEJAX audit agreement summary", sep="-")
    for title, lines in summaries:
        terminalreporter.write_line(f"[{title}]")
        for line in lines:
            terminalreporter.write_line(f"  {line}")
