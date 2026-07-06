from __future__ import annotations

from genejax_refactor.cli.run import ProgressObserver
from genejax_refactor.runtime.events import runtime_event


def test_progress_observer_prints_at_diagnostics_cadence(capsys) -> None:
    observer = ProgressObserver(total_steps=5, diagnostics_every=2, dt=0.1)
    observer.emit(runtime_event("run_started", step=0, time=0.0, steps=5))
    for step in range(1, 6):
        observer.emit(runtime_event("step_finished", step=step, time=0.1 * step))

    lines = capsys.readouterr().out.splitlines()

    assert lines == [
        "[run] start steps=5 dt=0.1 diagnostics_every=2",
        "[run] step 2/5 t=0.2",
        "[run] step 4/5 t=0.4",
        "[run] step 5/5 t=0.5",
    ]
