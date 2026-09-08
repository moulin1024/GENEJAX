"""Incremental event JSON output, published only after a successful run."""

import json
from pathlib import Path

from genejax.runtime.events import RuntimeEvent, runtime_event_to_jsonable


class JsonEventStream:
    """Workflow-owned observer; failed runs retain an identifiable partial file."""

    def __init__(self, path: Path):
        self.path = path
        self.partial_path = path.with_suffix(path.suffix + ".partial")
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.partial_path.open("w", encoding="utf-8")
        self._file.write("[\n")
        self._first = True

    def emit(self, event: RuntimeEvent) -> None:
        if not self._first:
            self._file.write(",\n")
        json.dump(runtime_event_to_jsonable(event), self._file)
        self._first = False
        self._file.flush()

    def publish(self) -> None:
        self._file.write("\n]\n")
        self.close()
        self.partial_path.replace(self.path)

    def close(self) -> None:
        self._file.close()
