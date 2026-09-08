"""User case intent records."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CaseSpec:
    """Input intent and path ownership for one run or fixture."""

    params_path: Path
    mesh_path: Path | None = None
    equilibrium_path: Path | None = None
    restart_path: Path | None = None
    output_dir: Path | None = None
    sharding: Any | None = None
    metadata: tuple[tuple[str, Any], ...] = field(default_factory=tuple)

    def resolve(self, base_dir: Path) -> CaseSpec:
        """Return a copy with relative paths resolved against ``base_dir``."""

        return CaseSpec(
            params_path=_resolve_path(self.params_path, base_dir),
            mesh_path=_resolve_optional_path(self.mesh_path, base_dir),
            equilibrium_path=_resolve_optional_path(self.equilibrium_path, base_dir),
            restart_path=_resolve_optional_path(self.restart_path, base_dir),
            output_dir=_resolve_optional_path(self.output_dir, base_dir),
            sharding=self.sharding,
            metadata=self.metadata,
        )


def _resolve_optional_path(path: Path | None, base_dir: Path) -> Path | None:
    if path is None:
        return None
    return _resolve_path(path, base_dir)


def _resolve_path(path: Path, base_dir: Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return base_dir / path
