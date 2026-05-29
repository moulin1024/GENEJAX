"""Small GENEX/PARALLAX parameter readers used by equilibrium adapters."""

from __future__ import annotations

import re
from pathlib import Path


def read_normalization_from_params(path: Path) -> tuple[float | None, float | None]:
    """Read ``L_ref`` and ``B_ref`` from a GENEX/PARALLAX params file."""

    path = Path(path)
    if not path.exists():
        return None, None
    values: dict[str, float] = {}
    pattern = re.compile(r"^\s*(L_ref|B_ref)\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?)")
    for line in path.read_text(encoding="utf-8").splitlines():
        match = pattern.match(line)
        if match:
            values[match.group(1)] = float(match.group(2).replace("D", "E").replace("d", "e"))
    return values.get("L_ref"), values.get("B_ref")


def read_int_order_from_params(path: Path, default: int = 3) -> int:
    """Read PARALLAX map interpolation order from a params file."""

    path = Path(path)
    if not path.exists():
        return default
    pattern = re.compile(r"^\s*int_order\s*=\s*([0-9]+)", re.IGNORECASE)
    for line in path.read_text(encoding="utf-8").splitlines():
        match = pattern.match(line)
        if match:
            return int(match.group(1))
    return default
