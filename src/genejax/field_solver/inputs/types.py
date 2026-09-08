"""Field-input data records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MaxwellFieldInputs:
    """Maxwell-equation input buffers for all toroidal planes."""

    co_qn: Any
    b_qn: Any
    b_amps_law: Any
    b_bpar: Any


@dataclass(frozen=True)
class OhmInputs:
    """Ohm-law dynamic input buffers for all toroidal planes."""

    lambda_ohm: Any
    b_ohm: Any

