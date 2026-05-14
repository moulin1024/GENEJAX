"""Compatibility wrapper for the high-level Vlasov timestep module.

The timestep implementation now starts from a device-runtime restart file and
runs on the active JAX backend. This module is kept so older imports of
``vlasov.timestep.jax_cpu`` continue to resolve.
"""

from __future__ import annotations

from .timestep import *  # noqa: F403
from .timestep import main


if __name__ == "__main__":
    raise SystemExit(main())
