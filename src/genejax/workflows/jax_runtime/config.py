"""JAX runtime adapter configuration."""

from __future__ import annotations

import jax


def configure_jax() -> None:
    """Enable the precision expected by GENEX/PARALLAX audits."""

    if not jax.config.x64_enabled:
        jax.config.update("jax_enable_x64", True)
