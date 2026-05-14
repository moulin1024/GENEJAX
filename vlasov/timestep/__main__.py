"""Command line entry point for ``python -m vlasov.timestep``."""

from .jax_cpu import main


if __name__ == "__main__":
    raise SystemExit(main())
