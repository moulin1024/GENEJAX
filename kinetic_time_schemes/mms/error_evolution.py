"""Compatibility module for the Vlasov-Maxwell MMS error-evolution CLI."""

from .vlasov_maxwell.error_evolution import *  # noqa: F401,F403
from .vlasov_maxwell.error_evolution import main


if __name__ == "__main__":
    main()
