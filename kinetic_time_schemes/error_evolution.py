"""Compatibility module for the default Vlasov-Maxwell MMS error-evolution CLI."""

from .mms.vlasov_maxwell.error_evolution import *  # noqa: F401,F403
from .mms.vlasov_maxwell.error_evolution import main


if __name__ == "__main__":
    main()
