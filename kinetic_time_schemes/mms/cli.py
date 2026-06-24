"""Compatibility CLI for the Vlasov-Maxwell MMS benchmark."""

from .vlasov_maxwell.cli import *  # noqa: F401,F403
from .vlasov_maxwell.cli import main


if __name__ == "__main__":
    main()
