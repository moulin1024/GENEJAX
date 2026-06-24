"""Compatibility facade for the Vlasov-Maxwell MMS implementation."""

from .problem import *  # noqa: F401,F403
from .responses import *  # noqa: F401,F403
from .schemes import *  # noqa: F401,F403
from .cli import main  # noqa: F401


if __name__ == "__main__":
    main()
