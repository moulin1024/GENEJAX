#!/usr/bin/env python3
"""Compatibility facade for the MMS benchmark implementation.

New generic Galerkin code should import from ``kinetic_time_schemes.galerkin``.
This module exists so older prototype scripts can continue to import the
Vlasov-Maxwell MMS problem and ad hoc comparison methods from one place.
"""

from .mms.vlasov_maxwell.problem import *  # noqa: F401,F403
from .mms.vlasov_maxwell.responses import *  # noqa: F401,F403
from .mms.vlasov_maxwell.schemes import *  # noqa: F401,F403
from .mms.vlasov_maxwell.cli import main  # noqa: F401


if __name__ == "__main__":
    main()
