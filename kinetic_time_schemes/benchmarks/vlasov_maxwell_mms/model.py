"""Driver facade for the Vlasov-Maxwell MMS benchmark."""

from ...mms.vlasov_maxwell.problem import *  # noqa: F401,F403
from .types import *  # noqa: F401,F403
from .responses import *  # noqa: F401,F403
from .schemes import *  # noqa: F401,F403
from .cli import main  # noqa: F401


if __name__ == "__main__":
    main()
