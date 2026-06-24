"""Compatibility facade for the Vlasov-Maxwell MMS problem implementation."""

from .vlasov_maxwell.model import *  # noqa: F401,F403
from .vlasov_maxwell.model import main  # noqa: F401


if __name__ == "__main__":
    main()
