"""Host-side preprocessing for runtime input files.

This package is intentionally independent of runtime execution backends.  It
generates files consumed by the runtime, such as PARALLAX-compatible
``mesh.nc`` products, using Python/NumPy/SciPy code paths aligned with GENEX.
"""

def build_initial_state_host(*args, **kwargs):
    from .initial_restart.initial_state import build_initial_state_host as _build_initial_state_host

    return _build_initial_state_host(*args, **kwargs)


def generate_initial_restart(*args, **kwargs):
    from .initial_restart.initial_state import generate_initial_restart as _generate_initial_restart

    return _generate_initial_restart(*args, **kwargs)


def generate_mesh_nc(*args, **kwargs):
    from .mesh import generate_mesh_nc as _generate_mesh_nc

    return _generate_mesh_nc(*args, **kwargs)

__all__ = ["build_initial_state_host", "generate_initial_restart", "generate_mesh_nc"]
