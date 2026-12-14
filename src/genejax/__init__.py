"""Public GeneJAX interface, backed exclusively by the production solver."""

from genejax.field_solver.stage.solve import register_field_solver_backend_loader
from genejax.mesh.pipeline import generate_mesh_nc
from genejax.runtime import RunRetention
from genejax.workflows import RunArtifacts, RunPaths, RunRequest, run_case


def _load_hypre_backend():
    from genejax.backend.jax.hypre import get_hypre_backend

    return get_hypre_backend()


# Lazily bind HYPRE without importing JAX or compiling native code at import time.
register_field_solver_backend_loader(_load_hypre_backend)

__all__ = [
    "RunArtifacts",
    "RunPaths",
    "RunRequest",
    "RunRetention",
    "generate_mesh_nc",
    "run_case",
]
