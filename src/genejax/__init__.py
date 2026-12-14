"""Public GeneJAX interface, backed exclusively by the production solver."""

# Register the distributed HYPRE XLA FFI backend for stage field solves.
import genejax.backend.jax.hypre_field as _hypre_field  # noqa: F401
from genejax.mesh.pipeline import generate_mesh_nc
from genejax.runtime import RunRetention
from genejax.workflows import RunArtifacts, RunPaths, RunRequest, run_case

__all__ = [
    "RunArtifacts",
    "RunPaths",
    "RunRequest",
    "RunRetention",
    "generate_mesh_nc",
    "run_case",
]
