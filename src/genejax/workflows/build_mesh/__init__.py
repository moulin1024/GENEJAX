"""Runtime mesh preprocessing package."""

def generate_mesh_nc(*args, **kwargs):
    from .generate import generate_mesh_nc as _generate_mesh_nc

    return _generate_mesh_nc(*args, **kwargs)

__all__ = ["generate_mesh_nc"]
