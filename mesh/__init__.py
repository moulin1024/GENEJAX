"""GLL/SEM mesh generation and MMS utilities for SpectraX."""

__all__ = [
    "block_metrics",
    "build_cartesian_fd_grid",
    "build_gll_mesh",
    "list_faces",
    "risk_score",
    "write_bundle_h5",
]


def __getattr__(name: str):
    if name in {"build_cartesian_fd_grid", "build_gll_mesh", "list_faces", "write_bundle_h5"}:
        from . import gll

        return getattr(gll, name)
    if name in {"block_metrics", "risk_score"}:
        from . import risk

        return getattr(risk, name)
    raise AttributeError(name)
