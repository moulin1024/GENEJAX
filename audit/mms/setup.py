"""Central setup for the GeneJAX reproduction of the GENEX grid MMS suite."""

from __future__ import annotations

from pathlib import Path

from refactor.runtime.audit.mms import (
    GRID_GEOMETRIES,
    GRID_N_PROCS_CPU,
    MMSCase,
    grid_mms_params,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
GENEX_MMS_ROOT = REPO_ROOT / "audit/genex-public/cicd/mms-testing"
GENEX_MMS_REFERENCE_ROOT = GENEX_MMS_ROOT / "references"
GENEX_MMS_SOURCE_ROOT = REPO_ROOT / "audit/genex-public/src/mms"

GRID_MMS_ATOL = 1.0e-14
GRID_MMS_RTOL = 1.0e-4
GRID_MMS_GEOMETRIES = GRID_GEOMETRIES
GRID_MMS_RESOLUTIONS = (1, 2, 3, 4)
BSG_MMS_DEFERRED = True


def grid_mms_cases(*, reference_root: Path | None = GENEX_MMS_REFERENCE_ROOT) -> tuple[MMSCase, ...]:
    """Return all GENEX grid MMS cases currently in scope for GeneJAX."""

    cases: list[MMSCase] = []
    for geometry in GRID_MMS_GEOMETRIES:
        for resolution in GRID_MMS_RESOLUTIONS:
            reference_path = None
            if reference_root is not None:
                reference_path = reference_root / f"ref_grid_{geometry}_resolution{resolution}.out"
            cases.append(
                MMSCase(
                    geometry=geometry,
                    resolution=resolution,
                    n_procs=GRID_N_PROCS_CPU[geometry][resolution - 1],
                    params=grid_mms_params(geometry, resolution),
                    reference_path=reference_path,
                )
            )
    return tuple(cases)


def single_process_grid_mms_cases(*, reference_root: Path | None = GENEX_MMS_REFERENCE_ROOT) -> tuple[MMSCase, ...]:
    """Return the GENEX grid MMS cases whose CPU reference run uses one rank."""

    return tuple(case for case in grid_mms_cases(reference_root=reference_root) if case.n_procs == 1)

