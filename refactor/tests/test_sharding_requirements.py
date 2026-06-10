from __future__ import annotations

import json
from dataclasses import asdict

import pytest

from genejax_refactor.sharding import (
    CommunicationPlan,
    GatherRequirement,
    HaloRequirement,
    ReductionRequirement,
    combine_requirements,
    requires_gather,
    requires_halo,
    requires_reduction,
)


def test_requirement_helpers_create_typed_records() -> None:
    halo = requires_halo("phi", 2, boundary="periodic")
    reduction = requires_reduction("species", operation="sum")
    gather = requires_gather("mesh", target="all")

    assert halo == HaloRequirement(axis="phi", width=2, boundary="periodic")
    assert reduction == ReductionRequirement(axis="species", operation="sum")
    assert gather == GatherRequirement(axis="mesh", target="all")


def test_requirements_reject_invalid_values() -> None:
    with pytest.raises(ValueError, match="halo width"):
        requires_halo("phi", -1)

    with pytest.raises(ValueError, match="boundary"):
        HaloRequirement(axis="phi", width=1, boundary="invalid")

    with pytest.raises(ValueError, match="reduction"):
        ReductionRequirement(axis="phi", operation="prod")

    with pytest.raises(ValueError, match="gather"):
        GatherRequirement(axis="phi", target="neighbor")


def test_combine_requirements_preserves_order_and_deduplicates() -> None:
    halo = requires_halo("phi", 1)
    reduction = requires_reduction("species")
    gather = requires_gather("mesh")
    plan = CommunicationPlan((halo, reduction))

    combined = combine_requirements(plan, halo, gather, reduction)

    assert combined.requirements == (halo, reduction, gather)


def test_communication_plan_is_json_friendly() -> None:
    plan = combine_requirements(
        requires_halo("phi", 1),
        requires_reduction("species"),
        requires_gather("mesh", target="root"),
    )

    payload = asdict(plan)

    assert payload == {
        "requirements": (
            {"axis": "phi", "width": 1, "boundary": "periodic"},
            {"axis": "species", "operation": "sum"},
            {"axis": "mesh", "target": "root"},
        )
    }
    json.dumps(payload)
