from __future__ import annotations

from types import SimpleNamespace

import pytest

from genejax_refactor.sharding import (
    AxisPartition,
    ShardingLayout,
    make_local_array_view,
    single_process_layout,
)


def test_local_array_view_checks_local_shape() -> None:
    layout = single_process_layout({"phi": 4, "mesh": 8})
    array = SimpleNamespace(shape=(4, 8))

    view = make_local_array_view("distribution", array, ("phi", "mesh"), layout)

    assert view.array is array
    assert view.storage == "local"
    assert view.expected_shape == (4, 8)
    assert view.spec.global_shape == (4, 8)
    assert view.spec.local_shape == (4, 8)


def test_local_array_view_checks_global_shape() -> None:
    layout = ShardingLayout(
        axes=(
            AxisPartition("phi", global_size=8, local_start=0, local_end=4),
            AxisPartition("mesh", global_size=16, local_start=0, local_end=16),
        ),
        process_index=0,
        process_count=2,
    )
    array = SimpleNamespace(shape=(8, 16))

    view = make_local_array_view(
        "field",
        array,
        ("phi", "mesh"),
        layout,
        storage="global",
    )

    assert view.expected_shape == (8, 16)
    assert view.spec.local_shape == (4, 16)


def test_local_array_view_rejects_shape_mismatch() -> None:
    layout = single_process_layout({"phi": 4, "mesh": 8})

    with pytest.raises(ValueError, match="shape"):
        make_local_array_view(
            "distribution",
            SimpleNamespace(shape=(4, 7)),
            ("phi", "mesh"),
            layout,
        )


def test_local_array_view_skips_opaque_payload_shape_check() -> None:
    layout = single_process_layout({"phi": 4, "mesh": 8})
    array = object()

    view = make_local_array_view("opaque", array, ("phi", "mesh"), layout)

    assert view.array is array
    assert view.expected_shape == (4, 8)


def test_backend_storage_does_not_shape_check_payload() -> None:
    layout = single_process_layout({"phi": 4, "mesh": 8})
    array = SimpleNamespace(shape=(999,))

    view = make_local_array_view(
        "backend-array",
        array,
        ("phi", "mesh"),
        layout,
        storage="backend",
    )

    assert view.expected_shape is None
