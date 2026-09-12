"""Missing allocator counters must not be reported as zero memory usage."""
import json
import pytest
from tools.summarize_csr_scaling import summarize


@pytest.mark.parametrize("memory,expected", [
    (None, None), ({}, None), ({"peak_bytes_in_use": 1024}, 1024 / 1.e9)])
def test_optional_allocator_peak(tmp_path, memory, expected):
    rows = [
        {"phase": "start", "layout": [2, 1, 1, 2], "device_count": 4,
         "process_count": 1, "process_index": 0, "params": "fixture",
         "environment": {}, "warmup": 5, "timed_steps": 1, "memory_mode": "minimum"},
        {"step": 6, "timed": True, "seconds": 1., "timing": {}, "memory": [memory]},
        {"phase": "complete", "all_finite": True, "memory": [memory]},
    ]
    (tmp_path / "csr-scaling.1.rank0.out").write_text(
        "\n".join(json.dumps(row) for row in rows))
    result = summarize(tmp_path, 1, 1., 4)
    assert result["peak_GB"] == expected
    assert result["memory_mode"] == "minimum"
    assert result["memory_peak_kind"] == "allocator_live"

    rows[0]["environment"]["TF_FORCE_UNIFIED_MEMORY"] = "true"
    (tmp_path / "csr-scaling.1.rank0.out").write_text(
        "\n".join(json.dumps(row) for row in rows))
    assert summarize(tmp_path, 1, 1., 4)["memory_peak_kind"] == "managed_allocator_live"
