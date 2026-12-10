"""Tests for Slice 5: Lean 4 formal/ proof inventory and genejax-verify-mcp JSON-RPC server."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tools import genejax_verify_mcp as mcp

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_formal_lean_project_structure_and_zero_sorry() -> None:
    report = mcp.tool_audit_formal_proofs({})
    assert report["ok"] is True
    assert report["sorry_hits"] == []
    assert report["axiom_hits"] == []
    assert report["total_theorems"] >= 15

    expected_files = {
        "formal/Formal/Lowering.lean",
        "formal/Formal/SkewSymmetric.lean",
        "formal/Formal/TimeIntegration.lean",
    }
    assert expected_files.issubset(set(report["files"]))
    assert "claim_7_2_sharded_matches_global" in report["files"]["formal/Formal/Lowering.lean"]
    assert (
        "skew_parallel_energy_conservation"
        in report["files"]["formal/Formal/SkewSymmetric.lean"]
    )
    assert (
        "ferk4_half_cubic_exact"
        in report["files"]["formal/Formal/TimeIntegration.lean"]
    )


def test_audit_policies_and_skew_operator_tools() -> None:
    default_report = mcp.tool_audit_policies({})
    assert default_report["ok"] is True
    assert default_report["policies"]["physics"]["parallel_stencil"] == "native"

    skew_report = mcp.tool_audit_policies(
        {"env_overrides": {"GENEJAX_PARALLEL_STENCIL": "skew"}, "validate_lsrk": True}
    )
    assert skew_report["ok"] is True
    assert skew_report["policies"]["physics"]["parallel_stencil"] == "skew"
    assert skew_report["lsrk_memory_validated"]["residual_storage"] == "device"

    invalid_report = mcp.tool_audit_policies(
        {"env_overrides": {"GENEJAX_PARALLEL_STENCIL": "invalid"}}
    )
    assert invalid_report["ok"] is False

    algebra = mcp.tool_audit_skew_operator_algebra({"size": 16, "seed": 42})
    assert algebra["ok"] is True
    assert algebra["antisymmetry_defect"] < 1e-14
    assert algebra["energy_conservation_defect"] < 1e-14
    assert algebra["stencils_coexist"] is True


def test_mcp_jsonrpc_handshake_and_tool_invocation() -> None:
    init_resp = mcp.handle_mcp_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "genejax-verify-mcp"

    assert mcp.handle_mcp_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    list_resp = mcp.handle_mcp_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert list_resp is not None
    tool_names = {tool["name"] for tool in list_resp["result"]["tools"]}
    assert tool_names == {
        "check_architecture",
        "audit_policies",
        "check_operator_and_integrator_contracts",
        "audit_skew_operator_algebra",
        "audit_formal_proofs",
    }

    call_resp = mcp.handle_mcp_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "audit_formal_proofs", "arguments": {}},
        }
    )
    assert call_resp is not None
    assert call_resp["result"]["isError"] is False
    parsed = json.loads(call_resp["result"]["content"][0]["text"])
    assert parsed["ok"] is True
    assert parsed["total_theorems"] >= 15

    unknown_resp = mcp.handle_mcp_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "nonexistent_tool", "arguments": {}},
        }
    )
    assert unknown_resp is not None
    assert unknown_resp["error"]["code"] == -32602


def test_mcp_stdio_roundtrip_and_cli_self_test() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "genejax_verify_mcp.py"), "--self-test"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["audit_policies"]["ok"] is True
    assert payload["audit_skew_operator_algebra"]["ok"] is True
    assert payload["audit_formal_proofs"]["ok"] is True

    stdio_input = (
        json.dumps({"jsonrpc": "2.0", "id": 10, "method": "ping"}) + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 11, "method": "tools/list"}) + "\n"
    )
    stdio_proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "genejax_verify_mcp.py")],
        input=stdio_input,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert stdio_proc.returncode == 0, stdio_proc.stderr
    lines = [json.loads(line) for line in stdio_proc.stdout.splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0]["id"] == 10
    assert lines[1]["id"] == 11
    assert len(lines[1]["result"]["tools"]) == 5
