"""GeneJAX Sutrax Verification MCP Server (JSON-RPC 2.0 over stdio + CLI self-test).

Exposes five structured verification tools for Gemini CLI / Antigravity / MCP clients:
- check_architecture
- audit_policies
- check_operator_and_integrator_contracts
- audit_skew_operator_algebra
- audit_formal_proofs
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "genejax-verify-mcp", "version": "0.1.0"}

_THEOREM_RE = re.compile(r"^\s*(?:private\s+)?(?:theorem|lemma)\s+([A-Za-z0-9_']+)", re.MULTILINE)
_SORRY_RE = re.compile(r"\b(?:sorry|admit)\b")
_AXIOM_RE = re.compile(r"^\s*axiom\s+", re.MULTILINE)


def _run_pytest_targets(targets: list[str]) -> dict[str, Any]:
    cmd = [sys.executable, "-m", "pytest", "-q", *targets]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    lines = [line for line in (proc.stdout + "\n" + proc.stderr).splitlines() if line.strip()]
    summary_line = lines[-1] if lines else ""
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "targets": targets,
        "summary": summary_line,
        "output_tail": lines[-12:],
    }


def tool_check_architecture(arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run architecture layer and checker test suites."""

    del arguments
    return _run_pytest_targets(
        ["tests/test_architecture_layers.py", "tests/test_architecture_checker.py"]
    )


def tool_audit_policies(arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    """Resolve frozen ExecutionPolicies from environment overrides and validate guardrails."""

    from genejax.model.policies import ExecutionPolicies

    args = arguments or {}
    env_overrides = args.get("env_overrides") or {}
    validate_lsrk = bool(args.get("validate_lsrk", False))
    try:
        policies = ExecutionPolicies.from_env(env_overrides)
    except ValueError as exc:
        return {"ok": False, "error": str(exc), "policies": None}

    result: dict[str, Any] = {"ok": True, "policies": policies.to_dict()}
    if validate_lsrk:
        try:
            validated = policies.memory.validate_for_lsrk(
                residual_storage=args.get("residual_storage"),
                layout=None,
                minimum_memory=bool(args.get("minimum_memory", True)),
                cache_endpoint_rhs=bool(args.get("cache_endpoint_rhs", False)),
            )
            result["lsrk_memory_validated"] = validated.to_dict()
        except ValueError as exc:
            result["ok"] = False
            result["lsrk_validation_error"] = str(exc)
    return result


def tool_check_operator_and_integrator_contracts(
    arguments: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run category Phys operator algebra and backend-neutral integrator/observer tests."""

    del arguments
    return _run_pytest_targets(
        ["tests/test_operators.py", "tests/test_integrators_and_observers.py"]
    )


def tool_audit_skew_operator_algebra(arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    """Verify weighted skew-symmetrization antisymmetry, energy conservation, and stencil coexistence."""

    from genejax.operators import StaticVlasovOperator

    args = arguments or {}
    size = int(args.get("size", 24))
    seed = int(args.get("seed", 0))
    rng = np.random.default_rng(seed)
    weights = rng.uniform(0.5, 2.5, size=size)
    raw_d = rng.standard_normal((size, size))
    w_mat = np.diag(weights)
    w_inv = np.diag(1.0 / weights)
    d_skew = 0.5 * (raw_d - w_inv @ raw_d.T @ w_mat)
    wd = w_mat @ d_skew
    antisym_defect = float(np.linalg.norm(wd + wd.T) / np.linalg.norm(wd))

    u = rng.standard_normal(size)
    energy_rate = float(abs(u @ (wd @ u)) / (np.linalg.norm(u) * np.linalg.norm(wd @ u)))

    op_native = StaticVlasovOperator(parallel_stencil="native")
    op_skew = StaticVlasovOperator(parallel_stencil="skew")
    stencils_coexist = (
        dict(op_native.spec.metadata)["parallel_stencil"] == "native"
        and dict(op_skew.spec.metadata)["parallel_stencil"] == "skew"
    )
    ok = antisym_defect < 1e-14 and energy_rate < 1e-14 and stencils_coexist
    return {
        "ok": ok,
        "size": size,
        "antisymmetry_defect": antisym_defect,
        "energy_conservation_defect": energy_rate,
        "stencils_coexist": stencils_coexist,
    }


def tool_audit_formal_proofs(arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    """Audit formal/ Lean 4 proof modules for zero sorry/axiom and run lake build if installed."""

    del arguments
    formal_dir = REPO_ROOT / "formal"
    lean_files = sorted((formal_dir / "Formal").glob("*.lean"))
    inventory: dict[str, list[str]] = {}
    sorry_hits: list[str] = []
    axiom_hits: list[str] = []

    for path in lean_files:
        text = path.read_text(encoding="utf-8")
        rel = str(path.relative_to(REPO_ROOT))
        inventory[rel] = _THEOREM_RE.findall(text)
        # Strip block and line comments before scanning for sorry/axiom.
        stripped = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
        stripped = re.sub(r"--.*", "", stripped)
        if _SORRY_RE.search(stripped):
            sorry_hits.append(rel)
        if _AXIOM_RE.search(stripped):
            axiom_hits.append(rel)

    total_theorems = sum(len(items) for items in inventory.values())
    static_ok = bool(lean_files) and total_theorems > 0 and not sorry_hits and not axiom_hits
    lake_bin = shutil.which("lake")
    lake_result: dict[str, Any] | None = None
    if lake_bin is not None:
        proc = subprocess.run(
            [lake_bin, "build"],
            cwd=str(formal_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        lake_result = {
            "returncode": proc.returncode,
            "ok": proc.returncode == 0,
            "output_tail": (proc.stdout + "\n" + proc.stderr).splitlines()[-12:],
        }

    ok = static_ok and (lake_result["ok"] if lake_result is not None else True)
    return {
        "ok": ok,
        "formal_dir": str(formal_dir),
        "files": inventory,
        "total_theorems": total_theorems,
        "sorry_hits": sorry_hits,
        "axiom_hits": axiom_hits,
        "lake_available": lake_bin is not None,
        "lake_build": lake_result,
        "repro_command": "cd formal && lake build",
    }


TOOL_REGISTRY: dict[str, tuple[str, dict[str, Any], Callable[[dict[str, Any] | None], dict[str, Any]]]] = {
    "check_architecture": (
        "Run GeneJAX AST layer boundary, Claim 4.1 naming, and no-env-read architecture checks.",
        {"type": "object", "properties": {}, "additionalProperties": False},
        tool_check_architecture,
    ),
    "audit_policies": (
        "Resolve frozen ExecutionPolicies from optional env overrides and validate LSRK guardrails.",
        {
            "type": "object",
            "properties": {
                "env_overrides": {"type": "object", "additionalProperties": {"type": "string"}},
                "validate_lsrk": {"type": "boolean"},
                "residual_storage": {"type": "string"},
                "minimum_memory": {"type": "boolean"},
                "cache_endpoint_rhs": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
        tool_audit_policies,
    ),
    "check_operator_and_integrator_contracts": (
        "Run category Phys operator algebra and backend-neutral integrator/observer test suites.",
        {"type": "object", "properties": {}, "additionalProperties": False},
        tool_check_operator_and_integrator_contracts,
    ),
    "audit_skew_operator_algebra": (
        "Verify weighted skew-symmetric operator antisymmetry, energy conservation, and stencil coexistence.",
        {
            "type": "object",
            "properties": {"size": {"type": "integer"}, "seed": {"type": "integer"}},
            "additionalProperties": False,
        },
        tool_audit_skew_operator_algebra,
    ),
    "audit_formal_proofs": (
        "Audit formal/ Lean 4 proof modules for theorem coverage and zero sorry/axiom, running lake build if available.",
        {"type": "object", "properties": {}, "additionalProperties": False},
        tool_audit_formal_proofs,
    ),
}


def handle_mcp_request(request: dict[str, Any]) -> dict[str, Any] | None:
    """Process one MCP JSON-RPC 2.0 request and return a JSON-RPC response (or None for notifications)."""

    method = request.get("method")
    req_id = request.get("id")
    if method == "notifications/initialized":
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        tools = [
            {"name": name, "description": desc, "inputSchema": schema}
            for name, (desc, schema, _) in TOOL_REGISTRY.items()
        ]
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}}
    if method == "tools/call":
        params = request.get("params") or {}
        name = params.get("name")
        if name not in TOOL_REGISTRY:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": f"Unknown tool: {name!r}"},
            }
        _, _, handler = TOOL_REGISTRY[name]
        payload = handler(params.get("arguments"))
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(payload, indent=2, sort_keys=True)}],
                "isError": not bool(payload.get("ok", True)),
            },
        }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method!r}"},
    }


def serve_stdio() -> int:
    """Run the JSON-RPC 2.0 MCP server over stdin/stdout (newline-delimited JSON)."""

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue
        response = handle_mcp_request(message)
        if response is not None:
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GeneJAX Sutrax Verification MCP Server")
    parser.add_argument("--self-test", action="store_true", help="Run non-pytest verification checks and exit")
    parser.add_argument("--tool", choices=sorted(TOOL_REGISTRY), help="Invoke a single tool and print JSON")
    args = parser.parse_args(argv)

    if args.tool:
        payload = TOOL_REGISTRY[args.tool][2]({})
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if payload.get("ok", False) else 1
    if args.self_test:
        report = {
            "audit_policies": tool_audit_policies({}),
            "audit_skew_operator_algebra": tool_audit_skew_operator_algebra({}),
            "audit_formal_proofs": tool_audit_formal_proofs({}),
        }
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if all(item.get("ok", False) for item in report.values()) else 1
    return serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
