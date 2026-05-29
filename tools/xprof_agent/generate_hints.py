#!/usr/bin/env python
"""Generate structured profiling hints from GeneJAX source and human priors."""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any


DEFAULT_SOURCE_ROOTS = (Path("src/genejax"),)


DEFAULT_SEMANTIC_RULES = [
    {
        "label": "stencil_or_advection_update",
        "patterns": ["stencil", "arakawa", "dynamic-update-slice", "slice_pad", "gradient"],
        "exclude_patterns": [],
        "physics_segments": ["static_vlasov_rhs", "dynamic_induction_rhs"],
        "optimization_focus": "RHS stencil/advection memory traffic and fusion shape",
        "candidate_actions": [
            "Inspect whether dynamic-update-slice fusion is repeatedly materializing 5D slices.",
            "Check if x/z stencil and Arakawa terms can be fused or tiled with less layout churn.",
            "Compare stage-fused-lowmem against a targeted RHS microprofile at the same shape.",
        ],
    },
    {
        "label": "reduction",
        "patterns": ["reduce", "sum", "norm", "dot"],
        "exclude_patterns": [],
        "physics_segments": ["field_inputs", "ohms_inputs", "rhs_max_abs"],
        "optimization_focus": "velocity/field reductions and solver dot products",
        "candidate_actions": [
            "Separate reductions from stencil kernels in a diagnostic build to identify repeated global reductions.",
            "Check whether reductions are over full 5D state when only moments are needed.",
            "Compare precision and accumulation dtype choices for reduction-heavy kernels.",
        ],
    },
    {
        "label": "iterative_solver_loop",
        "patterns": ["while", "bicgstab", "jacobi", "vcycle", "gmres"],
        "exclude_patterns": [],
        "physics_segments": ["field_solve", "quasineutrality_solve", "ampere_solve", "ohms_linear_solve"],
        "optimization_focus": "solver iteration count and loop body cost",
        "candidate_actions": [
            "Check per-stage iteration counts and whether qn/ampere/ohms can be batched.",
            "Compare GMG preconditioner sweeps and coarse solve policy against iteration count.",
            "Test Jacobi-only or reduced preconditioner variants on GPU if loop overhead is high.",
        ],
    },
    {
        "label": "linear_solver_or_gmg",
        "patterns": ["spsolve", "gmg", "solve", "precond", "coarse"],
        "exclude_patterns": [],
        "physics_segments": ["field_solve", "quasineutrality_solve", "ampere_solve", "ohms_linear_solve"],
        "optimization_focus": "sparse/direct solve or GMG preconditioner kernels",
        "candidate_actions": [
            "Decide whether sparse solve appears in production path unexpectedly.",
            "Compare qn and ampere solve HLO names to confirm whether they run serially or batched.",
            "If spsolve dominates on GPU, consider replacing it with a GPU-friendly iterative/coarse path.",
        ],
    },
    {
        "label": "state_update",
        "patterns": ["concatenate_add", "multiply_add", "add_fusion", "select"],
        "exclude_patterns": [],
        "physics_segments": ["pre_dynamic_rhs_add", "rhs_add", "rk_accumulate"],
        "optimization_focus": "large state writeback and RK accumulation bandwidth",
        "candidate_actions": [
            "Check if RK accumulation writes full distribution arrays more often than necessary.",
            "Look for concatenate_add_fusion as a proxy for large tuple/state reconstruction.",
            "Consider reducing materialized intermediates in stage-fused-lowmem if writeback dominates.",
        ],
    },
    {
        "label": "copy_or_layout",
        "patterns": ["copy", "transpose", "layout"],
        "exclude_patterns": ["dynamic-update-slice"],
        "physics_segments": ["replace_stage_fields", "final_field_solve"],
        "optimization_focus": "layout conversion and copy overhead",
        "candidate_actions": [
            "Confirm whether copy kernels are standalone copies or attached to useful fused work.",
            "Inspect sharding/layout constraints if copy ops are large on GPU.",
            "Avoid treating bitcast_dynamic-update-slice as pure copy without additional evidence.",
        ],
    },
    {
        "label": "scatter_gather_stencil",
        "patterns": ["gather", "scatter", "dynamic-slice", "dynamic-update-slice"],
        "exclude_patterns": [],
        "physics_segments": ["field_assembly", "static_vlasov_rhs", "dynamic_induction_rhs"],
        "optimization_focus": "indexed access and stencil gather/scatter locality",
        "candidate_actions": [
            "Check if gather/scatter patterns come from geometry mapping or boundary handling.",
            "Look for repeated dynamic-slice/update-slice per phi/species plane.",
            "Consider precomputed contiguous views or layout changes if indexed access dominates.",
        ],
    },
    {
        "label": "broadcast_elementwise",
        "patterns": ["broadcast", "multiply", "divide", "exponential", "sqrt"],
        "exclude_patterns": ["multiply_reduce"],
        "physics_segments": ["collision_rhs", "ohms_assembly", "rhs_add"],
        "optimization_focus": "elementwise math intensity and fusion opportunities",
        "candidate_actions": [
            "Distinguish standalone elementwise kernels from elementwise work fused into reductions.",
            "Check expensive transcendentals in collision/coulomb paths if this category rises.",
            "If many small elementwise kernels appear, inspect fusion barriers and Python-side staging.",
        ],
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        action="append",
        type=Path,
        default=[],
        help="Source root to scan. Can be passed more than once.",
    )
    parser.add_argument(
        "--human-prior",
        type=Path,
        default=None,
        help="Optional JSON or Markdown/text prior from a human or another agent.",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_roots = tuple(args.source_root) if args.source_root else DEFAULT_SOURCE_ROOTS
    hints = generate_hints(source_roots=source_roots, human_prior=args.human_prior)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(hints, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


def generate_hints(*, source_roots: tuple[Path, ...], human_prior: Path | None) -> dict[str, Any]:
    scanned_files = _python_files(source_roots)
    source_facts = [_scan_python_file(path) for path in scanned_files]
    source_facts = [fact for fact in source_facts if fact["named_scopes"] or fact["trace_annotations"] or fact["jit_functions"]]
    prior = _load_human_prior(human_prior) if human_prior is not None else None
    return {
        "schema": "genejax.xprof_agent_hints.v1",
        "source_roots": [str(path) for path in source_roots],
        "human_prior": prior,
        "semantic_rules": DEFAULT_SEMANTIC_RULES,
        "expected_modules": [
            {"module": "jit_first_stage_fn", "semantic": "rk4_stage[1]"},
            {"module": "jit_stage_fn", "semantic": "rk4_stage[2..4]"},
            {"module": "jit_accumulate_fn", "semantic": "rk_accumulate"},
            {"module": "jit_collog_fn", "semantic": "collision_coulomb_logarithm"},
        ],
        "event_name_regexes": [
            "genejax\\.physics\\.",
            "jit_(first_)?stage_fn",
            "spsolve|while|bicgstab|jacobi|vcycle",
            "dynamic-update-slice|gather|scatter|reduce",
        ],
        "source_facts": source_facts,
        "agent_notes": [
            "Use top-level TraceAnnotation durations as measured timing.",
            "Use HLO/module/op hints for ranking and attribution, not additive wall-clock accounting.",
            "Treat stage-internal segments as source-order reconstruction unless separately traced.",
        ],
    }


def _python_files(source_roots: tuple[Path, ...]) -> list[Path]:
    files = []
    for root in source_roots:
        if root.is_file() and root.suffix == ".py":
            files.append(root)
        elif root.is_dir():
            files.extend(sorted(root.rglob("*.py")))
    return files


def _scan_python_file(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    facts = {
        "path": str(path),
        "named_scopes": _literal_call_args(text, "named_scope"),
        "trace_annotations": _literal_call_args(text, "TraceAnnotation"),
        "jit_functions": [],
        "functions": [],
    }
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return facts
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            facts["functions"].append({"name": node.name, "line": node.lineno})
            if _has_jit_decorator(node):
                facts["jit_functions"].append({"name": node.name, "line": node.lineno})
    return facts


def _literal_call_args(text: str, call_name: str) -> list[dict[str, Any]]:
    results = []
    pattern = re.compile(rf"{re.escape(call_name)}\(\s*([\"'])(?P<name>.+?)\1")
    for match in pattern.finditer(text):
        line = text.count("\n", 0, match.start()) + 1
        results.append({"name": match.group("name"), "line": line})
    return results


def _has_jit_decorator(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for decorator in node.decorator_list:
        text = ast.unparse(decorator) if hasattr(ast, "unparse") else ""
        if "jit" in text:
            return True
    return False


def _load_human_prior(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
        return {"items": parsed}
    return {
        "path": str(path),
        "text": text,
        "extracted_terms": sorted(set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", text)))[:200],
    }


if __name__ == "__main__":
    raise SystemExit(main())
