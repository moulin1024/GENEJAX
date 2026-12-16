"""Emit the solver production-alignment status report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from genejax.validation import build_alignment_status


def parse_args() -> argparse.Namespace:
    """Parse ``genejax-alignment-status`` CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    """Build and emit the solver alignment status JSON report."""
    args = parse_args()
    report = build_alignment_status(args.repo_root)
    text = json.dumps(report, indent=2) + "\n"
    if args.output is None:
        print(text, end="", flush=True)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
