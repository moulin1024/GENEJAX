"""Command dispatcher for the canonical GeneJAX workflows."""

from __future__ import annotations

import argparse
import sys


def main() -> int:
    """Dispatch ``python -m genejax {mesh,run}`` to the owning CLI parser."""
    # Leave workflow arguments (including --help) with their owning parser.
    parser = argparse.ArgumentParser(description="GeneJAX mesh generation and solver")
    parser.add_argument("command", choices=("mesh", "run"))
    args = parser.parse_args(sys.argv[1:2])
    from genejax.cli import mesh, run

    original_argv = sys.argv
    try:
        sys.argv = [f"{original_argv[0]} {args.command}", *original_argv[2:]]
        return {"mesh": mesh.main, "run": run.main}[args.command]()
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    raise SystemExit(main())
