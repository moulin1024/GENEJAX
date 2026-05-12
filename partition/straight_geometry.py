#!/usr/bin/env python3
"""Compatibility shim for the straight-cut partition pipeline.

The implementation now lives in :mod:`spectrax.partition.straight` so the
individual stages can be tested and maintained independently.
"""

from __future__ import annotations

from .straight.pipeline import generate_geometry, main

__all__ = ["generate_geometry", "main"]


if __name__ == "__main__":
    main()
