"""Sphinx configuration for the GeneJAX refactor documentation."""

from __future__ import annotations

project = "GeneJAX Refactor"
author = "GeneJAX contributors"
copyright = "2026, GeneJAX contributors"

extensions = [
    "myst_parser",
]

root_doc = "index"
source_suffix = {
    ".md": "markdown",
}

myst_heading_anchors = 3
myst_enable_extensions = [
    "colon_fence",
]

exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
]

html_theme = "furo"
html_title = "GeneJAX Refactor"
html_static_path = ["_static"]

html_theme_options = {
    "sidebar_hide_name": False,
}
