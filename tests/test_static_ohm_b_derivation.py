from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sympy")


ROOT = Path(__file__).resolve().parents[1]


def _load_derivation_tool():
    path = ROOT / "tools" / "derive_static_ohm_b_moments.py"
    spec = importlib.util.spec_from_file_location("derive_static_ohm_b_moments", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_vp_adjoint_stencils_match_direct_weighted_reduction() -> None:
    tool = _load_derivation_tool()
    n_vp = 7
    derivative = np.asarray(tool.centered_vp_derivative_matrix(n_vp, tool.sp.Integer(1)), dtype=float)
    hyper = np.asarray(tool.vp_hyperdiffusion_matrix(n_vp, tool.sp.Integer(1)), dtype=float)
    values = np.linspace(-0.7, 0.9, n_vp)
    weights = np.linspace(0.2, 1.3, n_vp)

    for stencil in (derivative, hyper):
        direct = weights @ (stencil @ values)
        adjoint = (stencil.T @ weights) @ values
        assert np.allclose(direct, adjoint, rtol=0.0, atol=1.0e-14)


def test_static_ohm_b_derivation_report_covers_required_terms() -> None:
    tool = _load_derivation_tool()
    report = tool.derive_report(6)
    names = {item["name"] for item in report["term_templates"]}

    assert report["schema"] == "genejax.static_ohm_b_moment_derivation.v1"
    assert len(report["vp_derivative_adjoint_weight"]) == 6
    assert len(report["vp_hyperdiffusion_adjoint_weight"]) == 6
    assert {
        "bx_arakawa",
        "bx_dfdx",
        "bx_dfdz",
        "bx_dfdy",
        "bs_dfdx_dfdy_dfdz",
        "vp_adv_dfdvp",
        "hyp_vp",
        "hyp_xz_and_buffer",
        "hyp_y",
    } <= names
