#!/usr/bin/env python3
"""Derive static Ohm-b weighted-moment templates.

The production static Vlasov RHS is a discrete operator, not a small set of
polynomial velocity moments.  This tool derives the algebra needed to move the
Ohm-b projection inside that operator without changing the discrete stencil.

The first concrete derivation is the velocity-space adjoint:

    sum_v W_v (D_v f)_v = sum_v (D_v^T W)_v f_v

for the exact zero-padded fourth-order centered derivative and hyperdiffusion
stencils used by ``genejax.jax._stencils.vp_terms_mu``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import sympy as sp


@dataclass(frozen=True)
class StaticOhmBTerm:
    name: str
    source: str
    projected_weight: str
    spatial_operator: str
    velocity_operator: str
    notes: str


def _zero_padded_shift_matrix(n: int, offset: int) -> sp.Matrix:
    matrix = sp.zeros(n, n)
    for target in range(n):
        source = target + offset
        if 0 <= source < n:
            matrix[target, source] = 1
    return matrix


def centered_vp_derivative_matrix(n: int, prefac: sp.Symbol | None = None) -> sp.Matrix:
    """Return the exact matrix for ``vp_terms_mu`` d/dvp with zero padding."""

    if prefac is None:
        prefac = sp.Symbol("cd_vp")
    return prefac * (
        -_zero_padded_shift_matrix(n, 2) / 12
        + 2 * _zero_padded_shift_matrix(n, 1) / 3
        - 2 * _zero_padded_shift_matrix(n, -1) / 3
        + _zero_padded_shift_matrix(n, -2) / 12
    )


def vp_hyperdiffusion_matrix(n: int, prefac: sp.Symbol | None = None) -> sp.Matrix:
    """Return the exact matrix for ``vp_terms_mu`` hyperdiffusion."""

    if prefac is None:
        prefac = sp.Symbol("hyp_vp")
    identity = sp.eye(n)
    return -prefac * (
        _zero_padded_shift_matrix(n, -2)
        - 4 * _zero_padded_shift_matrix(n, -1)
        + 6 * identity
        - 4 * _zero_padded_shift_matrix(n, 1)
        + _zero_padded_shift_matrix(n, 2)
    )


def symbolic_weights(n: int, prefix: str = "W") -> sp.Matrix:
    return sp.Matrix([sp.Symbol(f"{prefix}{index}") for index in range(n)])


def adjoint_weight(stencil: sp.Matrix, weights: sp.Matrix) -> sp.Matrix:
    return sp.simplify(stencil.T * weights)


def static_ohm_b_term_templates() -> list[StaticOhmBTerm]:
    """Return the discrete operator templates for the analytic moment rewrite."""

    return [
        StaticOhmBTerm(
            name="bx_arakawa",
            source="prefac_orth * inv_g * prefac_arakawa * arakawa(zeta_base, f)",
            projected_weight="Omega_adv = W_ohm * is_compute / bps",
            spatial_operator="Arakawa bilinear bracket in x/z",
            velocity_operator="zeta_base = zeta0 + vp*zeta_vp + mu*zeta_mu",
            notes=(
                "Split zeta into vp/mu basis terms, then reduce each Arakawa "
                "source with the corresponding weighted f gather."
            ),
        ),
        StaticOhmBTerm(
            name="bx_dfdx",
            source="-prefac_orth * inv_g * dfdx * (mu*T*dBdz - gyz*grad_h_y_flutter)",
            projected_weight="Omega_adv",
            spatial_operator="x first derivative gather on f",
            velocity_operator="coefficient is affine in mu and vp",
            notes="Reduce each x-neighbor gather with the target-row coefficient.",
        ),
        StaticOhmBTerm(
            name="bx_dfdz",
            source="-prefac_orth * inv_g * dfdz * (-mu*T*dBdx + gyx*grad_h_y_flutter)",
            projected_weight="Omega_adv",
            spatial_operator="z first derivative gather on f",
            velocity_operator="coefficient is affine in mu and vp",
            notes="Reduce each z-neighbor gather with the target-row coefficient.",
        ),
        StaticOhmBTerm(
            name="bx_dfdy",
            source="-prefac_orth * inv_g * dfdy * (-gyx*(grad_h_z-flutter*dadz*vp)+gyz*(grad_h_x-flutter*dadx*vp))",
            projected_weight="Omega_adv",
            spatial_operator="mapped y first derivative on f",
            velocity_operator="coefficient is affine in mu and vp",
            notes="Use the same map rows as y_first_hyper_toroidal before reduction.",
        ),
        StaticOhmBTerm(
            name="bs_dfdx_dfdy_dfdz",
            source="bs_adv terms proportional to vp and vp**2 times dfdx/dfdy/dfdz",
            projected_weight="Omega_adv",
            spatial_operator="x/y/z first derivative gathers on f",
            velocity_operator="coefficient is polynomial in vp up to degree 2",
            notes="No vp adjoint needed; reduce spatial gathers with weighted coefficients.",
        ),
        StaticOhmBTerm(
            name="vp_adv_dfdvp",
            source="(prefac_par*absB*grad_h_y - prefac_orth*curvature_grad*vp - flutter_vp*inv_g*flutter_grad) * dfdvp",
            projected_weight="Omega_adv",
            spatial_operator="none",
            velocity_operator="apply D_v^T to projected coefficient",
            notes="Use centered_vp_derivative_matrix(...).T on the velocity weight.",
        ),
        StaticOhmBTerm(
            name="hyp_vp",
            source="hyp_vp",
            projected_weight="Omega_hyp = W_ohm * is_compute",
            spatial_operator="none",
            velocity_operator="apply H_v^T to projected coefficient",
            notes="Use vp_hyperdiffusion_matrix(...).T on the velocity weight.",
        ),
        StaticOhmBTerm(
            name="hyp_xz_and_buffer",
            source="hyp_xz + dif_xz",
            projected_weight="Omega_hyp",
            spatial_operator="x/z hyperdiffusion and buffer gathers on f",
            velocity_operator="none",
            notes="Reduce each spatial gather with the target-row projected coefficient.",
        ),
        StaticOhmBTerm(
            name="hyp_y",
            source="hyp_y",
            projected_weight="Omega_hyp",
            spatial_operator="mapped y hyperdiffusion on f",
            velocity_operator="none",
            notes="Use y hyper map rows before reduction.",
        ),
    ]


def derive_report(n_vp: int) -> dict[str, Any]:
    weights = symbolic_weights(n_vp)
    derivative = centered_vp_derivative_matrix(n_vp)
    hyper = vp_hyperdiffusion_matrix(n_vp)
    return {
        "schema": "genejax.static_ohm_b_moment_derivation.v1",
        "n_vp": int(n_vp),
        "vp_derivative_adjoint_weight": [sp.sstr(item) for item in adjoint_weight(derivative, weights)],
        "vp_hyperdiffusion_adjoint_weight": [sp.sstr(item) for item in adjoint_weight(hyper, weights)],
        "term_templates": [asdict(item) for item in static_ohm_b_term_templates()],
    }


def self_test(n_vp: int) -> None:
    weights = symbolic_weights(n_vp)
    values = sp.Matrix([sp.Symbol(f"f{index}") for index in range(n_vp)])
    for stencil in (centered_vp_derivative_matrix(n_vp), vp_hyperdiffusion_matrix(n_vp)):
        direct = sp.simplify((weights.T * stencil * values)[0])
        adjoint = sp.simplify((adjoint_weight(stencil, weights).T * values)[0])
        if sp.simplify(direct - adjoint) != 0:
            raise AssertionError(f"adjoint identity failed: {direct} != {adjoint}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-vp", type=int, default=6, help="Number of vp grid points for symbolic report.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    parser.add_argument("--self-test", action="store_true", help="Run symbolic adjoint identity checks.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if int(args.n_vp) < 3:
        raise ValueError(f"--n-vp must be at least 3; got {args.n_vp}")
    if bool(args.self_test):
        self_test(int(args.n_vp))
    report = derive_report(int(args.n_vp))
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
