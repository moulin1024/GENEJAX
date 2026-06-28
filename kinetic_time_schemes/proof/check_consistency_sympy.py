"""Symbolic checks for the Vlasov-Poisson consistency proof."""

from __future__ import annotations

import sympy as sp


def lagrange_weights(target: sp.Symbol,
                     nodes: list[sp.Integer]) -> list[sp.Expr]:
    weights: list[sp.Expr] = []
    for index, node_i in enumerate(nodes):
        weight = sp.Integer(1)
        for other_index, node_j in enumerate(nodes):
            if index == other_index:
                continue
            weight *= (target - node_j) / (node_i - node_j)
        weights.append(sp.factor(weight))
    return weights


def check_rk4_38_rule() -> None:
    z = sp.symbols("z")
    a21 = sp.Rational(1, 3)
    a31 = sp.Rational(-1, 3)
    a32 = sp.Integer(1)
    a41 = sp.Integer(1)
    a42 = sp.Integer(-1)
    a43 = sp.Integer(1)
    b = [
        sp.Rational(1, 8),
        sp.Rational(3, 8),
        sp.Rational(3, 8),
        sp.Rational(1, 8),
    ]
    c = [sp.Integer(0), sp.Rational(1, 3), sp.Rational(2, 3), sp.Integer(1)]
    a = sp.Matrix([
        [0, 0, 0, 0],
        [a21, 0, 0, 0],
        [a31, a32, 0, 0],
        [a41, a42, a43, 0],
    ])
    b_vec = sp.Matrix(b)
    one = sp.ones(4, 1)
    identity = sp.eye(4)
    stability = sp.factor(1 + z * (b_vec.T * (identity - z * a).inv() * one)[0])
    expected = sum(z**degree / sp.factorial(degree) for degree in range(5))

    print("RK4 3/8-rule warm-up checks:")
    print(f"  stability polynomial R(z) = {stability}")
    print(f"  exp(z) through degree 4 = {expected}")
    assert sp.expand(stability - expected) == 0

    order_conditions = {
        "sum b_i": sum(b),
        "sum b_i c_i": sum(b_i * c_i for b_i, c_i in zip(b, c)),
        "sum b_i c_i^2": sum(b_i * c_i**2 for b_i, c_i in zip(b, c)),
        "sum b_i c_i^3": sum(b_i * c_i**3 for b_i, c_i in zip(b, c)),
    }
    expected_conditions = {
        "sum b_i": sp.Integer(1),
        "sum b_i c_i": sp.Rational(1, 2),
        "sum b_i c_i^2": sp.Rational(1, 3),
        "sum b_i c_i^3": sp.Rational(1, 4),
    }
    for name, value in order_conditions.items():
        print(f"  {name} = {value}")
        assert sp.simplify(value - expected_conditions[name]) == 0
    print()


def main() -> None:
    check_rk4_38_rule()

    c, dt = sp.symbols("c dt")
    nodes = [sp.Integer(0), sp.Integer(-1), sp.Integer(-2), sp.Integer(-3)]
    weights = lagrange_weights(c, nodes)

    print("Cubic endpoint Lagrange weights at normalized stage c:")
    for index, weight in enumerate(weights):
        print(f"  L_{index}(c) = {weight}")

    print("\nPolynomial exactness checks:")
    for degree in range(4):
        interpolated = sum(
            weight * node**degree for weight, node in zip(weights, nodes))
        defect = sp.factor(sp.expand(c**degree - interpolated))
        print(f"  degree {degree}: exact - interpolant = {defect}")
        assert defect == 0

    quartic_interpolated = sum(
        weight * node**4 for weight, node in zip(weights, nodes))
    quartic_defect = sp.factor(sp.expand(c**4 - quartic_interpolated))
    quartic_product = sp.factor(sp.prod(c - node for node in nodes))
    print("\nQuartic remainder check:")
    print(f"  c^4 - I_3[c^4] = {quartic_defect}")
    print(f"  product(c - node_l) = {quartic_product}")
    assert sp.simplify(quartic_defect - quartic_product) == 0

    a = sp.symbols("a0:5")
    s = sp.symbols("s")
    taylor = sum(a[degree] * (dt * s)**degree / sp.factorial(degree)
                 for degree in range(5))
    taylor_interpolated = sum(
        weight * taylor.subs(s, node)
        for weight, node in zip(weights, nodes))
    taylor_defect = sp.factor(sp.expand(taylor.subs(s, c)
                                        - taylor_interpolated))
    expected_taylor_defect = sp.factor(
        a[4] * dt**4 * quartic_product / sp.factorial(4))
    print("\nTaylor remainder through fourth degree:")
    print(f"  p(c dt) - I_3[p] = {taylor_defect}")
    assert sp.simplify(taylor_defect - expected_taylor_defect) == 0

    b = sp.symbols("b0:4")
    eps = sp.symbols("eps0:4")
    stage_field_errors = [eps_i * dt**4 for eps_i in eps]
    step_defect = sp.factor(dt * sum(
        b_i * error_i for b_i, error_i in zip(b, stage_field_errors)))
    print("\nRK accumulation of O(dt^4) stage field/RHS errors:")
    print(f"  dt * sum_i b_i eps_i dt^4 = {step_defect}")
    assert step_defect == dt**5 * sum(b_i * eps_i
                                      for b_i, eps_i in zip(b, eps))

    print("\nAll symbolic consistency checks passed.")


if __name__ == "__main__":
    main()
