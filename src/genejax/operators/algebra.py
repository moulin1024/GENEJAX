"""Algebraic combinators for physics operators in category Phys.

Implements:
- Additive commutative monoid (``ZeroOperator``, ``SumOperator``, ``+``)
  matching book Definition 4.4 and Claim 7.1.
- Sequential composition with lax communication support
  (``IdentityOperator``, ``ComposedOperator``, ``@``) matching Claim 4.2.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from genejax.kinetic.types import KineticTermInputs, KineticTermResult
from genejax.operators.contracts import (
    OperatorSpec,
    PhysicsOperator,
    join_communication,
    validate_operator_name,
)
from genejax.sharding.requirements import CommunicationPlan


def _dedup_tuple(items: list[str]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


class _OperatorMixin:
    """Provide ``+`` (sum) and ``@`` (composition) algebraic syntax."""

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def communication(self) -> CommunicationPlan:
        return self.spec.communication

    def __add__(self, other: PhysicsOperator) -> PhysicsOperator:
        return sum_operators(self, other)  # type: ignore[arg-type]

    def __matmul__(self, other: PhysicsOperator) -> PhysicsOperator:
        return compose_operators(self, other)  # type: ignore[arg-type]


@dataclass(frozen=True)
class ZeroOperator(_OperatorMixin):
    """Additive identity ``0`` in Phys with empty support ``bottom``."""

    output_name: str = "dfdt"

    @property
    def spec(self) -> OperatorSpec:
        return OperatorSpec(
            name="zero",
            inputs=("distribution",),
            outputs=(self.output_name,),
            communication=CommunicationPlan(),
            math_ops=(),
        )

    def evaluate(self, inputs: KineticTermInputs) -> KineticTermResult:
        return KineticTermResult(rhs=0.0 * inputs.distribution, diagnostics={"operator": "zero"})


@dataclass(frozen=True)
class IdentityOperator(_OperatorMixin):
    """Compositional identity ``id`` in Phys with empty support ``bottom``."""

    @property
    def spec(self) -> OperatorSpec:
        return OperatorSpec(
            name="identity",
            inputs=("distribution",),
            outputs=("distribution",),
            communication=CommunicationPlan(),
            math_ops=(),
        )

    def evaluate(self, inputs: KineticTermInputs) -> KineticTermResult:
        return KineticTermResult(rhs=inputs.distribution, diagnostics={"operator": "identity"})


@dataclass(frozen=True)
class CallablePhysicsOperator(_OperatorMixin):
    """Lift a pure backend-neutral evaluator and spec into category Phys."""

    _spec: OperatorSpec
    evaluator: Callable[[KineticTermInputs], KineticTermResult]

    @property
    def spec(self) -> OperatorSpec:
        return self._spec

    def evaluate(self, inputs: KineticTermInputs) -> KineticTermResult:
        return self.evaluator(inputs)


@dataclass(frozen=True)
class SumOperator(_OperatorMixin):
    """Additive combination ``L_1 + ... + L_k`` with lax joined support."""

    terms: tuple[PhysicsOperator, ...]
    label: str | None = None

    def __post_init__(self) -> None:
        if not self.terms:
            raise ValueError("SumOperator requires at least one term; use ZeroOperator for empty sum")
        if self.label is not None:
            validate_operator_name(self.label)

    @property
    def spec(self) -> OperatorSpec:
        name = self.label or "+".join(term.spec.name for term in self.terms)
        inputs = _dedup_tuple([item for term in self.terms for item in term.spec.inputs])
        outputs = _dedup_tuple([item for term in self.terms for item in term.spec.outputs])
        math_ops = _dedup_tuple([item for term in self.terms for item in term.spec.math_ops])
        communication = join_communication(*(term.communication for term in self.terms))
        return OperatorSpec(
            name=name,
            inputs=inputs,
            outputs=outputs,
            communication=communication,
            math_ops=math_ops,
            metadata=(("term_names", tuple(term.spec.name for term in self.terms)),),
        )

    def evaluate(self, inputs: KineticTermInputs) -> KineticTermResult:
        results = tuple(term.evaluate(inputs) for term in self.terms)
        total = results[0].rhs
        for item in results[1:]:
            total = total + item.rhs
        diagnostics = {term.spec.name: res.diagnostics for term, res in zip(self.terms, results, strict=True)}
        return KineticTermResult(rhs=total, diagnostics=diagnostics)


@dataclass(frozen=True)
class ComposedOperator(_OperatorMixin):
    """Sequential composition ``outer o inner`` carrying lax support join."""

    outer: PhysicsOperator
    inner: PhysicsOperator
    label: str | None = None

    def __post_init__(self) -> None:
        if self.label is not None:
            validate_operator_name(self.label)

    @property
    def spec(self) -> OperatorSpec:
        name = self.label or f"{self.outer.spec.name}_after_{self.inner.spec.name}"
        inputs = _dedup_tuple([*self.inner.spec.inputs, *self.outer.spec.inputs])
        outputs = self.outer.spec.outputs
        math_ops = _dedup_tuple([*self.inner.spec.math_ops, *self.outer.spec.math_ops])
        communication = join_communication(self.inner.communication, self.outer.communication)
        return OperatorSpec(
            name=name,
            inputs=inputs,
            outputs=outputs,
            communication=communication,
            math_ops=math_ops,
            metadata=(("stages", (self.inner.spec.name, self.outer.spec.name)),),
        )

    def evaluate(self, inputs: KineticTermInputs) -> KineticTermResult:
        first = self.inner.evaluate(inputs)
        next_inputs = replace(inputs, distribution=first.rhs)
        second = self.outer.evaluate(next_inputs)
        return KineticTermResult(
            rhs=second.rhs,
            diagnostics=(first.diagnostics, second.diagnostics),
        )


def sum_operators(*operators: PhysicsOperator, label: str | None = None) -> PhysicsOperator:
    """Flatten nested sums and eliminate ZeroOperator identities."""

    flat: list[PhysicsOperator] = []
    for op in operators:
        if isinstance(op, ZeroOperator):
            continue
        if isinstance(op, SumOperator):
            flat.extend(op.terms)
        else:
            flat.append(op)
    if not flat:
        return ZeroOperator()
    if len(flat) == 1 and label is None:
        return flat[0]
    return SumOperator(tuple(flat), label=label)


def compose_operators(*operators: PhysicsOperator, label: str | None = None) -> PhysicsOperator:
    """Compose operators right-to-left ``f_1 o f_2 o ... o f_k`` eliminating IdentityOperator."""

    non_id = [op for op in operators if not isinstance(op, IdentityOperator)]
    if not non_id:
        return IdentityOperator()
    if len(non_id) == 1 and label is None:
        return non_id[0]
    result = non_id[-1]
    for outer in reversed(non_id[:-1]):
        result = ComposedOperator(outer=outer, inner=result)
    if label is not None and isinstance(result, ComposedOperator):
        return replace(result, label=label)
    return result
