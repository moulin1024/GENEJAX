"""Unit tests for category-theoretic physics operators (category Phys) and static operator split."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from genejax.kinetic import static_operator
from genejax.kinetic.terms.collision.contract import CollisionPlan
from genejax.kinetic.terms.induction.contract import InductionPlan
from genejax.kinetic.terms.static_vlasov.contract import StaticVlasovPlan
from genejax.kinetic.types import KineticTermInputs, KineticTermResult
from genejax.model.policies import ExecutionPolicies, PhysicsPolicy
from genejax.model.static import StaticModel
from genejax.operators import (
    FORBIDDEN_EXECUTION_TOKENS,
    CallablePhysicsOperator,
    CollisionOperator,
    ComposedOperator,
    GyrokineticRhsOperator,
    IdentityOperator,
    OperatorSpec,
    PhysicsOperator,
    StaticVlasovOperator,
    SumOperator,
    ZeroOperator,
    build_gyrokinetic_rhs_operator,
    compose_operators,
    join_communication,
    plan_refines,
    sum_operators,
    validate_operator_name,
)
from genejax.sharding.requirements import (
    CommunicationPlan,
    requires_halo,
)

SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src" / "genejax"


def _halo_plan(axis: str, width: int = 1) -> CommunicationPlan:
    return CommunicationPlan(requirements=(requires_halo(axis, width),))


def _scale_operator(name: str, factor: float, plan: CommunicationPlan) -> CallablePhysicsOperator:
    spec = OperatorSpec(
        name=name,
        inputs=("distribution",),
        outputs=("dfdt",),
        communication=plan,
        math_ops=(f"scale_{name}",),
    )
    return CallablePhysicsOperator(
        _spec=spec,
        evaluator=lambda inp: KineticTermResult(
            rhs=factor * inp.distribution,
            diagnostics={"scale": factor},
        ),
    )


@pytest.mark.parametrize("token", FORBIDDEN_EXECUTION_TOKENS)
def test_validate_operator_name_rejects_execution_variants(token: str) -> None:
    with pytest.raises(ValueError, match="forbidden execution variant"):
        validate_operator_name(f"vlasov_{token}_rhs")
    with pytest.raises(ValueError, match="forbidden execution variant"):
        OperatorSpec(name=f"{token}_operator")


def test_validate_operator_name_accepts_physical_names_and_rejects_empty() -> None:
    assert validate_operator_name("static_vlasov") == "static_vlasov"
    assert validate_operator_name("pre_dynamic_rhs") == "pre_dynamic_rhs"
    with pytest.raises(ValueError, match="non-empty"):
        validate_operator_name("   ")


def test_communication_join_semilattice_laws() -> None:
    bottom = CommunicationPlan()
    p_phi = _halo_plan("phi", width=2)
    p_vp = _halo_plan("v_parallel", width=2)
    p_mu = _halo_plan("mu", width=1)

    # Bottom element & identity
    assert plan_refines(bottom, p_phi)
    assert join_communication() == bottom
    assert join_communication(p_phi, bottom) == p_phi
    assert join_communication(bottom, p_phi) == p_phi

    # Idempotency
    assert join_communication(p_phi, p_phi) == p_phi

    # Commutativity (up to requirement set equality)
    lhs = join_communication(p_phi, p_vp)
    rhs = join_communication(p_vp, p_phi)
    assert plan_refines(lhs, rhs) and plan_refines(rhs, lhs)

    # Associativity
    left_assoc = join_communication(join_communication(p_phi, p_vp), p_mu)
    right_assoc = join_communication(p_phi, join_communication(p_vp, p_mu))
    assert plan_refines(left_assoc, right_assoc) and plan_refines(right_assoc, left_assoc)

    # Upper bound property
    assert plan_refines(p_phi, left_assoc)
    assert plan_refines(p_vp, left_assoc)
    assert plan_refines(p_mu, left_assoc)


def test_additive_monoid_and_claim_7_1_additivity() -> None:
    p_phi = _halo_plan("phi", width=2)
    p_vp = _halo_plan("v_parallel", width=2)
    op_a = _scale_operator("streaming", 2.0, p_phi)
    op_b = _scale_operator("collision", -0.5, p_vp)
    zero = ZeroOperator()

    assert isinstance(op_a, PhysicsOperator)
    assert isinstance(zero, PhysicsOperator)

    # Additive identity laws
    assert (op_a + zero) is op_a
    assert (zero + op_a) is op_a
    assert isinstance(sum_operators(zero, zero), ZeroOperator)

    # Flattening nested sums
    op_c = _scale_operator("induction", 3.0, CommunicationPlan())
    combined = (op_a + op_b) + op_c
    assert isinstance(combined, SumOperator)
    assert combined.terms == (op_a, op_b, op_c)

    # Claim 7.1 pointwise additivity + lax support join
    arr = np.array([1.0, -2.0, 4.0], dtype=np.float64)
    inp = KineticTermInputs(distribution=arr)
    res_combined = combined.evaluate(inp)
    res_sum = op_a.evaluate(inp).rhs + op_b.evaluate(inp).rhs + op_c.evaluate(inp).rhs
    np.testing.assert_allclose(res_combined.rhs, res_sum)
    assert plan_refines(p_phi, combined.communication)
    assert plan_refines(p_vp, combined.communication)


def test_sequential_composition_and_claim_4_2_lax_support() -> None:
    p_phi = _halo_plan("phi", width=2)
    p_vp = _halo_plan("v_parallel", width=2)
    op_inner = _scale_operator("inner_term", 3.0, p_phi)
    op_outer = _scale_operator("outer_term", -2.0, p_vp)
    ident = IdentityOperator()

    assert (ident @ op_inner) is op_inner
    assert (op_inner @ ident) is op_inner
    assert isinstance(compose_operators(ident, ident), IdentityOperator)

    composed = op_outer @ op_inner
    assert isinstance(composed, ComposedOperator)

    arr = np.array([2.0, 5.0], dtype=np.float64)
    inp = KineticTermInputs(distribution=arr)
    np.testing.assert_allclose(composed.evaluate(inp).rhs, -6.0 * arr)
    assert plan_refines(op_inner.communication, composed.communication)
    assert plan_refines(op_outer.communication, composed.communication)


def test_gyrokinetic_rhs_operator_causal_grouping_and_stencil_policy() -> None:
    static_native = StaticVlasovOperator(parallel_stencil="native")
    static_skew = StaticVlasovOperator(parallel_stencil="skew")
    assert dict(static_native.spec.metadata)["parallel_stencil"] == "native"
    assert dict(static_skew.spec.metadata)["parallel_stencil"] == "skew"

    with pytest.raises(ValueError, match="native or skew"):
        StaticVlasovOperator(parallel_stencil="invalid")  # type: ignore[arg-type]

    static_model = StaticModel(
        plans={
            "static_vlasov": StaticVlasovPlan(),
            "collision": CollisionPlan(),
            "induction": InductionPlan(),
        },
        policies={"execution_explicit": ExecutionPolicies(physics=PhysicsPolicy(parallel_stencil="skew"))},
    )
    gk_rhs = build_gyrokinetic_rhs_operator(static_model)
    assert isinstance(gk_rhs, GyrokineticRhsOperator)
    assert gk_rhs.static_vlasov.parallel_stencil == "skew"
    assert gk_rhs.pre_dynamic.spec.name == "pre_dynamic_rhs"
    assert gk_rhs.total.spec.name == "gyrokinetic_rhs"
    assert isinstance(gk_rhs.collision, CollisionOperator)
    assert plan_refines(gk_rhs.pre_dynamic.communication, gk_rhs.communication)
    assert plan_refines(gk_rhs.induction.communication, gk_rhs.communication)


def test_static_operator_split_preserves_exports_and_loc_budget() -> None:
    expected_exports = (
        "_PACKED_STATIC_ARRAY_KEYS",
        "_batchable_barrier",
        "_csr_matrix",
        "_finite_difference_weights",
        "_jax_padded_maps",
        "_map_operators",
        "_neighbor_accessor",
        "_parallel_psolvers",
        "_resolve_parallel_stencil",
        "_static_lax_map_axes",
        "_static_operator_cache",
        "prepare_field_terms",
        "prepare_field_terms_toroidal",
        "resolve_parallel_stencil",
        "static_operator_cache",
        "static_species_kernel",
        "static_stack_kernel",
        "static_toroidal_center_kernel",
        "static_toroidal_kernel",
        "structured_packed_static_arrays",
    )
    for name in expected_exports:
        assert hasattr(static_operator, name), f"Missing backward-compatible export {name}"

    split_files = (
        SOURCE_ROOT / "kinetic" / "static_operator.py",
        SOURCE_ROOT / "kinetic" / "static_geometry.py",
        SOURCE_ROOT / "kinetic" / "static_field_terms.py",
        SOURCE_ROOT / "kinetic" / "static_species_kernel.py",
        SOURCE_ROOT / "kinetic" / "static_plane_kernels.py",
        SOURCE_ROOT / "operators" / "contracts.py",
        SOURCE_ROOT / "operators" / "algebra.py",
        SOURCE_ROOT / "operators" / "gyrokinetic.py",
        SOURCE_ROOT / "operators" / "__init__.py",
    )
    for path in split_files:
        loc = len(path.read_text(encoding="utf-8").splitlines())
        assert loc <= 350, f"{path.name} exceeded 350 LOC budget ({loc} lines)"


def test_operator_driven_lowering_communication_and_unified_layout(tmp_path: Path) -> None:
    import jax

    from genejax.backend.jax.phi_species import PhiSpeciesSharding
    from genejax.backend.jax.stage_bundle import (
        lower_gyrokinetic_stage_bundle,
        resolve_operator_communication,
    )
    from genejax.backend.stage_bundle import LoweredStageBundle
    from genejax.operators.gyrokinetic import InductionOperator
    from genejax.sharding import single_process_layout
    from genejax.timestep.preparation import prepare_solver_resources
    from genejax.workflows import RunRequest, build_static_model_from_request
    from phi_distributed_case import write_phi_case

    params = write_phi_case(tmp_path, n_phi=4)
    request = RunRequest.from_paths(params, field_solver="hypre")
    model = build_static_model_from_request(request)
    resources = prepare_solver_resources(model)

    # Single-device lowering uses a real 1-partition PhiSpeciesSharding + ShardingLayout (Claim 3.1).
    bundle = lower_gyrokinetic_stage_bundle(model, resources=resources)
    assert isinstance(bundle, LoweredStageBundle)
    assert isinstance(bundle.layout, PhiSpeciesSharding)
    assert bundle.layout.is_single_device
    assert bundle.layout.sharding_layout == single_process_layout(
        {
            "phi": 4,
            "species": 2,
            "mesh": int(model.mesh["n_mesh"]),
            "v_parallel": int(model.velocity_grid.vp.size),
            "mu": int(model.velocity_grid.mu.size),
        },
        halo_widths={"phi": 2, "v_parallel": 2},
    )
    assert bundle.communication_schedule == ()
    assert bundle.tiles.has_static is True
    assert bundle.tiles.has_collision is True
    assert bundle.tiles._use_skew is False

    # Explicit operator override drives lowering (collisionless mode on native model).
    collisionless_op = GyrokineticRhsOperator(
        static_vlasov=StaticVlasovOperator(
            plan=model.plans["static_vlasov"],
            parallel_stencil="native",
        ),
        collision=CollisionOperator(plan=CollisionPlan(include_bgk=False, include_relaxation=False)),
        induction=InductionOperator(plan=InductionPlan(include_epar=True)),
    )
    bundle_override = lower_gyrokinetic_stage_bundle(model, resources=resources, operator=collisionless_op)
    assert bundle_override.tiles.has_collision is False
    assert bundle_override.tiles._use_skew is False

    # Skew operator lowers cleanly when static arrays provide transpose maps, and rejects mismatch.
    skew_request = RunRequest.from_paths(
        params,
        field_solver="hypre",
        policies=replace(
            ExecutionPolicies.from_env(),
            physics=PhysicsPolicy(parallel_stencil="skew"),
        ),
    )
    skew_model = build_static_model_from_request(skew_request)
    bundle_skew = lower_gyrokinetic_stage_bundle(
        skew_model,
        resources=prepare_solver_resources(skew_model),
    )
    assert bundle_skew.operator.static_vlasov.parallel_stencil == "skew"
    assert bundle_skew.tiles._use_skew is True

    mismatched_skew_op = GyrokineticRhsOperator(
        static_vlasov=StaticVlasovOperator(plan=model.plans["static_vlasov"], parallel_stencil="skew"),
        collision=CollisionOperator(plan=model.plans["collision"]),
        induction=InductionOperator(plan=InductionPlan(include_epar=True)),
    )
    with pytest.raises(ValueError, match="transpose maps"):
        lower_gyrokinetic_stage_bundle(model, resources=resources, operator=mismatched_skew_op)

    # Invalid operator constraints fail fast at lowering time.
    bad_halo_op = GyrokineticRhsOperator(
        static_vlasov=StaticVlasovOperator(
            plan=StaticVlasovPlan(include_production_fci=True, phi_halo_width=3, phi_halo_boundary="periodic"),
        ),
        collision=CollisionOperator(plan=model.plans["collision"]),
        induction=InductionOperator(plan=InductionPlan(include_epar=True)),
    )
    with pytest.raises(ValueError, match="phi halo width"):
        resolve_operator_communication(bad_halo_op, bundle.layout, model=model)

    no_epar_op = GyrokineticRhsOperator(
        static_vlasov=StaticVlasovOperator(plan=model.plans["static_vlasov"]),
        collision=CollisionOperator(plan=model.plans["collision"]),
        induction=InductionOperator(plan=InductionPlan(include_epar=False)),
    )
    with pytest.raises(ValueError, match="E_parallel"):
        lower_gyrokinetic_stage_bundle(model, resources=resources, operator=no_epar_op)

    # Multi-device layout lowers operator.communication into active collectives (Claim 7.3).
    if jax.local_device_count() >= 4:
        sharded = PhiSpeciesSharding.build(
            phi_parts=2,
            species_parts=2,
            species_count=2,
            n_phi=4,
            n_mesh=int(model.mesh["n_mesh"]),
            n_vp=int(model.velocity_grid.vp.size),
            n_mu=int(model.velocity_grid.mu.size),
        )
        assert not sharded.is_single_device
        assert sharded.sharding_layout is not None
        assert sharded.sharding_layout.process_count == 4
        schedule = resolve_operator_communication(bundle.operator, sharded, model=model)
        assert {"kind": "halo", "axis": "phi", "width": 2, "boundary": "periodic", "collective": "ppermute", "parts": 2} in schedule
        assert {"kind": "reduction", "axis": "species", "operation": "sum", "collective": "psum", "parts": 2} in schedule
