"""Bridge builders from the current timestep objects into field-equation inputs.

This module isolates legacy object access in a small read-only snapshot layer,
then keeps the remaining transformations as explicit pure builders.
"""

from typing import Optional

import jax.numpy as jnp
import numpy as np

from vlasov.timestep.moments import compute_ampere_rhs, compute_density_and_charge

from .assembly import (
    build_ampere_system_batch,
    build_ohms_law_system_batch,
    build_quasineutrality_system_batch,
)
from .mesh import build_field_mesh_state
from .types import (
    FieldEquationInputs,
    LegacyConfigSnapshot,
    LegacyContextSnapshot,
    LegacyFieldEquationSnapshot,
    LegacyMeshSnapshot,
    LegacyNormalizationSnapshot,
    LegacySpeciesSnapshot,
    LegacyStaticRhsSnapshot,
    QuasineutralityMoments,
)


def _freeze_metadata(metadata) -> tuple[tuple[str, object], ...]:
    return tuple(sorted(dict(metadata).items(), key=lambda item: item[0]))


def build_velocity_quadrature_weights(init):
    """Extract velocity-space quadrature weights from the legacy init object."""

    vp_weights = (
        init.vp_weights
        if getattr(init, "vp_weights", None) is not None
        else jnp.asarray(init.velocity_grid.vp_weights)
    )
    mu_weights = (
        init.mu_weights
        if getattr(init, "mu_weights", None) is not None
        else jnp.asarray(init.velocity_grid.mu_weights)
    )
    return vp_weights, mu_weights


def build_legacy_mesh_snapshot(mesh) -> LegacyMeshSnapshot:
    """Extract the mesh fields needed by the refactor package."""

    point_not_in_target = getattr(mesh, "point_not_in_target", None)
    return LegacyMeshSnapshot(
        r=np.asarray(mesh.r, dtype=np.float64),
        z=np.asarray(mesh.z, dtype=np.float64),
        active_mask=np.asarray(mesh.active_mask, dtype=bool),
        ghost_mask=np.asarray(mesh.ghost_mask, dtype=bool),
        point_i=np.asarray(mesh.point_i, dtype=np.int32),
        point_j=np.asarray(mesh.point_j, dtype=np.int32),
        point_district=np.asarray(mesh.point_district, dtype=np.int32),
        metadata=_freeze_metadata(mesh.metadata),
        point_absB=np.asarray(mesh.point_absB, dtype=np.float64),
        point_curl_normb_y=np.asarray(mesh.point_curl_normb_y, dtype=np.float64),
        point_r=np.asarray(mesh.point_r, dtype=np.float64),
        n_points=int(mesh.n_points),
        point_not_in_target=(
            None
            if point_not_in_target is None
            else np.asarray(point_not_in_target, dtype=np.int16)
        ),
    )


def build_legacy_species_snapshot(species) -> tuple[LegacySpeciesSnapshot, ...]:
    """Extract the species tuples needed by the field-equation builders."""

    return tuple(
        LegacySpeciesSnapshot(
            mass=float(sp.mass),
            charge=float(sp.charge),
            temp_scaling=float(sp.temp_scaling),
        )
        for sp in species
    )


def build_legacy_config_snapshot(config) -> LegacyConfigSnapshot:
    """Extract the configuration subset needed by field equations."""

    return LegacyConfigSnapshot(
        species=build_legacy_species_snapshot(config.species),
        normalization=LegacyNormalizationSnapshot(
            rho_ref=float(config.normalization.rho_ref),
            l_ref=float(config.normalization.l_ref),
            beta_ref=float(config.normalization.beta_ref),
        ),
        static_rhs=LegacyStaticRhsSnapshot(
            with_nlin_polarization=bool(
                getattr(config.static_rhs, "with_nlin_polarization", True)
            )
        ),
    )


def build_legacy_context_snapshot(context) -> LegacyContextSnapshot:
    """Extract the context subset needed by field equations."""

    return LegacyContextSnapshot(
        vp=context.vp,
        mu=context.mu,
        compute_points=np.asarray(context.compute_points, dtype=np.int32),
    )


def build_legacy_field_equation_snapshot(init, state=None, context=None):
    """Freeze the legacy objects into a read-only field-equation snapshot."""

    vp_weights, mu_weights = build_velocity_quadrature_weights(init)
    distribution = None if state is None else state.distribution
    return LegacyFieldEquationSnapshot(
        mesh=build_legacy_mesh_snapshot(init.mesh),
        config=build_legacy_config_snapshot(init.config),
        distribution=distribution,
        context=None if context is None else build_legacy_context_snapshot(context),
        vp_weights=vp_weights,
        mu_weights=mu_weights,
    )


def _require_snapshot_kinetic_data(snapshot):
    if snapshot.distribution is None:
        raise ValueError("snapshot.distribution is required for this builder")
    if snapshot.context is None:
        raise ValueError("snapshot.context is required for this builder")
    return (
        snapshot.distribution,
        snapshot.context,
        snapshot.vp_weights,
        snapshot.mu_weights,
    )


def build_field_mesh_from_snapshot(
    snapshot,
    *,
    boundary="dirichlet-zero",
    immersed_dirichlet_alpha=0.5,
    boundary_values=None,
):
    """Build the immutable field-mesh state from a legacy snapshot."""

    return build_field_mesh_state(
        snapshot.mesh,
        boundary=boundary,
        immersed_dirichlet_alpha=immersed_dirichlet_alpha,
        boundary_values=boundary_values,
    )


def attach_quadrature_to_field_mesh(snapshot, field_mesh):
    """Attach velocity quadrature weights from a snapshot to a field mesh."""

    return FieldEquationInputs(
        field_mesh=field_mesh,
        vp_weights=snapshot.vp_weights,
        mu_weights=snapshot.mu_weights,
    )


def build_field_equation_inputs_from_snapshot(
    snapshot,
    *,
    boundary="dirichlet-zero",
    immersed_dirichlet_alpha=0.5,
    boundary_values=None,
):
    """Build immutable field-equation inputs from a legacy snapshot."""

    field_mesh = build_field_mesh_from_snapshot(
        snapshot,
        boundary=boundary,
        immersed_dirichlet_alpha=immersed_dirichlet_alpha,
        boundary_values=boundary_values,
    )
    return attach_quadrature_to_field_mesh(snapshot, field_mesh)


def build_field_equation_inputs(
    init,
    *,
    boundary="dirichlet-zero",
    immersed_dirichlet_alpha=0.5,
    boundary_values=None,
):
    """Compatibility wrapper around the snapshot-based field-input builder."""

    snapshot = build_legacy_field_equation_snapshot(init)
    return build_field_equation_inputs_from_snapshot(
        snapshot,
        boundary=boundary,
        immersed_dirichlet_alpha=immersed_dirichlet_alpha,
        boundary_values=boundary_values,
    )


def build_quasineutrality_moments(
    *,
    distribution,
    mesh,
    config,
    context,
    vp_weights,
    mu_weights,
):
    """Build the density and charge-density moments for quasineutrality."""

    density, charge_density = compute_density_and_charge(
        distribution=distribution,
        mesh=mesh,
        config=config,
        context=context,
        vp_weights=vp_weights,
        mu_weights=mu_weights,
    )
    return QuasineutralityMoments(density=density, charge_density=charge_density)


def build_quasineutrality_moments_from_snapshot(snapshot):
    """Build quasineutrality moments from a legacy field-equation snapshot."""

    distribution, context, vp_weights, mu_weights = _require_snapshot_kinetic_data(snapshot)
    return build_quasineutrality_moments(
        distribution=distribution,
        mesh=snapshot.mesh,
        config=snapshot.config,
        context=context,
        vp_weights=vp_weights,
        mu_weights=mu_weights,
    )


def build_ampere_rhs_from_distribution(
    *,
    distribution,
    mesh,
    config,
    context,
    vp_weights,
    mu_weights,
):
    """Build the Ampere right-hand side from a distribution snapshot."""

    return compute_ampere_rhs(
        distribution=distribution,
        mesh=mesh,
        config=config,
        context=context,
        vp_weights=vp_weights,
        mu_weights=mu_weights,
    )


def build_ampere_rhs_from_snapshot(snapshot):
    """Build the Ampere right-hand side from a legacy field-equation snapshot."""

    distribution, context, vp_weights, mu_weights = _require_snapshot_kinetic_data(snapshot)
    return build_ampere_rhs_from_distribution(
        distribution=distribution,
        mesh=snapshot.mesh,
        config=snapshot.config,
        context=context,
        vp_weights=vp_weights,
        mu_weights=mu_weights,
    )


def build_quasineutrality_batch_from_snapshot(
    snapshot,
    field_inputs,
    *,
    boundary_values: Optional[object] = None,
):
    """Build a quasineutrality system batch from a read-only legacy snapshot."""

    moments = build_quasineutrality_moments_from_snapshot(snapshot)
    return build_quasineutrality_system_batch(
        distribution=snapshot.distribution,
        charge_density=moments.charge_density,
        mesh=snapshot.mesh,
        config=snapshot.config,
        context=snapshot.context,
        vp_weights=snapshot.vp_weights,
        mu_weights=snapshot.mu_weights,
        field_mesh=field_inputs.field_mesh,
        boundary_values=boundary_values,
    )


def build_ampere_batch_from_snapshot(
    snapshot,
    field_inputs,
    *,
    boundary_values: Optional[object] = None,
):
    """Build an Ampere system batch from a read-only legacy snapshot."""

    ampere_rhs = build_ampere_rhs_from_snapshot(snapshot)
    return build_ampere_system_batch(
        rhs_by_phi=ampere_rhs,
        mesh=snapshot.mesh,
        config=snapshot.config,
        field_mesh=field_inputs.field_mesh,
        boundary_values=boundary_values,
    )


def build_ohms_law_batch_from_snapshot(
    snapshot,
    *,
    lambda_by_phi,
    rhs_by_phi,
    field_inputs,
    boundary_values: Optional[object] = None,
):
    """Build an Ohm's-law system batch from a snapshot and precomputed coefficients."""

    return build_ohms_law_system_batch(
        lambda_by_phi=lambda_by_phi,
        rhs_by_phi=rhs_by_phi,
        mesh=snapshot.mesh,
        config=snapshot.config,
        field_mesh=field_inputs.field_mesh,
        boundary_values=boundary_values,
    )


def build_ohms_law_batch_from_coefficients(
    init,
    *,
    lambda_by_phi,
    rhs_by_phi,
    field_inputs,
    boundary_values: Optional[object] = None,
):
    """Compatibility wrapper around the snapshot-based Ohm's-law builder."""

    snapshot = build_legacy_field_equation_snapshot(init)
    return build_ohms_law_batch_from_snapshot(
        snapshot,
        lambda_by_phi=lambda_by_phi,
        rhs_by_phi=rhs_by_phi,
        field_inputs=field_inputs,
        boundary_values=boundary_values,
    )


def build_quasineutrality_batch_from_state(
    init,
    state,
    context,
    field_inputs,
    *,
    boundary_values: Optional[object] = None,
):
    """Thin wrapper around the snapshot-based quasineutrality builder."""

    snapshot = build_legacy_field_equation_snapshot(init, state, context)
    return build_quasineutrality_batch_from_snapshot(
        snapshot,
        field_inputs,
        boundary_values=boundary_values,
    )


def build_ampere_batch_from_state(
    init,
    state,
    context,
    field_inputs,
    *,
    boundary_values: Optional[object] = None,
):
    """Thin wrapper around the snapshot-based Ampere builder."""

    snapshot = build_legacy_field_equation_snapshot(init, state, context)
    return build_ampere_batch_from_snapshot(
        snapshot,
        field_inputs,
        boundary_values=boundary_values,
    )
