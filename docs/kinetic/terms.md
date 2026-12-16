# Kinetic Terms

Kinetic terms are physics declarations, not backend kernels.

The skeleton defines:

- `static_vlasov`
- `collision`
- `induction`

Each term declares:

- name
- required fields
- mathematical primitives it expects
- optional backend-neutral communication requirements

Communication requirements are declarations. They do not execute collectives or
halo exchange. See [Kinetic Communication](communication.md).

## Static Vlasov

Requires `phi`, `apar`, and `bpar`.

Expected math primitives:

- stencils
- interpolation
- reductions

Package layout:

- `contract.py`: term declaration, plan, subterm flags, diagnostics
- `builder.py`: `build_static_vlasov_rhs`
- `advection.py`: advection subterms
- `coefficients.py`: field-coupled coefficient interpolation

This split is part of the file-growth policy. New static Vlasov pieces should
enter the narrow module that owns their responsibility rather than expanding one
monolithic term file.

Architecture tests enforce this boundary:

- `contract.py` cannot import `math_ops`
- `builder.py` cannot import `math_ops`
- `advection.py` may import stencil primitives, but not interpolation
- `coefficients.py` may import interpolation primitives, but not stencils
- `builder.py`, `advection.py`, `coefficients.py`, and `contract.py` have
  explicit line-count budgets

Implemented subterms:

- `vp_advection`: computes `-a_vp * d f / d vp`
- `phi_advection`: computes `-a_phi * d f / d phi`
- `field_vp_advection`: computes `-a_field * d f / d vp`

Subterm selection:

`StaticVlasovPlan` is the preferred contract for choosing which subterms are
active:

- `include_vp_advection`
- `include_phi_advection`
- `field_vp_advection_field`

When `build_static_vlasov_rhs` is called without a plan, it builds a
transitional plan from legacy-style `static_arrays` keys. New code should pass a
plan explicitly so `static_arrays` remains array data rather than configuration.

The `vp_advection` subterm requires:

- `static_arrays["vp"]`
- `static_arrays["vp_advection"]`

It may reuse a precomputed `dfdvp`; otherwise it calls
`math_ops.stencils.centered_vp_derivative_4th`.

The sharded RK real-field-stage smoke test includes a nonzero `vp_advection`
variant with precomputed `dfdvp`. It verifies the typed static contribution
inside the same runtime path that runs real field-stage solves, while
intentionally avoiding `phi` halo exchange.

The optional `phi_advection` subterm requires:

- `static_arrays["dphi"]`
- `static_arrays["phi_advection"]`

It may reuse a precomputed `dfdphi`; otherwise it calls
`math_ops.stencils.centered_periodic_derivative_4th` along the phi axis.

The sharded RK real-field-stage smoke test includes a `phi_advection` variant
with precomputed `dfdphi` and clipped halo exchange. The test uses
`StaticVlasovPlan(include_phi_advection=True, phi_halo_width=2,
phi_halo_boundary="none")` so the stage communication plan contains
`halo_exchange` before the field-solver gathers. The real stage evaluator then
receives a halo-visible distribution in `static_inputs`, proving that the halo
payload is consumed by the static Vlasov boundary rather than only appearing in
the communication report. Periodic halo exchange remains outside the current
vertical path.

Diagnostics:

- `StaticVlasovSubterms` records enabled subterms.
- `StaticVlasovSubterms.communication` records declared communication needs.
- `StaticVlasovDiagnostics` records subterms, math primitive names, and whether
  `dfdvp` or `dfdphi` were supplied by the caller.

Field-coupled coefficients:

`build_static_vlasov_field_coefficient` interpolates one named field from
`KineticTermInputs.fields` onto the kinetic mesh using:

- `static_arrays["field_interp_indices"]`
- `static_arrays["field_interp_weights"]`

The interpolation is delegated to `math_ops.interpolation.weighted_gather_sum`.
The kinetic layer only chooses the field name and expands the result so it can
broadcast against distribution-shaped RHS arrays.

The optional `field_vp_advection` subterm is enabled by `StaticVlasovPlan`:

- `field_vp_advection_field`

The transitional key-based path also supports:

- `static_arrays["field_vp_advection_field"]`

For example, setting it to `"phi"` interpolates `fields["phi"]` and uses that
coefficient in a parallel-velocity advection contribution. The same `dfdvp`
provided to `build_static_vlasov_rhs` is reused for this subterm.

Production full static Vlasov terms (Arakawa bracket, curvature/mirror/flutter
drifts, parallel FCI streaming, hyperdiffusion, and buffer damping) live in
`kinetic/static_{operator,geometry,field_terms,species_kernel,plane_kernels}.py`
and are lowered to native JAX Pallas-Triton GPU kernels under
`backend/jax/kinetic_pallas/`.

## Collision

Requires no field input in the current contract.

Expected math primitives:

- quadrature
- reductions

Package layout:

- `contract.py`: term declaration, plan, subterm flags, diagnostics
- `builder.py`: `build_collision_rhs`
- `relaxation.py`: relaxation subterm

Production BGK moment reductions and multi-species relaxation live in
`kinetic/collision_operator.py` and `kinetic/velocity_space.py`.

Implemented subterms:

- `relaxation`: computes `nu * (target - distribution)`

`CollisionSubterms.communication` records declared communication needs. The
default plan is empty.

`CollisionPlan` is the preferred contract for choosing inputs:

- `include_relaxation`
- `target_name`
- `frequency_name`

The default plan expects:

- `static_arrays["collision_target"]`
- `static_arrays["collision_frequency"]`

The sharded RK real-field-stage smoke test includes a nonzero relaxation
variant. It keeps static Vlasov zero, runs the real Ohm adapter and HYPRE field
stage, and verifies the typed collision contribution and full-RHS composition
inside the runtime lifecycle.

Architecture tests enforce this boundary:

- `contract.py` cannot import `math_ops`
- `builder.py` cannot import `math_ops`
- `relaxation.py` cannot import `math_ops`, runtime, or field solver modules
- `builder.py`, `relaxation.py`, and `contract.py` have explicit line-count
  budgets

## Induction

Requires `epar`.

Expected math primitives:

- stencils

Package layout:

- `contract.py`: term declaration, plan, subterm flags, diagnostics
- `builder.py`: `build_induction_rhs`
- `epar.py`: parallel-electric-field induction subterm and broadcast helper

Implemented subterms:

- `epar`: computes `epar_coefficient * epar`

`InductionSubterms.communication` records declared communication needs. The
default plan is empty.

`InductionPlan` is the preferred contract for choosing inputs:

- `include_epar`
- `field_name`
- `coefficient_name`

The default plan expects:

- `fields["epar"]`
- `static_arrays["epar_coefficient"]`

The `epar` field is expanded only enough to broadcast against the distribution
rank. The kinetic term owns the physical input names and contribution sign; any
future derivative or interpolation work must be delegated to `math_ops` rather
than embedded in the builder.

Diagnostics:

- `InductionSubterms` records enabled subterms.
- `InductionDiagnostics` records subterms, math primitive names, selected field
  name, and selected coefficient name.

Architecture tests enforce this boundary:

- `contract.py` cannot import `math_ops`
- `builder.py` cannot import `math_ops`
- `epar.py` cannot import `math_ops`, runtime, or field-solver modules
- `builder.py`, `epar.py`, and `contract.py` have explicit line-count budgets

## Implementation Rule

Do not add sharding branches, runtime events, field solves, or RK loops to term
modules. Those belong in separate layers.
