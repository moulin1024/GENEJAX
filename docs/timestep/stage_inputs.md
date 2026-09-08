# Stage Input Builder

`timestep.stage_inputs` converts model/state context records into
`KineticFieldStageInputs`.

It is intentionally outside `model` because the output type belongs to
`timestep.stage`.

```text
StageContext
  -> build_kinetic_field_stage_inputs
  -> KineticFieldStageInputs
```

## Inputs

The builder consumes:

- `StageContext.static_model`
- `StageContext.state`

From `DynamicState` it reads:

- `distribution`
- `fields`
- optional `sharding_layout`

From `StaticModel` it reads:

- `kinetic_static_arrays`
- `ohm_arrays`
- `field_inputs_static`
- `field_static`
- `field_caches`
- `field_solver_placement`
- `policies["field"]`
- `policies["field_initial_guess"]`
- optional `sharding_layout`

## Sharding Layout

`StageContext` resolves the stage-visible sharding layout before the builder
runs. The layout may come from:

- `StageContext.sharding_layout`
- `DynamicState.sharding_layout`
- `StaticModel.sharding_layout`

If more than one source is present, all layouts must be structurally
consistent. Conflicting layouts are rejected before `KineticFieldStageInputs`
is built.

The builder passes the resolved layout through as
`KineticFieldStageInputs.sharding_layout`. It does not repartition arrays,
perform halo exchange, or call backend collectives.

`field_solver_placement` is passed through to the field solver. It describes
local versus delegated field-solver assignment and does not execute data
movement.

## Kinetic Static Arrays

`kinetic_static_arrays` may be grouped:

```text
static_model.kinetic_static_arrays["static"]
static_model.kinetic_static_arrays["collision"]
static_model.kinetic_static_arrays["induction"]
```

When a group is missing, the full mapping is passed through. This keeps early
fixtures concise while allowing production builders to split static arrays by
term ownership.

## Overlays

`StageInputOverlays` provides explicit per-stage overrides:

```text
StageInputOverlays.static_arrays["static"]
StageInputOverlays.static_arrays["collision"]
StageInputOverlays.static_arrays["induction"]
StageInputOverlays.fields
StageInputOverlays.communication_plan
StageInputOverlays.applied_communication
StageInputOverlays.static_vlasov_plan
StageInputOverlays.collision_plan
StageInputOverlays.induction_plan
```

Static-array overlays replace the selected term's static-array mapping. This is
intended for state-dependent arrays such as collision targets or predictor
coefficients. Field overlays are merged on top of fields carried by
`DynamicState`.

The builder does not compute overlay values. Callers construct overlays from
the current state, predictor, or stage policy and pass them into the builder.

The communication plan is built from four sources:

- kinetic plans stored in `StaticModel.plans`
- field-solver placement requirements
- `RuntimeShardContext.communication_plan`
- `StageInputOverlays.communication_plan`

Plan overlays such as `static_vlasov_plan`, `collision_plan`, and
`induction_plan` override the corresponding `StaticModel.plans` entry for one
stage. The builder does not execute communication.

`applied_communication` is different: it contains results that were already
executed by the backend. The builder interprets those typed results at the
stage boundary:

- halo-visible distribution payloads feed static Vlasov inputs for the current
  rank
- reductions are exposed through `static_arrays["communication:<axis>:<op>"]`
  and `static_arrays["communication_reductions"]`
- broadcast field payloads override fields for the current rank, so induction
  consumes returned global field data through the normal field mapping

The original `DynamicState` is not mutated.

## Dependency Direction

Allowed direct dependencies:

- `model`
- `state`
- `sharding`
- `kinetic`
- `timestep.stage`

Forbidden direct dependencies:

- `field_solver`
- `runtime`
- `backend`
- `cli`

The builder may prepare inputs for the field-solver stage, but it must not run
field solves or import field-solver implementation modules.
