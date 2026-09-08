# Kinetic

`kinetic` owns physics-level kinetic RHS terms and their composition.

It sits above `math_ops` and below timestep/runtime orchestration:

```text
math_ops
  -> kinetic terms
  -> kinetic RHS composition
  -> timestep/runtime
```

## Responsibilities

- declare kinetic physics terms
- state required field inputs for each term
- compose already-built RHS components
- expose records for stage composition

## Non-Responsibilities

- field solves
- GMG or field-equation assembly
- RK stage scheduling
- sharding collectives
- backend lowering
- observer/runtime events

## Current Skeleton

The package contains:

- `KineticTermRequest`
- `KineticTermInputs`
- `KineticTermResult`
- `KineticRHSComponents`
- `KineticPreDynamicDiagnostics`
- `KineticDynamicDiagnostics`
- `KineticFullDiagnostics`
- `StaticVlasovPlan`
- `StaticVlasovSubterms`
- `StaticVlasovDiagnostics`
- `CollisionPlan`
- `CollisionSubterms`
- `CollisionDiagnostics`
- `InductionPlan`
- `InductionSubterms`
- `InductionDiagnostics`
- `build_pre_dynamic_kinetic_rhs`
- `build_dynamic_kinetic_rhs`
- `build_full_kinetic_rhs`
- `combine_pre_dynamic_rhs`
- `combine_pre_dynamic_terms`
- `combine_dynamic_terms`
- `combine_full_kinetic_terms`
- `finish_rhs_with_dynamic`
- executable `static_vlasov` `vp_advection`, `phi_advection`, and
  `field_vp_advection` subterms
- `static_vlasov` field-coupled coefficient interpolation helper
- executable `collision` relaxation subterm
- executable `induction` parallel-electric-field subterm

The full production static Vlasov and collision operators have not been
migrated yet.  The implemented subterms establish the intended pattern:

```text
KineticTermInputs
  -> kinetic.terms.<term package>
  -> math_ops primitives where needed
  -> KineticTermResult
```

Additional physics pieces should be added as small named subterms rather than
as monolithic kernels.
