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
- HYPRE solves or field-equation assembly
- RK stage scheduling
- sharding collectives
- backend lowering
- observer/runtime events

## Package Surface

The package contains both the declarative term contracts and the production
JAX Vlasov/BGK operators:

- Term contracts and builders (`kinetic/types.py`, `kinetic/rhs.py`,
  `kinetic/pre_dynamic.py`, `kinetic/dynamic.py`, `kinetic/terms/`):
  `KineticTermRequest`, `KineticTermInputs`, `KineticTermResult`,
  `KineticRHSComponents`, `StaticVlasovPlan`, `CollisionPlan`, `InductionPlan`,
  and stage composition helpers (`build_pre_dynamic_kinetic_rhs`,
  `build_dynamic_kinetic_rhs`, `combine_*`, `finish_rhs_with_dynamic`).
- Production static Vlasov kernels (`kinetic/static_operator.py`,
  `kinetic/static_geometry.py`, `kinetic/static_field_terms.py`,
  `kinetic/static_species_kernel.py`, `kinetic/static_plane_kernels.py`,
  `kinetic/_stencils.py`): 4th-order FCI parallel stencils (native and
  skew-symmetric), Arakawa Poisson bracket, hyperdiffusion, and buffer damping.
- Production BGK collision operator (`kinetic/collision_operator.py`,
  `kinetic/velocity_space.py`): multi-species moments, Coulomb logarithm, and
  Maxwellian relaxation.

GPU-accelerated fused kernels lower these same formulas into native JAX
Pallas-Triton kernels under `genejax.backend.jax.kinetic_pallas`.

```text
KineticTermInputs
  -> kinetic.terms.<term package>
  -> math_ops primitives where needed
  -> KineticTermResult
```

Additional physics pieces should be added as small named subterms rather than
as monolithic kernels.
