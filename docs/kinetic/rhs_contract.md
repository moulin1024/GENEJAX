# Kinetic RHS Contract

The RHS contract separates term construction from term composition.

## Components

`KineticTermInputs` contains:

- `distribution`
- `fields`
- `static_arrays`
- `parameters`

`KineticTermResult` contains:

- `rhs`
- `diagnostics`

Term results are deliberately small. `diagnostics` should be a typed
term-specific record, not a free-form dictionary. Term results do not carry
runtime events, solver requests, backend handles, or sharding plans.

`KineticRHSComponents` has:

- `static`
- `collision`
- `pre_dynamic`
- `dynamic`
- `total`
- `diagnostics`

`KineticPreDynamicDiagnostics` has:

- `static`
- `collision`

`KineticDynamicDiagnostics` has:

- `induction`

`KineticFullDiagnostics` has:

- `pre_dynamic`
- `dynamic`

## Composition

Pre-dynamic RHS:

```text
pre_dynamic = static + collision
```

There are two composition entry points:

- `combine_pre_dynamic_rhs(static_rhs, collision_rhs)` keeps the legacy
  array-only contract.
- `combine_pre_dynamic_terms(static_result, collision_result)` composes
  `KineticTermResult` records and preserves term diagnostics in
  `KineticPreDynamicDiagnostics`.

`build_pre_dynamic_kinetic_rhs` is the typed kinetic-level builder:

```text
static inputs + collision inputs + plans
  -> build_static_vlasov_rhs
  -> build_collision_rhs
  -> combine_pre_dynamic_terms
  -> KineticRHSComponents(pre_dynamic=...)
```

It is orchestration inside the kinetic layer only. It does not solve fields,
schedule RK stages, lower to a backend, or choose sharding.

Dynamic RHS:

```text
dynamic = induction
```

The typed dynamic composition entry point is:

- `combine_dynamic_terms(induction_result)` composes a dynamic
  `KineticRHSComponents` record and preserves induction diagnostics in
  `KineticDynamicDiagnostics`.

`build_dynamic_kinetic_rhs` is the typed kinetic-level builder:

```text
induction inputs + plan
  -> build_induction_rhs
  -> combine_dynamic_terms
  -> KineticRHSComponents(dynamic=...)
```

Final RHS:

```text
total = pre_dynamic + dynamic
```

The typed final composition entry point is:

- `combine_full_kinetic_terms(pre_dynamic, dynamic)` composes a total
  `KineticRHSComponents` record and preserves nested diagnostics in
  `KineticFullDiagnostics`.

`build_full_kinetic_rhs` is the typed kinetic-level builder:

```text
static inputs + collision inputs + induction inputs + plans
  -> build_pre_dynamic_kinetic_rhs
  -> build_dynamic_kinetic_rhs
  -> combine_full_kinetic_terms
  -> KineticRHSComponents(total=...)
```

The array-only `finish_rhs_with_dynamic(pre_dynamic_rhs, dynamic_rhs)` remains
as a compatibility helper for already-built arrays. It does not know how static
Vlasov, collision, or induction terms are computed.

The first executable dynamic induction subterm follows this boundary:

```text
fields["epar"] + static_arrays["epar_coefficient"]
  -> epar_coefficient * epar
```

`InductionPlan` selects the field and coefficient names. `InductionDiagnostics`
records the active subterms and selected input names. `build_dynamic_kinetic_rhs`
and `build_full_kinetic_rhs` now preserve those diagnostics through typed
dynamic and total RHS composition.

Typed pre-dynamic records can feed Ohm inputs through
`field_solver.ohm.build_ohm_inputs_from_kinetic_pre_dynamic`. That adapter lives
in the field-solver subsystem to preserve the dependency direction:

```text
field_solver -> kinetic
```

`kinetic` must not import field-solver modules.

The Ohm adapter consumes `KineticRHSComponents.pre_dynamic`. It does not mutate
or reinterpret `KineticPreDynamicDiagnostics`; those diagnostics remain owned by
the kinetic side of the workflow.

The first executable collision subterm follows this boundary:

```text
distribution + collision_target + collision_frequency
  -> collision_frequency * (collision_target - distribution)
```

`CollisionPlan` selects the static-array names for target and frequency.
`CollisionDiagnostics` records the active subterms and selected input names.

## Boundary

Term builders may use `math_ops` and domain records. Stage orchestration calls
term builders and combines the results. Runtime chooses backend lowering and
sharding layout.

The first executable static Vlasov subterms follow this boundary:

```text
distribution + static_arrays["vp"] + static_arrays["vp_advection"]
  -> -vp_advection * d distribution / d vp

distribution + static_arrays["dphi"] + static_arrays["phi_advection"]
  -> -phi_advection * d distribution / d phi

fields[field_name] + interpolation indices/weights + d distribution / d vp
  -> -interpolated(field_name) * d distribution / d vp
```

The derivatives are owned by `math_ops.stencils`; the kinetic term owns only the
physics meaning and the sign/contraction of each contribution.

Static Vlasov diagnostics use:

- `StaticVlasovPlan`: explicit subterm selection for `build_static_vlasov_rhs`
- `StaticVlasovSubterms`: boolean flags for enabled subterms plus stable active
  names
- `StaticVlasovDiagnostics`: subterms, math primitive names, and whether
  precomputed derivatives were reused

`StaticVlasovPlan` is preferred over key-based autodetection. The key-based path
exists only to keep incremental migration convenient while the full static
Vlasov operator is still being split into subterms.

Field-coupled static Vlasov coefficients are built in two layers:

```text
fields[field_name] + interpolation indices/weights
  -> math_ops.interpolation.weighted_gather_sum
  -> kinetic broadcastable coefficient
  -> optional field_vp_advection RHS contribution
```

The interpolation primitive has no field semantics. Static Vlasov assigns the
physical meaning by choosing the field name and where the coefficient is used.
