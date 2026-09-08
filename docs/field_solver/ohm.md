# Ohm Inputs

The Ohm input builder computes dynamic Ohm-law buffers for the field solve
stage:

```text
distribution + pre_dynamic_rhs
  -> d f / d vp
  -> lambda_ohm, b_ohm
  -> OhmInputs
```

It stays inside the field-solver subsystem.  It does not build static,
collision, or dynamic kinetic RHS terms; those are upstream stage concerns.

## Implemented Paths

Two builders are available:

- `build_ohm_inputs_from_distribution`
- `build_ohm_inputs_from_dfdvp`
- `build_ohm_inputs_from_kinetic_pre_dynamic`

The first computes `d f / d vp` internally using the fourth-order centered
parallel-velocity stencil with zero ghost values.  The second accepts a
precomputed derivative, which is useful when a future runtime has already
computed and cached `dfdvp`.

`build_ohm_inputs_from_kinetic_pre_dynamic` is a thin adapter for the typed
kinetic composition record:

```text
distribution + KineticRHSComponents(pre_dynamic=...)
  -> build_ohm_inputs_from_distribution
```

It lives in `field_solver/ohm` so the dependency direction remains
`field_solver -> kinetic`, never `kinetic -> field_solver`.

The covered typed path is:

```text
build_pre_dynamic_kinetic_rhs
  -> KineticRHSComponents(pre_dynamic=...)
  -> build_ohm_inputs_from_kinetic_pre_dynamic
  -> OhmInputs
```

Ohm inputs consume only the pre-dynamic RHS array. Kinetic diagnostics remain on
the kinetic record and are not rewritten by this adapter.

## Formula Shape

The builder reduces over species and velocity axes to produce:

- `lambda_ohm`
- `b_ohm`

It uses the same separated mesh-factor form as the legacy JAX implementation:

```text
base term + prefac_bps * vp curl term
```

Then it applies:

- `abs_b`
- `curl_normb_y`
- `is_compute`
- `not_in_target`

Noncompute target rows set `lambda_ohm = 1`.  Other noncompute rows are zeroed.
`b_ohm` is zeroed on all noncompute rows.

## Boundaries

The Ohm builder owns:

- fourth-order `vp` derivative for `f`
- velocity-space reductions for Ohm buffers
- target and compute masking
- producing `OhmInputs`

The Ohm builder does not own:

- static Vlasov RHS
- collision RHS
- RK stage composition
- sharded halo exchange
- solving the Ohm field equation
