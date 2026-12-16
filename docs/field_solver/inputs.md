# Field Inputs

Field inputs are the source buffers consumed by field-equation adapters.

They sit between kinetic data and field-equation requests:

```text
distribution-like data
  -> MaxwellFieldInputs
  -> FieldEquationRequest
  -> solver policy
```

This package does not own the full moments subsystem or the runtime stage
lifecycle.  It owns only the data contract and the first Maxwell-input kernel.

## MaxwellFieldInputs

`MaxwellFieldInputs` contains:

- `co_qn`
- `b_qn`
- `b_amps_law`
- `b_bpar`

The implemented kernel accepts compressed distributions with shape:

```text
(n_phi, n_species, n_mesh, n_vp, n_mu)
```

and structured distributions with shape:

```text
(n_phi, n_species, n_i, n_j, n_vp, n_mu)
```

It computes the five velocity moments needed by the Maxwell sources:

```text
1, vp, vp^2, mu, vp * mu
```

It applies the species and geometry weights (`abs_b`, `curl_normb_y`,
`jacobian / abs_b^2`, `prefac_*`) and masks non-compute points for `b_qn` and
`b_amps_law`.

## OhmInputs

`OhmInputs` contains:

- `lambda_ohm`
- `b_ohm`

Dynamic Ohm buffers can be built by `field_solver/ohm` from a distribution and
pre-dynamic RHS, or wrapped directly when they are precomputed by a future
runtime path.

## Boundaries

The inputs package owns:

- source-buffer records
- Maxwell source reduction from distribution-like arrays
- noncompute masking for field sources
- wrapping precomputed Ohm source buffers

The inputs package does not own:

- field-equation coefficient assembly
- HYPRE / direct solve policy
- RK stage orchestration
- collision/static/dynamic kinetic RHS construction
- sharding collectives
