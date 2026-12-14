# Field Equation Adapters

Field equation adapters translate physics-specific coefficient rules into the
generic field-solver request contract.

They do not run HYPRE, choose a solver policy, allocate runtime state, or know
about sharding placement.

The upstream source buffers are defined in `field_solver/inputs`.

## Implemented Equations

The first adapter slice covers the legacy field-equation coefficient rules for:

- quasineutrality
- Ampere
- Ohm

The common output is a `FieldEquationRequest`:

```text
equation
coeffs
rhs
diag
level_operators
```

This request is consumed by the direct verification oracle and validation
helpers, while HYPRE reads the same static caches directly for GPU/CPU CSR assembly.

## Static Caches

`build_field_equation_caches` computes equation-specific static levels from:

- `jacobian`
- `not_in_target`
- `rho_over_l`
- `static.field_solver_arrays["levels"]`

The cache mirrors the legacy formulas:

- quasineutrality:
  - `xi = 1 / jacobian` outside target rows
  - `lambda = 1` on target rows
- Ampere:
  - `xi = rho_over_l^2 / jacobian` outside target rows
  - `lambda = 1` on target rows
  - full operator hierarchy is static
- Ohm:
  - `xi = rho_over_l^2 / jacobian` outside target rows
  - `lambda` remains a dynamic input

## Assembly Boundary

The adapter layer owns:

- restricting full-point `co` levels
- restricting inner-row `xi` and `lambda` levels
- assembling RHS boundary rows
- building `FieldEquationRequest`

The adapter layer does not own:

- HYPRE/Krylov/BoomerAMG solver execution
- runtime lifecycle
- Maxwell or Ohm source-buffer construction
- device sharding

## Files

- `field_solver/equations/types.py`: request and cache records
- `field_solver/equations/coefficients.py`: coefficient formulas and level restriction
- `field_solver/equations/assembly.py`: request assembly

The source package has an architecture test that rejects direct imports from
legacy `genejax`.
