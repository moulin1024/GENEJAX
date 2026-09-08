# Math Primitives

The first implemented primitives are the pure array helpers that were originally
local to the field-solver source builders.

## Stencils

`StencilSpec` describes axis, order, and boundary treatment.

Implemented:

- `centered_periodic_derivative_4th`
- `centered_vp_derivative_4th`

`centered_vp_derivative_4th` uses a fourth-order centered stencil along the
parallel-velocity axis with zero ghost values. `centered_periodic_derivative_4th`
uses the same fourth-order weights with periodic wrapping along a caller-chosen
axis. These are mathematical stencils; field solver and kinetic modules attach
physical meaning outside this layer.

## Reductions

`ReductionSpec` describes axes and a weight name.

Physics packages should express reductions through math contracts, then attach
domain meaning in their own layer.

Implemented:

- `reduce_species_velocity`

This reduces species, `vp`, and `mu` axes while preserving plane and mesh axes.

## Quadrature

`QuadratureSpec` describes quadrature axes and weight names.

Velocity-space moment implementations should use this layer instead of
duplicating ad hoc `einsum` formulas inside physics terms.

Implemented:

- `velocity_area_weights`
- `field_moment_weights`
- `field_velocity_moments`

## Interpolation

`InterpolationSpec` describes source and target axes plus interpolation method.
Mesh and geometry code may provide data, but interpolation as an array operation
belongs here once its backend-neutral contract is clear.

Implemented:

- `gather_by_indices`
- `weighted_gather_sum`

These functions gather array values by integer indices and optionally reduce
the gathered stencil with interpolation weights. They do not know whether the
source array is `phi`, `apar`, `bpar`, geometry, or any other physical field.

## Layout

`TileScatterSpec` describes how compressed mesh-aligned arrays are scattered
into a two-dimensional structured tile.

Implemented:

- `scatter_compressed_to_tile`
- `mesh_array_to_tile`

These functions are pure array-layout conversions. They know about local tile
indices, but they do not know whether the values are geometry coefficients,
masks, field-equation sources, or kinetic state. Field-solver modules keep only
thin wrappers that validate the metadata they need and then call this layer.
