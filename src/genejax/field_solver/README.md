# Field Solver

This package owns field-equation linear solves for the standalone solver.

The first implemented slice is a matrix-free geometric multigrid solver for
compressed two-dimensional field meshes.  It is intentionally independent from
the runtime workflow so that quasineutrality, Ampere, and Ohm equations can
share the same solver contract later.

## Native phi/species Maxwell placement

For native `phi_species` execution with exactly two species partitions, the
Maxwell batch's leading equation axis is assigned to the species mesh axis:
group 0 solves quasineutrality and group 1 solves Ampere. Its second axis retains
phi partitioning. Both equations still use the moments of both species; this
placement changes work ownership, not the equations or their source terms.

The GMG hierarchy, Krylov convergence criteria, warm starts, boundary conditions,
and existing diagnostics are unchanged. The solved fields are shared across
the species groups for subsequent kinetic work. One-species-partition layouts
and other execution modes retain the original Maxwell runner. Ohm is unchanged.
