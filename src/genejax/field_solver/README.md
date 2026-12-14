# Field Solver

This package owns field-equation linear solves for the standalone solver.

Production solves use HYPRE (PCG + BoomerAMG) bound through XLA FFI for
compressed two-dimensional field meshes, with a small SciPy banded direct
solver retained as an exact verification oracle for small-mesh tests.

## Native phi/species Maxwell placement

For native `phi_species` execution with exactly two species partitions, the
Maxwell batch's leading equation axis is assigned to the species mesh axis:
group 0 solves quasineutrality and group 1 solves Ampere. Its second axis retains
phi partitioning. Both equations still use the moments of both species; this
placement changes work ownership, not the equations or their source terms.

The HYPRE solver contract, Krylov convergence criteria, warm starts, boundary conditions,
and existing diagnostics are unchanged. The solved fields are shared across
the species groups for subsequent kinetic work. One-species-partition layouts
and other execution modes retain the original Maxwell runner. Ohm is unchanged.
