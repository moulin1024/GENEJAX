# Field Solver

This package owns field-equation linear solves for the standalone refactor.

The first implemented slice is a matrix-free geometric multigrid solver for
compressed two-dimensional field meshes.  It is intentionally independent from
the runtime workflow so that quasineutrality, Ampere, and Ohm equations can
share the same solver contract later.

