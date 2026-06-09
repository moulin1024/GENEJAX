# Backend Lowering

Backend lowering turns backend-neutral contracts into executable
implementations.

## Inputs

- physics operators
- runtime layout
- solver policies
- timestep policies
- diagnostics policies

## Outputs

- executable operator implementations
- compile reports
- backend capability reports

## Boundary

Backend lowering owns backend-specific details. Physics operators should not
know about JIT, device meshes, partition specs, or backend kernels.
