# timestep

Owns time integration composition.

Allowed responsibilities:

- RK stage structure
- state update formulas
- step diagnostics aggregation vocabulary
- fusion policy names without backend lowering

Forbidden responsibilities:

- field solver implementations
- collision kernels
- output/profile/memory observers
- sharding-specific algorithm copies
- importing legacy `genejax`
