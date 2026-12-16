# backend

Owns lowering backend-neutral contracts (`GyrokineticRhsOperator`, `ShardingLayout`,
`ExecutionPolicies`) into executable implementations.

Allowed responsibilities:

- define backend-neutral lowering protocols (`LoweredStageBundle`, `FieldBridge`, `ResidualRegister`)
- map operators, unified layouts (`PhiSpeciesSharding` / `RZSharding`, with single-device as a 1-partition layout), and policies to executable JAX kernels
- resolve and validate `operator.communication` against the active layout (`resolve_operator_communication`)
- isolate backend-specific dependencies (JAX compilation, `shard_map`, native Pallas-Triton GPU kinetic kernels, HYPRE XLA FFI)

Forbidden responsibilities:

- command-line parsing
- external file formats
- changing physics operator meaning
- importing legacy `genejax`
