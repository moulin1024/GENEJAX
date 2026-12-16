# sharding

Owns global axes, requested partitioning, resolved layouts, shard ranges, halos,
and collective requirements.

Allowed responsibilities:

- `ShardingSpec` contract
- `RuntimeLayout` contract
- axis names and partition counts
- local shard identity and communication requirements
- backend-neutral layout summaries for runtime reports

Forbidden responsibilities:

- physics algorithms
- solver algorithms
- backend-specific compilation
- importing legacy `genejax`

Current records:

- `AxisPartition`: global size, owned local range, halo width
- `ShardingLayout`: resolved local process layout (single-device and multi-axis Cartesian via `resolve_sharding_layout`, attached to `PhiSpeciesSharding` / `RZSharding`)
- `ShardedArraySpec`: logical array shape contract derived from a layout
