# sharding

Owns global axes, requested partitioning, resolved layouts, shard ranges, halos,
and collective requirements.

Allowed responsibilities:

- `ShardingSpec` contract
- `RuntimeLayout` contract
- axis names and partition counts
- local shard identity and communication requirements

Forbidden responsibilities:

- physics algorithms
- solver algorithms
- backend-specific compilation
- importing legacy `genejax`
