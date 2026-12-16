# State Axes

State records distinguish logical physics axes from physical device placement.

## Canonical Global Axes

```text
distribution: (phi, species, mesh, v_parallel, mu)
fields:       (phi, mesh)
```

`StateAxes.storage` identifies how an array payload is interpreted (`"local"`,
`"global"`, or `"backend"`). In single-device runs (`PhiSpeciesSharding.single_device`),
local and global shapes coincide because every mesh axis has partition size `1`.
In multi-device runs, `DynamicState.sharding_layout` records the active
`ShardingLayout` describing how each physical shard maps back to the global
logical axes.

## State Records (`genejax.state`)

- `DynamicState`: holds the distribution payload, `FieldState` (`phi`, `apar`,
  `bpar`, `epar`), time/step counters, optional `sharding_layout`, and
  auxiliary metadata.
- `FieldState`: bundles the four electromagnetic potentials/fields over
  `(phi, mesh)` (or owned R–Z rows when `RZSharding` is active).
- `LocalArrayView` (`genejax.sharding.views`): wraps an array payload together
  with its `ArrayViewSpec` (logical axis names, global shape, local shape, and
  storage kind) so sharding-aware APIs do not infer placement implicitly from
  tensor rank.
