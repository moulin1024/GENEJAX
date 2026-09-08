# Solver Policies

Solver policies select algorithms for equation requests without changing the
physics operator contract.

## Policy Examples

- direct
- multigrid
- matrix-free

## Design Rule

Solver policy records should describe solver choice and tolerances. They should
not also encode sharding layout, timestep fusion, or profiling behavior.

## Open Questions

- How are tolerances represented?
- Which solver diagnostics are stable across backends?
- How does solver capability validation interact with runtime layout?
