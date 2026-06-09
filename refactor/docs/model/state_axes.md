# State Axes

This page will define the global, local, and backend-distributed state layouts.

## Initial Global Axes

```text
distribution: phi, species, mesh, v_parallel, mu
fields:       phi, mesh
```

## Required Decisions

- Which axes are semantically global for all operators?
- Which axis metadata travels with every state object?
- How are local shard arrays named differently from global arrays?
- How are backend-distributed arrays represented in documentation?

## Placeholder Contract

All future state contracts must explicitly say whether an API accepts:

- global logical arrays
- local physical shard arrays
- backend-distributed arrays
