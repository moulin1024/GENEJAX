# state

Owns the dynamic global-state contract.

The first documented axes are:

```text
distribution: phi, species, mesh, v_parallel, mu
fields:       phi, mesh
```

Allowed responsibilities:

- global state field names
- local shard state vocabulary
- explicit distinction between global, local, and backend-distributed storage

Forbidden responsibilities:

- time integration algorithms
- output writing
- backend lowering
- importing legacy `genejax`
