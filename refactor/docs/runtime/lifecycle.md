# Runtime Lifecycle

The runtime owns execution lifecycle. It should expose lifecycle progress
through events rather than through separate run/profile/memory control flows.

## Planned Lifecycle

```text
resolve case
resolve sharding layout
build static model
allocate initial state
lower operators
compile executable pieces
step runtime
emit final report
```

## Design Rule

Observers may record lifecycle events, but they must not drive lifecycle
transitions.
