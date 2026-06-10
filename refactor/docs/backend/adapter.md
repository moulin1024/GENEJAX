# Backend Adapter Contract

Backend adapters are the final contract before real communication.

## Protocol

`CommunicationAdapter` declares:

- `exchange_halo(action)`
- `reduce(action)`
- `gather(action)`
- `broadcast(action)`

Each method receives a `LoweredCommunicationAction` and returns a
`CommunicationAdapterResult`.

## Capability Checks

`supports_action(...)` and `require_action_support(...)` centralize capability
checking. Unsupported actions raise `UnsupportedCommunicationAction`.

This prevents every backend path from inventing its own error handling.

## Current Adapters

`FakeCommunicationAdapter` validates capabilities and returns metadata-only
results. It does not move data.

`LocalCommunicationAdapter` is the first payload-transforming adapter. It uses
in-memory `numpy` arrays to gather rank-local arrays into a global array,
broadcast global arrays back to rank-indexed records, build clipped halo
views, and run simple axis reductions.

`JaxCommunicationAdapter` is the first JAX payload prototype. It lazily imports
JAX inside data-movement calls and returns backend arrays for gather,
broadcast, clipped halos, and simple reductions. It does not perform real
cross-device collectives yet.

`apply_communication_results(...)` converts adapter results into
`AppliedCommunicationContext`, the stage-facing record used outside the backend
package.

## Boundary

Real communication prototypes should implement this adapter contract instead
of changing runtime, state, stage, or physics code.
