# Architecture Tests

Architecture tests should enforce design boundaries before numerical code grows.

## First Tests To Add In Phase 1

- no legacy `genejax` imports
- package dependency direction
- no backend imports from model/operator contracts
- no CLI imports from runtime internals
- runtime events remain JSON-serializable
- state axes and sharding layout invariants are explicit

## Design Rule

These tests should protect boundaries. They should not encode toy numerical
behavior from the design-only phase.
