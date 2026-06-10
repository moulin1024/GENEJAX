# Collectives And Halos

Collectives and halos belong to the sharding/lowering boundary, not to physics
operator APIs.

## Responsibilities

- named reductions over partitioned axes
- halo exchange requirements
- all-gather or scatter requirements
- collective capability checks for a backend

## Current Contract

`sharding.requirements` defines declaration records for halo, reduction, and
gather requirements. These records are pure data. They do not execute
communication.

## Design Rule

If a physics operator needs communication, it should declare a requirement in a
backend-neutral form. Backend lowering decides how to execute it.

## Open Questions

- Which operators require phi halos?
- Which reductions cross species or velocity partitions?
- Which requirements should be attached to stage inputs versus operator
  definitions?
