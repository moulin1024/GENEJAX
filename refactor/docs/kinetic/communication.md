# Kinetic Communication

Kinetic term communication is a declaration channel. It records what a term
needs from sharded execution, not how that communication is performed.

## Contract

Each kinetic subterm contract carries a `CommunicationPlan`:

- `StaticVlasovSubterms.communication`
- `CollisionSubterms.communication`
- `InductionSubterms.communication`

The default plan is empty, but typed plans can declare communication:

- `StaticVlasovPlan(include_phi_advection=True)` declares a clipped `phi` halo
  requirement.
- `CollisionPlan(target_name="communication:<axis>:<op>")` declares the matching
  reduction requirement.
- `InductionPlan` does not declare backend communication; field-solver placement
  owns field gather/broadcast boundaries.

Kinetic builders do not execute communication. Executed backend results enter
through `AppliedCommunicationContext`, which the timestep stage-input builder
translates into ordinary `KineticTermInputs`.

`TermCommunication` groups plans by kinetic term family:

- `static_vlasov`
- `collision`
- `induction`

`combine_kinetic_term_communication(...)` accepts term communication groups,
subterm records, or direct `CommunicationPlan` records and returns one ordered
deduplicated plan.

## Boundary

The kinetic layer may import backend-neutral records from
`sharding.requirements`. It must not import backend, runtime, IO, or CLI modules
to satisfy communication requirements.

Backend lowering is responsible for turning declarations into collectives,
halo exchange, gathers, or no-ops for single-process layouts.

## Consumption Boundary

Physics terms consume communication indirectly:

- static Vlasov reads a halo-visible distribution when the stage input builder
  provides one
- collision can consume named reduction outputs through explicit static-array
  keys such as `communication:phi:sum`
- induction reads broadcast/global fields through the ordinary `fields` mapping

No kinetic term imports backend or runtime to access these values.
