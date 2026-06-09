# Goals

The refactor is a standalone GeneJAX implementation. It is not a compatibility
layer over the existing `src/genejax` package.

## Goals

- Build a compact production runtime before adding diagnostic variants.
- Make sharding a top-level contract before state allocation.
- Keep command-line tools thin.
- Keep profile, memory, output, and production execution on one runtime path.
- Separate physics operators from backend lowering.
- Validate behavior against legacy GeneJAX without importing it.
- Reach documentation-site quality before implementation begins.

## Non-Goals

- No direct port of historical module structure.
- No `genejax` imports inside the standalone implementation.
- No serial-first runtime that is parallelized later.
- No function-family expansion for execution variants.
- No broad solver matrix before the first vertical slice is defined.

## Success Criteria

The design succeeds when an implementer can read this site and know:

- which package owns each responsibility
- where each variation axis belongs
- how data flows through the runtime
- how sharding participates in every phase
- how legacy output will be used for validation
- which questions remain unresolved
