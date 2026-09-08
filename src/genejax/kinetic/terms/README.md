# Kinetic Terms

Physics-specific kinetic terms live here.

Each term should declare what fields and mathematical primitives it needs, then
call `math_ops` for the actual array math.  Term modules must not implement
runtime stage loops, sharding collectives, backend lowering, or field solves.

