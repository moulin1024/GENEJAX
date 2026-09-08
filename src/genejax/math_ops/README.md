# Math Ops

Pure mathematical array operators live here.

This package must not know about gyrokinetic physics, field equations, runtime
stages, sharding, or JAX lowering.  It owns reusable numerical primitives such
as finite differences, quadrature, reductions, interpolation, compressed layout
conversion, and gather/scatter patterns.

Physics packages may call `math_ops`; `math_ops` may not call physics packages.
