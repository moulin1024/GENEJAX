# JAX Memory Harness Notes

These notes capture GeneJAX implementation rules for avoiding accidental GPU
memory spikes in JAX runtime paths.  Treat them as a checklist before adding or
changing sharded kernels, precompile logic, profiling code, or output code.

## Core Rules

- Do not execute fake warmup kernels inside `precompile()` when the outputs
  include full distribution-sized arrays.  Use `lower(...).compile()` with
  `jax.ShapeDtypeStruct` inputs instead.
- Preserve sharding on abstract values.  Scalars in distributed JAX can be
  global replicated values; a plain scalar `ShapeDtypeStruct` may be interpreted
  as rank-local.  When abstracting helper scalars such as RK scales, inherit the
  sharding from a matching runtime scalar like `state.time`.
- Do not call `np.asarray`, `jax.device_get`, or `.copy()` on `state.f`,
  `jax_state.f`, or large local shard slices unless the caller is explicitly
  writing a checkpoint or reference artifact.
- Finiteness, checksums, norms, and diagnostics over `f` must reduce on device
  first and transfer only scalar results to host.
- Progress/timing code must not block large tuples that include multiple
  full-size RK buffers unless the block is required for the production schedule.
- Stage barriers in low-memory modes should block scalar diagnostics and
  field-sized warm-start buffers, not every full-distribution RK buffer.
- Keep benchmark/profile convenience checks at the same memory discipline as
  production code; smoke tools are often copied into runtime paths.

## Known Failure Patterns

- `precompile()` executing stage kernels can retain both `accumulated` and
  `previous_df`.  At large shard sizes this adds multiple full `f` buffers before
  any timestep starts.
- `np.asarray(state.f[start:stop])` in final checks materializes an entire local
  shard on host and may also trigger extra device allocation.
- Abstract scalar arguments without sharding can fail under multi-host JAX:
  `state.time` may be replicated across all devices while a new scalar abstract
  value is rank-local.
- `from_jax_state()` materializes the full distribution.  It is appropriate for
  checkpoint writes, but not for routine diagnostics or timing summaries.

## Implementation Checklist

- For every new `precompile` path, confirm it compiles from abstract inputs and
  does not execute full-size outputs.
- For every host conversion, identify the array shape.  If it includes
  `(phi, sp, mesh, vp, mu)`, replace it with a device-side reduction unless the
  purpose is checkpoint output.
- For distributed scalar arguments to `.lower()`, verify sharding compatibility
  with existing scalar state values.
- For sharded run/profile reports, include shapes and scalar summaries, not
  array payloads.
- Run the relevant smoke test at the largest local shard size available before
  assuming a memory optimization is safe.

## Useful Search Patterns

```bash
rg -n "precompile|block_until_ready|device_get|np\\.asarray|from_jax_state|state\\.f\\[" src/genejax tools
rg -n "accumulated|previous_df|derivative|_state_plus_df" src/genejax/jax/integrator.py
```

When a match is legitimate, the surrounding code should make the reason clear:
checkpoint output, explicit reference comparison, or scalar-only device
reduction.
