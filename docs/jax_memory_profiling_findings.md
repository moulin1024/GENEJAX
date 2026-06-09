# JAX Memory Profiling Findings

This note records the memory-profiling conclusions from the GPU runtime work
on the TCV case.  It is a performance engineering note, not a physics audit.
The main lesson is that the important quantity is often the XLA executable live
range, not the process-level GPU allocation reported by `nvidia-smi`.

For implementation-time guardrails, also see
[`jax_memory_harness_notes.md`](jax_memory_harness_notes.md).

## Reference Setup

Representative commands:

```bash
genejax.profile params_in.txt \
  --field-solver multigrid \
  --gmg-presweeps 4 \
  --gmg-postsweeps 4 \
  --gmg-coarsest-sweeps 8
```

```bash
genejax.memory params_in.txt \
  --field-solver multigrid \
  --gmg-presweeps 4 \
  --gmg-postsweeps 4 \
  --gmg-coarsest-sweeps 8 \
  --steps 2 \
  --warmup-steps 1 \
  --output memory_lowmem.json \
  --no-keep-samples
```

`genejax.run` and `genejax.profile` now default to:

```text
--jit-mode stage-fused-lowmem
```

`genejax.memory` now defaults to:

```text
--mode stage-fused-lowmem-production
```

The older `fused`, `stage-fused`, `sectioned`, `production`,
`stage-fused-production`, and `sectioned-production` modes are retained as
diagnostic/archive paths.

## Observed Failure Mode

On an A100 40 GB, a fully fused production step can fail even when the device
appears mostly empty before the run:

```text
gpu[0]: name=NVIDIA A100-SXM4-40GB total=40960 MiB free ~= 40441 MiB
RESOURCE_EXHAUSTED: Out of memory while trying to allocate 16.52 GiB
```

Changing the allocator to `cuda_malloc_async` did not fix the failure:

```bash
TF_GPU_ALLOCATOR=cuda_malloc_async genejax.profile ...
```

This means the limiting factor was not simply allocator fragmentation.  The
full fused executable was keeping too many large arrays live at once.

XLA also reported rematerialization pressure in larger runs:

```text
Can't reduce memory use below 17.23GiB by rematerialization;
only reduced to 19.86GiB, down from 22.09GiB originally
```

That warning is more informative than `nvidia-smi` for this problem: it is
about the compiled executable's internal buffer schedule and live range.

## Process Memory Is Not Executable Live Memory

The memory profiler reports process-level GPU allocation, for example:

```text
peak GPU process ~= 30.8 GiB
peak GPU total   ~= 30.9 GiB
```

This is not the same as the peak live memory needed by one fused executable.
JAX/XLA may keep allocator pools, compiled artifacts, and reusable buffers
reserved after a step.  Therefore a high process allocation does not by itself
mean the current kernel is close to OOM.

The key comparison was:

- full/stage fused: lower or similar process-level memory in some cases, but
  XLA rematerialization warnings and much worse runtime for large velocity
  grids;
- `stage-fused-lowmem`: similar or even higher process-level memory, but no
  rematerialization warning and much better production runtime.

So the useful target is reducing large-array live range inside compiled
executables, not minimizing the final allocator pool size.

## JIT Mode Findings

### Full Fused

Full fused execution gives the fastest small-case path when it fits cleanly,
but it is fragile for large velocity grids.  It can implicitly fuse RK stage
state construction, RHS work, field solves, Ohm solves, and RK accumulation
into a schedule with too many large arrays live.

For larger velocity-space cases, this mode can trigger XLA rematerialization
and severe runtime degradation or OOM.

### Sectioned

Sectioned execution is useful for profiling because it makes memory and timing
boundaries visible.  It is not a production mode on GPU.

One observed comparison for a moderate case:

```text
sectioned: measured_step_1 ~= 14.47 s
fused:     measured_step_1 ~= 0.824 s
```

The slowdown comes from breaking too much device work into separately
dispatched sections.  This mode should remain a diagnostic tool.

### Stage Fused

Stage-fused execution avoids one full-step fused executable, but still lets
each stage carry large arrays through stage-local work.  On larger cases it
still showed long compile/warmup time and XLA memory-pressure warnings.

Example larger case:

```text
shape = (32, 2, 5194, 80, 20)
stage-fused measured step ~= 5.22 s
XLA rematerialization warning: live memory ~= 22 GiB class
```

### Stage-Fused Lowmem

`stage-fused-lowmem` is the current production default.  It keeps the expensive
stage work fused, but splits RK accumulation into a separate small JIT kernel
and avoids passing unnecessary full-distribution arrays into stage/final
functions.

For the larger case above, it recovered the expected runtime class:

```text
stage-fused-lowmem warmup ~= 2.81 s
stage-fused-lowmem measured step ~= 2.65 s
```

The process-level GPU allocation was still high:

```text
peak GPU process ~= 30.8 GiB
```

but the executable no longer hit the same rematerialization path, and runtime
was stable.  This is the reason it is the default.

## Lowmem Changes That Helped

The current low-memory production path applies these principles:

- stage 1 has a separate signature and does not receive a fake
  `previous_df = zeros_like(f)`;
- final field solve receives only the scalar `rhs_max_abs`, not the full
  previous RK derivative;
- RK accumulation is split from the stage body in `stage-fused-lowmem`;
- static operator mapping defaults to the lower-memory mapping path rather than
  forcing broad `vmap` use.

These changes are deliberately conservative: they preserve the RK4 numerical
path while shortening the live range of full-distribution arrays.

## `vmap` Lessons

Broad `vmap` is not automatically GPU-friendly for this workload.  Re-enabling
one vectorized static-operator path roughly doubled the peak process GPU memory
in a production memory check:

```text
lowmem path before broad vmap: peak GPU process ~= 16.9 GiB
with that vmap path restored: peak GPU process ~= 30.8 GiB
```

For this codebase, avoid adding `vmap` over large distribution axes unless the
resulting HLO has been checked.  Future multi-GPU parallelism should distribute
large axes explicitly instead of relying on single-device vectorization to
expose all parallelism at once.

## Memory Profiling Workflow

Use `genejax.memory` for capacity and live-range investigations.  Good
starting points:

```bash
genejax.memory params_in.txt \
  --steps 1 \
  --warmup-steps 0 \
  --output memory_capacity_check.json \
  --no-keep-samples
```

```bash
genejax.memory params_in.txt \
  --steps 2 \
  --warmup-steps 1 \
  --output memory_lowmem.json \
  --no-keep-samples
```

Interpretation rules:

- `setup` peak usually includes state/context materialization and JAX device
  placement.
- `compile` peak can include XLA buffer assignment and executable artifacts.
- production-step peak shows allocator/process reservation, not necessarily
  active live memory.
- XLA rematerialization warnings are strong evidence that a fused executable
  has excessive internal live range.
- if `sectioned` runs but fused production OOMs, the problem is probably
  executable live range, not raw capacity.

## Common Non-Issues

This warning can appear on the cluster:

```text
numa_hwloc.cc:121] Call to hwloc_set_cpubind() failed: Invalid argument [22]
```

It is a CPU affinity binding warning from the runtime environment.  It did not
correlate with the GPU OOM or the GPU timing issue during these tests.

Allocator hints such as:

```bash
TF_GPU_ALLOCATOR=cuda_malloc_async
XLA_PYTHON_CLIENT_PREALLOCATE=false
```

can reduce allocator-side friction, but they do not fix an executable whose
buffer schedule requires too much memory.

## Kernel Design Rules

For future JAX/CUDA work on this runtime:

1. Minimize live range of full `f(phi, species, mesh, vp, mu)` arrays.
2. Do not carry full derivatives into kernels that only need a scalar
   diagnostic.
3. Prefer scalar or field-sized summaries across stage boundaries when
   possible.
4. Split kernels at points where a full-distribution temporary can die.
5. Avoid splitting so aggressively that GPU dispatch overhead dominates; the
   sectioned mode demonstrated this failure mode.
6. Treat `vmap` over large axes as a memory-risking optimization that must be
   justified by HLO or memory-profile evidence.
7. Use XLA rematerialization warnings and memory profiler phase boundaries to
   guide changes; do not rely on `nvidia-smi` alone.

## Open Follow-Up Items

The next likely low-memory improvements are local and should be benchmarked
one at a time:

- avoid materializing collision `zeros_like(f)` when collisions are disabled;
- reduce `compute_pre_dynamic_rhs` live range so `static_df` and
  `collision_df` do not remain live longer than necessary;
- add a fused `add_dynamic_rhs(pre_dynamic_df, f, e_parallel)` path so
  `finish_rhs_with_epar` does not need to materialize both `dynamic_df` and the
  final RHS as long-lived arrays;
- consider splitting stage-state construction for stages 2-4 if HLO shows that
  `initial.f`, `previous_df`, `stage_state.f`, and RHS temporaries overlap too
  much in the same executable.

Each change should be judged by both:

- production step timing; and
- XLA live-memory/rematerialization behavior.
