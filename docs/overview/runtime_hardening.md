# Runtime hardening

The GeneJAX runtime uses bounded output retention and run-owned prepared
resources. All public workflows use this implementation.

## Implementation

1. Architecture guards inspect files and directories, resolve relative imports,
   and reject empty targets. Their own negative tests exercise forbidden imports.
   File sizes are informational review signals; import ownership remains required.
   The existing 158-line collective module owns process gather/reduce/halo helpers
   and does not need a mechanical split solely to meet a 100-line threshold.
2. Every workflow writes initial and cadence-controlled step output during the
   run. Full states and events are not retained by default. Workflow-owned output
   resources close on failure; caller-supplied runtime observers remain caller-owned.
3. `PreparedRun` and its plan own solver and stepper resources. Policy records
   contain configuration, never runner callables. Preparation freezes the initial
   collision logarithm for that run; another preparation creates another runner.
4. Direct, sectioned, and process-local production steppers share RK4 stage
   scheduling. Their adapters retain kernel compilation, communication, and buffer
   donation decisions. The kinetic layer owns induction arithmetic, including
   accumulation into an existing RHS buffer.
5. CPU CI runs the solver independently; the existing audit environment runs
   a required direct GENEX gate and GMG MMS checks. GENEX fixture comparisons remain explicit gates.

## Python API migration

`run_case(request)` and `run_steps(...)` now retain only final state and compact
counts by default. `RuntimeRunResult.completed_steps` and `event_summary` feed
reports independently of the history tuples. Existing manually constructed
results can still derive counts from their histories.

```python
from genejax.runtime import RunRetention
from genejax.workflows import run_case

artifacts = run_case(request)  # bounded state/event retention
trajectory = run_case(
    request,
    retention=RunRetention(step_results=True, events=True),
)
```

The former `retain_step_results` argument to `run_steps` is replaced by
`retention=RunRetention(...)`. Opt-in state retention intentionally costs memory
proportional to the number of steps. Output manifests still scale with emitted
files. Array payloads remain backend arrays; frozen configuration does not make
array contents immutable.

Use `build_step_context(request, static_model=model, initial_state=state)` for
benchmarking. It returns a `PreparedRun`; repeated calls to
`prepared.step_function(prepared.plan, state)` reuse run-owned resources. Do not
put compiled functions into `StaticModel.policies`. `FieldPolicy` provides typed,
immutable configuration and read-only mapping access for stage input builders.
`ExecutionSpec` carries axis/backend/partition selection; metadata is descriptive.

Workflow event output is streamed to `events.json.partial`, then closed and
atomically renamed to `events.json` on successful stepping/output callbacks.
The successful file keeps the existing JSON-array schema and event ordering.
A failed run retains completed checkpoints and a distinguishable partial event
file, and does not write a success summary. Abrupt process termination can still
interrupt an individual checkpoint write; checkpoint writes are not transactional.

## Validation commands

Run from the repository root:

```bash
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python -m pytest -q \
  -m 'not jax_distributed'
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 JAX_DISTRIBUTED_MULTIPROCESS=1 \
  python -m pytest -o addopts="" -q tests/test_run_workflow_jax_distributed_multiprocess.py
python tools/benchmark_prepared_run.py /path/to/case/params_in.txt \
  --field-solver gmg --steps 10
```

The benchmark uses the same initialization and preparation path as `run_case`.
It reports first-step latency, warmed samples, and device memory statistics when
supported. First-step latency includes compilation and is not a pure compiler
timing. Compare the same case and hardware without concurrent workloads; investigate
warmed timing or live-memory regressions above 10%. Allocator reservations are
not the same as live state memory.

The required audit gate runs from the repository root:

```bash
GENEJAX_DIRECT_CASE=/path/to/genex/direct/output \
  bash audit/ci/run_genejax_gate.sh
```

Provision `params_in.txt`, species parameter files, `mesh.nc`, `TCV-X21.nc`, and
`part_2/{checkpoint_1,em_fields}.nc` from the ten-step direct GENEX case. The
existing GitLab build job produces the audit fixture. The gate fails explicitly
if required files are missing; it does not turn missing fixtures into skips.
The direct gate retains relative-L2 tolerance `1e-10`, respects diagnostic
cadence, and compares the final recorded reference sample. GMG uses its native
MMS gate. Other `fixture` tests also require the documented default and TCV case
trees. The retired Python solver is not required.

## Acceptance evidence and limits

The two-process CPU JAX gate passed all four supported distribution axes,
including uneven mu shards. Its writer-ownership assertion checks per-process
output manifests: primary output is visible to all ranks on a shared filesystem.

The initial CPU baseline stopped after 178 passes, one skip, and eight failures:
one size guard and seven missing-reference failures. A focused early review had
also found two missing-equilibrium failures in the original package.

Synthetic direct/GMG workflow comparisons, lifecycle and cache-isolation tests,
independent induction stencil checks, and the full fixture-independent suite
provide local validation. Synthetic cases exercise orchestration and do not
establish TCV numerical parity or production-scale performance. Required external
fixture and hardware gates must pass before release; this document does not
claim that historical v1 acceptance was rerun locally.

A full combined CPU run reached 321 passes before one LLVM compilation failed
for lack of memory while another validation process was running. Module teardown
now clears JAX compilation caches between independent test modules; it does not
clear caches within a run or alter production behavior. The final isolated suite passed: **325 passed, 1 skipped, 21 deselected**.
Deselected tests are the explicit fixture/milestone/distributed gates; the
two-process gate was run separately and passed all four axes.

Both `tools/benchmark_genejax_step_timing.py` and the prepared-run benchmark
use the supported RK4 workflow. Unfinished experimental scripts are excluded
from maintained tooling.

Synthetic checks on this CPU (same synthetic mesh and initial state):

| Solver | Warmed baseline | Warmed current | Comparison |
| --- | ---: | ---: | --- |
| Direct | 2.945 s | 2.909 s | 11 steps; identical distribution/phi/apar |
| GMG | 2.346 ms | 2.383 ms | 101 steps; identical distribution/phi/apar |

Direct timing overlapped other validation and is informational. The GMG
comparison was rerun in isolation using the production preparation path; its
first-step latency was 1.367 s before and 1.375 s after. CPU device memory
statistics were unavailable (`null`), so these measurements do not certify
production peak-memory behavior. The synthetic fixture and state-lifetime tests
are intentionally separate from the required TCV and production memory gates.
