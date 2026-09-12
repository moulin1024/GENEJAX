# Two-register field-extrapolated CK54

Select `time_stepping_scheme="fe-lsrk54", memory_mode="minimum"` in
`RunRequest.from_paths`, or use `--time-stepping-scheme fe-lsrk54 --memory-mode minimum`
in the CLI. The scaling worker accepts `GENEJAX_TIME_SCHEME=fe-lsrk54` together
with `GENEJAX_MEMORY_MODE=minimum`. Existing RK4 and FERK4 remain unchanged.

## Current measured status (2026-09-12)

**Recommended configuration:** native reusable Grace residuals, fused initial
broadcast, a 90% caching pool, width-four mu tiles, download overlap on,
upload prefetch off, fine-grained timers off and field cap 60. Job 1764704
completed five warmup plus 20 measured steps at **13.861203 s/step**
(13.845242--13.883080 s), about **7.2x** versus the approximate 100 s/step
starting point. Both final true field residuals met 1e-10 and all arrays were
finite. This is the best tested configuration, not a claim of a mathematical
global performance optimum. The following shorter trials explain the choice.

Fixed case: rz=0.00136, phi32/vp80/mu20/species2, GMG4, dt=0.0004,
one four-GPU GH200 node with phi/vp/mu/species ownership 2/1/1/2.
All rows below use FE-LSRK54, native reusable Grace residual buffers, fused
initial broadcast, the 90% caching allocator and FP32-preconditioned field
solves with cap 60. Each completed five warmup and five measured steps,
with finite final arrays and both endpoint true relative residuals below 1e-10.

| Job | Mu tile width | Transfer overlap | Median s/step | GPU0 live peak GB |
| --- | ---: | --- | ---: | ---: |
| 1764579 | 2 | None | 16.089779 | 82.589 |
| 1764597 | 2 | Upload | 16.030155 | 85.308 |
| 1764601 | 4 | None | 15.294797 | 85.063 |
| 1764631 | 2 | Download | **14.711249** | 85.308 |
| 1764675 | 8 | None | 17.645556 | 89.052 |

Physical HBM peak is about 87.9 GiB/GPU for all five because the pool
reservation is unchanged; it is not the live-byte peak. Sampled whole-node
Grace MemUsed peaks are approximately 256--262 GB, including non-residual
host usage. The original approximately 100 s/step baseline is not claimed
as a newly repeated measurement.

The synchronous width-four timing-disabled run also completed 20 measured
steps at 15.133797 s/step, with converged endpoint fields and finite arrays
(1764680). The matched combined width-four/download-overlap run completed at
13.861203 s/step, an 8.41% timestep reduction. Width eight is slower
and consumes more live memory than width four. Upload prefetch's 0.37%
single-pair gain does not justify its extra live memory in the recommendation.
The original case file still names FERK4 and cap 15; the benchmark explicitly
overrides the scheme and field cap. Do not omit those overrides when reproducing
these results. Detailed settings, validation, unsuccessful trials and pending
job IDs are recorded chronologically below. Historical pending statements
describe the state at that point; the final results and audit at the end
supersede them.

## Reproduce the recommended configuration

This is the configuration completed as 1764704.
Set `GENEJAX_LSRK_DOWNLOAD_OVERLAP=0` instead to reproduce the completed
15.133797 s/step longer baseline. Use a fresh output directory for each job.
The launcher loads the tested Python/JAX modules itself. The command requests
one node with four GPUs, not four nodes. No case file is modified.

```bash
export GENEJAX_REPO_DIR=/e/home/jusers/lin13/jupiter/genejax
lsrk_case=/e/scratch/training2644/run_genex/minimum_rz00136_4gpu.2qDH4Q
lsrk_output=$(mktemp -d /e/scratch/training2644/run_genex/lsrk54-repro.XXXXXX)
export GENEJAX_MEMORY_MODE=minimum GENEJAX_MEMORY_ALLOCATOR=default GENEJAX_HBM_FRACTION=0.90
export GENEJAX_TIME_SCHEME=fe-lsrk54 GENEJAX_LSRK_RESIDUAL_STORAGE=pinned_host GENEJAX_LSRK_PINNED_REUSE=1
export XLA_PJRT_GPU_HOST_MEMORY_LIMIT_GB=256 GENEJAX_FUSED_INITIAL_BROADCAST=1
export GENEJAX_FIELD_MAXITER=60 GENEJAX_MINIMUM_RHS_MU_TILE=4
export GENEJAX_LSRK_UPLOAD_PREFETCH=0 GENEJAX_LSRK_DOWNLOAD_OVERLAP=1 GENEJAX_TIMING=0
export GENEJAX_TUPLE_STENCIL=1 GENEJAX_BPAR_ONLY=1 GENEJAX_OVERLAP_PLANES=0
export GENEJAX_BATCH_FIELD_DISPATCH=1 GENEJAX_GMG_SMOOTHER_UNROLL=10
export GENEJAX_MU_MESH_ORDER=species_mu_phi GENEJAX_FIELD_OWNER_PLACEMENT=mu_round_robin
export GENEJAX_TRACE_WRAPPER="$GENEJAX_REPO_DIR/tools/watch_grace_memory.sh"
export GENEJAX_COMPILE_STATS=0 GENEJAX_CAPTURE_STEP=0 GENEJAX_WARMUP_STEPS=5
export XLA_FLAGS=--xla_gpu_enable_command_buffer=+CONDITIONALS
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
sbatch --chdir="$lsrk_output" --nodes=1 --ntasks=1 --ntasks-per-node=1 \
  --cpus-per-task=288 --gres=gpu:4 --mem=0 --time=00:45:00 \
  "$GENEJAX_REPO_DIR/tools/run_csr_scaling.sh" "$lsrk_case" 2 1 2 20 1 1
```

The trailing arguments select phi=2, mu=1, species=2 partitions, 20 measured
steps, vp=1 and rz=1 partitions. Warmup adds five more steps. Report the
`phase=complete` median and true endpoint diagnostics, not startup timings.
`gpu-memory.*.csv` and `grace-memory.*.numa.jsonl` contain physical samples;
JAX `peak_bytes_in_use` is a different, live-allocation metric. Profiling
wrappers are not part of this validated measurement path.

## Algorithm and ownership

The standard Carpenter--Kennedy five-stage fourth-order 2N coefficients are
defined in `timestep/lsrk54_runner.py`. Each stage computes
`r = a_i*r + dt*RHS(f, fields)` and then `f = f + b_i*r`.
In the HBM path the first residual is built directly, without a zero register
or full-sized intermediate RHS. The residual kernel reads an immutable f and writes each
owned plane into donated r. A separate donated pointwise pass updates f.
RZ/phi/velocity halo semantics are unchanged; no new collective occurs inside
the plane update loop. The residual is released before endpoint field work.

Only f and r are full-distribution registers. Tile workspace, halos, moments,
geometry and field-solver arrays still contribute to the physical peak.
Compiler alias statistics and deletion checks validate donation; algebraic
two-register notation alone is not evidence of a two-register implementation.

**Stepping consumes its input distribution.** Do not use old state arrays
after calling the step function. Default production retention is compatible;
`RunRetention(step_results=True)` is explicitly rejected. Snapshot writers
must complete their reads/copies in the step callback before the next step.
Keeping an additional f copy outside the runner defeats the capacity benefit.

Four solved endpoint fields are retained, never four distributions or an
endpoint derivative. The stage abscissae are approximately
`0, 0.149659, 0.370401, 0.622256, 0.958282`; cubic extrapolation is evaluated
at these times, not the old RK4 half-step/end-point times. Source-based B-par
is reconstructed from the stage distribution, including its moment reductions.
After warmup there is one endpoint Maxwell bundle and one endpoint Ohm solve
per timestep, with no intermediate field solves.

Startup also uses two-register CK54: four intermediate field-solve bundles
plus the endpoint bundle per step, for three steps. On initial/replaced state
an additional Maxwell/Ohm bundle establishes a consistent starting endpoint.
Changing dt or replacing the input state invalidates field history. The scheme
is restricted to the existing autonomous production bounded GMG/BGK path;
prescribed time-dependent sources and profiling are not supported.

## Accuracy and stability

This is a new field-extrapolated hybrid, not bitwise-equivalent FERK4. Cubic
field extrapolation is compatible with fourth-order accuracy for smooth
solutions, accurate endpoint history and stable coupling. In the field-only
linear limit the scheme reduces to Adams--Bashforth 4, so standalone CK54
stability bounds do not apply to the coupled method.

Tests check all fourth-order RK conditions, cubic reproduction at every
stage time, and fourth-order convergence on nonlinear field coupling
`f'=-0.5*f^2-0.5*F, F=f^2`, both with exact supplied history and with the
actual three-step solved-stage bootstrap. For 40/80/160 steps to t=1, observed
orders were 4.145/4.071 with supplied history and 3.953/3.977 with bootstrap.
The field-only AB4 weights are also checked explicitly. A full-storage Butcher-tableau implementation
independently checks five production-fixture steps, including the transition
from solved-stage startup to extrapolated stages and endpoint solve counts.
Phi/species, VP/mu and RZ/mu kernel tests compare RHS updates and verify
donated residual and distribution aliases.

GPU gate 1763640 passed on one GH200 node: five tests passed; two eight-device
layouts were skipped there and passed with eight virtual CPU devices.
The final CPU regression suite (LSRK54, minimum memory, runtime loop/step,
allocator policy and scaling summary) passed 34 tests; one GPU-only pinned-host
case was skipped there and passed in the GH200 gate below.
The subsequently expanded two predictor/bootstrap cases passed separately.
The existing FERK4, owned-tile and bounded-map regression suite also passed
all 34 tests, with no skips.

## Capacity experiment

Job 1763641 tests the unchanged TCV-X21 rz=0.00136 mesh (212,387 RZ rows),
phi32/vp80/mu20/species2, GMG4, dt0.0004, with 2x1x1x2 ownership on four GPUs.
The full distribution is 173.987 GB, or 43.497 GB per GPU; the two-register
floor is 86.994 GB/GPU rather than the previous 130.491 GB/GPU.

This trial used the platform allocator without unified memory. It failed
in the first residual kernel requesting 30,281,306,280 bytes of workspace
alongside f and r. No completed timestep was recorded. Two-register storage
therefore does not suffice for this mesh with the current device workspace.

## Explicit tiled Grace residual: initial split implementation

`GENEJAX_LSRK_RESIDUAL_STORAGE=pinned_host` selects a second implementation
of the same two-register recurrence. It requires GPUs and leaves f on the
device. The default is `device`; this is an explicit launch-time choice, not
an automatic OOM retry (a failed consuming step cannot safely reuse its input).
The residual register is a list of sharded pinned-host blocks, each
holding one owned phi plane per rank. Transfers use public `jax.device_put`
outside compiled kernels. First-stage blocks are computed directly and copied
to host. Later stages bring one block to the GPU, donate the device tile to
its update, copy the updated tile to host, and release the old host tile.
The f update streams the residual again, avoiding in-place stencil dependence
hazards. Only bounded old/new tiles coexist; no full residual is created in HBM.

Stage halo and moment preparation executes once before the residual loop,
returning rank-owned context arrays. No new
collective is introduced per transferred plane. This is explicit pinned
host storage, **not** CUDA managed-memory paging. The worker rejects combining
it with the experimental unified allocator, and sets a 256 GiB host allocator
limit by default (overridable before launch). That limit is not a measurement
of physical occupancy. The residual's logical size is 173.987 GB per node.

This path does not use the failing XLA host-offloader pass or private transfer
annotations. Compiler audits label streamed tile kernels separately from
stage preparation; measured timing includes transfers. Tests check residency,
replacement/deletion of old host blocks, donated device tiles and f,
numerical equivalence, bounded workspace and no per-tile collective.

The initial host-residual validation job 1763675 failed: JAX 0.4.34 rejected
a layout copy after the scan-created host output. Dependent capacity job
1763681 was cancelled before execution. A second annotation-based attempt,
1763702, aborted inside backend compilation and was also removed. The explicit
transfer path passed CPU tests and GPU gate 1763767 (seven passed, two
eight-device cases skipped). This includes five coupled steps against the
full-storage reference, synchronized timing, tile workspace/alias checks,
and the no-per-tile-collective check. Capacity trial 1763775 completed two
startup steps (271.963 and 123.535 seconds), without an allocation failure.
It was cancelled after 12:39 because the projected full benchmark exceeded
its 30-minute limit and Slurm denied an extension. It has no final finite-state
record and is not a completed benchmark. Replacement 1763883 was rejected
before initialization because the benchmark requires at least five warmup and
five measured steps. Job 1763887 uses those counts, with 45 minutes requested
at submission; the physical case and solver settings are unchanged. Logs are under
`/e/scratch/training2644/run_genex`.

Large-shape compiler audit from 1763775, in decimal GB per GPU:

| Kernel | Output GB | Aliased GB | Temporary GB |
| --- | ---: | ---: | ---: |
| Stage halo/moment preparation | 11.161 | 0 | 11.037 |
| First residual tile | 2.719 | 0 | 15.965 |
| Residual tile update | 2.719 | 2.719 | 18.683 |
| Distribution tile update | 43.497 | 43.497 | 0 |
| Endpoint Ohm sources | 0.054 | 0 | 29.823 |

The distribution update output is the full f array, but aliases its input;
only one plane is modified per call. These figures exclude other live arrays
and the explicitly transferred host register. Physical peak and completion
must still be measured in the full run.

The inherited field Krylov cap is 15 iterations and may leave Maxwell
underconverged. Short-run finite output is not proof of convergence or
long-time stability at the finer spatial resolution.

## Monolithic fused Grace update (superseded experiment)

This experiment computed a residual tile and updated f in the same
device kernel. A donated two-plane backward stencil buffer preserves old f;
right-hand planes are still untouched, and periodic/remote halos and collision
moments are snapshotted once per stage. No per-tile collective is introduced.
The device-resident residual path is unchanged. The split host methods remain
available internally as a numerical reference, not the production schedule.

Stages one through four store their residual tiles in Grace. Stages two through
five load the previous residual. Stage five returns only f and the backward
stencil buffer, discarding the residual without a host transfer. This gives
four uploads plus four downloads per timestep, compared with nine uploads plus
five downloads previously: 347.975 versus 608.956 GB/GPU at the target layout.
The backward buffer is 5.437 GB/GPU. Transfers remain synchronous; no prefetch
or transfer/compute pipeline is included in this experiment.

CPU tests passed five fused-stage layouts, including single-owned-plane phi,
periodic local phi, VP/mu/species, and RZ/phi/species. They check immutable-stage
RHS agreement, exact transfer counts, deleted donated inputs and old host
blocks, compiler aliases, and absence of per-tile collectives. GH200 gate
1764060 completed successfully: 11 passed, four eight-device tests skipped.
The coupled full-storage reference test includes startup and field extrapolation.

Job 1764074 was the full-resolution one-node trial, retaining rz=0.00136,
phi32/vp80/mu20/species2, GMG4 and dt=0.0004, with five warmup and five measured
steps. Compiler audits now inspect the actual fused first/advance/final tile
kernels. Logs are isolated under
`/e/scratch/training2644/run_genex/fused_lsrk54.xp7H28`.
It was cancelled after 10:15 without a completed step: the large-shape audit
showed 59.920 GB of first-tile workspace and 62.639 GB for subsequent tiles.
HLO copies of `[16,1,212387,80,20]` added a full 43.497 GB distribution shard
despite the advertised output aliases. The small numerical/donation gate did
not establish the full-size memory bound. No speedup was measured for this version.

## Resident-tile schedule (current implementation)

Keep the same eight-transfer recurrence, but separate the compiled operations:

1. Compute/update the residual tile using read-only f and the old backward planes.
2. Snapshot the old center plane into the two-plane backward buffer. Synchronize
   the snapshot before overwriting f.
3. Update f through the existing donated pointwise tile kernel, using the residual
   still in HBM. Store the residual in Grace only for stages one through four.

This avoids both kinds of observed full-f copy: conditional stencil reads in a
donated-f executable, and returning the stencil snapshot alongside overwritten f.
A first two-kernel revision still had the latter copy; the new CPU workspace
test caught it and GPU gate 1764117 was cancelled before completion. The current
three-kernel revision passed all six CPU ownership tests, including a 128-plane
case requiring temporary workspace smaller than the distribution shard. The
exact four-upload/four-download count and absence of per-tile collectives are
checked as well. GH200 gate 1764125 completed: 12 passed, four eight-device
cases skipped. The full affected CPU suite passed 41 tests, with one GPU-only
case skipped; its JUnit result is `fused_lsrk54.xp7H28/cpu-resident-tile.xml`.
Full-size benchmark 1764128 started after the successful `afterok:1764125` gate,
with five warmup and five measured steps and compiler/physical-memory audits.
Its large-shape compiler audit confirms the memory correction:

| Kernel | Temporary GB/GPU | Aliased GB/GPU |
| --- | ---: | ---: |
| Rolling first RHS | 15.832 | 0 |
| Rolling residual advance | 18.551 | 2.719 |
| Backward-plane snapshot | 5.437 | 5.437 |
| Pointwise f update | 0 | 43.497 |

These are per-executable statistics, not whole-process physical peaks. In
particular, the snapshot buffer and stage halo context remain live during RHS
evaluation. Job 1764128 completed in 22:13, with five measured steps at
87.036, 87.955, 87.556, 87.728 and 87.648 seconds: median **87.648 s/step**.
Final distribution and all fields were finite. Maxwell reached its unchanged
15-iteration cap (maximum relative residual 5.970e-4); Ohm used seven iterations
and reached 9.508e-11. Finiteness is not proof of Maxwell tolerance convergence.
Physical GPU peaks were 89.806, 78.414, 78.427 and 78.382 GiB. Node-wide Grace
occupancy peaked at 241.228 GB against a 42.786 GB initial sample; these include
OS/cache/compilation and are not allocator live-byte measurements.

With `GENEJAX_TIMING=1`, benchmark `detail` records split the residual path into
`residual_prepare`, `residual_rhs`, `residual_update`, `residual_upload`, and
`residual_download`. These synchronized sub-timers are included in the coarse
`kinetic_fused` time; do not add them to the coarse total again. Ring allocation
and Python bookkeeping can leave a small difference between their sum and that
coarse time. Transfer/compute pipelining is not part of this revision.

The active optimization target remains one four-GPU GH200 node at rz=0.00136,
phi32/vp80/mu20/species2, GMG4, dt=0.0004, FP64 distribution, improving the
approximately 105-second split-residual baseline. New performance and physical
capacity claims require a completed measured trial, not just compiler aliases.

### Reproducing the shorter capacity validation

```bash
export GENEJAX_REPO_DIR=/e/home/jusers/lin13/jupiter/genejax
export GENEJAX_MEMORY_MODE=minimum GENEJAX_MEMORY_ALLOCATOR=platform
export GENEJAX_TIME_SCHEME=fe-lsrk54 GENEJAX_LSRK_RESIDUAL_STORAGE=pinned_host
export XLA_PJRT_GPU_HOST_MEMORY_LIMIT_GB=256
export GENEJAX_TUPLE_STENCIL=1 GENEJAX_BPAR_ONLY=1 GENEJAX_OVERLAP_PLANES=0
export GENEJAX_BATCH_FIELD_DISPATCH=1 GENEJAX_GMG_SMOOTHER_UNROLL=10
export GENEJAX_MU_MESH_ORDER=species_mu_phi GENEJAX_FIELD_OWNER_PLACEMENT=mu_round_robin
export GENEJAX_TRACE_WRAPPER="$GENEJAX_REPO_DIR/tools/watch_grace_memory.sh"
export GENEJAX_COMPILE_STATS=0 GENEJAX_WARMUP_STEPS=5
export XLA_FLAGS=--xla_gpu_enable_command_buffer=+CONDITIONALS
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
sbatch --chdir=/e/scratch/training2644/run_genex \
  --nodes=1 --ntasks=1 --ntasks-per-node=1 --cpus-per-task=288 \
  --gres=gpu:4 --mem=0 --time=00:45:00 \
  "$GENEJAX_REPO_DIR/tools/run_csr_scaling.sh" \
  /e/scratch/training2644/run_genex/minimum_rz00136_4gpu.2qDH4Q 2 1 2 5 1 1
```

The first three steps solve intermediate fields; steps four and five warm up
the extrapolated path. Measured steps include explicit transfers and synchronization.
No transfer/compute overlap is claimed in this initial implementation. This
establishes a capacity-oriented path, not a scaling or performance win.
The superseded split implementation at this layout transferred fourteen residual-register
equivalents per step: one D2H and one H2D in stage one, then two H2D and one
D2H in each of stages two through five. This is 608.956 GB per GPU per step,
excluding other traffic; it is an algorithmic byte count, not a measured
bandwidth. The current resident-tile schedule transfers eight register equivalents,
347.975 GB/GPU/step. Larger GPU counts can select device-resident residuals once both
registers and workspace fit. Any scaling comparison must identify this change
of memory regime and report absolute runtimes as well as efficiency.

### Transfer allocation investigation

Benchmark 1764128 measured a median 87.648 seconds. Downloads alone account
for about 46 seconds, uploads about 3.5 seconds, and RHS computation about
23 seconds. These timers do not yet distinguish allocation from copy time.
`tools/probe_residual_transfers.py` compares fresh JAX pinned destinations
against reusable, explicitly owned CUDA pinned destinations, separating native
allocation from copy time and checking values after synchronization. It does
not mutate JAX-owned buffers or change the simulation's residual backend.
Small four-GPU probe 1764264 passed value checks; full-size probe 1764275 uses
16 blocks of 2,718,553,600 bytes/GPU and the simulation's 256 GiB host limit.
Probe 1764273 was cancelled during launch to add that explicit limit.
Full-size probe 1764275 completed and verified values: warmed fresh-JAX rounds
took 9.735 seconds to submit/wait plus 1.164 seconds to release old buffers;
native allocation took 9.679 seconds once and subsequent reusable-copy rounds
took 0.512 seconds. This isolates an allocation opportunity, not a measured
integrator speedup. The opt-in `GENEJAX_LSRK_PINNED_REUSE=1` backend now owns
CUDA pinned buffers outside JAX, consumes logical handles after synchronized
uploads, and reuses their slots for downloads. No externally mutated JAX array
or transfer/compute overlap is involved. The first gate, 1764285, passed the
coupled numerical comparison but failed a legacy test's JAX-array assumption.
That split-path test now explicitly disables native reuse; gate 1764296 tests
the corrected suite, including consumed-handle rejection, exact slot reuse,
pool closure and the coupled native path. CPU regression passed 15 tests with
two GPU-only skips (`cpu-pinned-reuse.xml`). Full-size performance trial 1764298
was released by successful gate 1764296 (13 passed, four eight-device skips)
and completed in 13:19, retaining five warmup and five measured steps. Measured
times were 42.150, 42.871, 41.771, 42.141 and 42.023 seconds: median **42.141
s/step**. Warmed downloads took about 2.7 seconds and uploads about 3.5 seconds;
RHS computation became the largest component at about 25 seconds. Physical GPU
peaks were 89.786, 78.384, 78.385 and 78.384 GiB. Grace occupancy peaked at
236.930 GB against an initial 48.428 GB sample.

All final arrays were finite, but the endpoint Maxwell relative residual was
1.894e-4 at the same 15-iteration cap, versus 5.970e-4 in 1764128; Ohm reached
8.650e-11 in seven iterations. Recorded environment settings match and initial
noise is deterministic. Do not attribute this discrepancy to roundoff without
further evidence. Full-size storage-equivalence job 1764440 compares every f
value after five fixed-field CK54 stages using identical initial f, fixed fields
and compiled kinetic kernels, switching only the storage backend. This is not
a physical-trajectory benchmark: it isolates storage from iterative field-solver
variation. One initial snapshot and one native reference register stay in Grace;
only one full f lives in HBM. The validation-only JAX host limit is 384 GiB; the
production benchmark remains at 256 GiB. Job 1764440 completed in 6:56 and
checked every distribution value: maximum absolute and normalized differences
were both **0.0**. Native and JAX-pinned storage therefore produced exactly equal
arrays in this full-size five-stage replay. Physical HBM peaks were 89.774,
77.918, 77.913 and 77.915 GiB; Grace peaked at 425.922 GB including both reference
snapshots, against an initial 57.289 GB sample. This validates the storage path,
not the cause of differing diagnostics in separate coupled trajectories. The
field solver recomputes the true residual after solving, so the existing
15-iteration Maxwell cap remains an explicit accuracy caveat.

### Wider minimum-memory RHS tiles (experimental)

`GENEJAX_MINIMUM_RHS_MU_TILE` accepts 2 (default), 4 or 8. It changes only the
local static-RHS mu loop, also used by Ohm; collective groups, ownership and
the moment-integration loops are unchanged. CPU comparisons with odd mu tails
passed two tests (`cpu-wide-mu.xml`). GPU gate 1764398 passed 15 tests, with four
eight-device skips, including the coupled native-residual path and width 4/8
RHS comparisons. Compiler probes use the real rz=0.00136 shape without allocating
f; production-specialized probes 1764385 and 1764408 exactly reproduce the
width-two compiler baseline. Earlier probe 1764380 omitted the cached-log
specialization; it is not the authoritative comparison.

| Mu tile | First RHS scratch GB/GPU | Advance scratch GB/GPU | Ohm scratch GB/GPU |
| --- | ---: | ---: | ---: |
| 2 | 15.832 | 18.551 | 29.823 |
| 4 | 18.034 | 20.753 | 32.296 |
| 8 | 22.338 | 25.057 | 36.740 |

These are separate executable workspaces, not additive whole-process peaks.
Completed widened runs provide physical capacity and timing checks below.
Native width-four benchmark 1764406 follows the successful numerical/compiler
gates and width-two completion; width-eight job 1764413 follows width four.
All three use node `jpbo-010-44`, unchanged physics/solver settings and five
warmup plus five measured steps.
Select reusable storage with `GENEJAX_LSRK_PINNED_REUSE=1`; it remains opt-in.
Width-four job 1764406 completed in 15:12. Measured steps were 43.060, 43.852,
44.033, 43.595 and 43.491 s: median **43.595 s/step**, slower than width two's
42.141 s. All final arrays were finite; Maxwell remained at its 15-iteration
cap, with relative residual 9.717e-4, and Ohm reached 9.850e-11 in seven
iterations. Physical HBM peaks were 89.782, 80.436, 80.437 and 80.435 GiB;
Grace peaked at 238.436 GB against an initial 51.946 GB. Width two remains
preferred. Do not adopt a wider tile based on loop count or workspace alone.

Width-eight job 1764413 completed at **49.238 s/step**, with all final arrays
finite, so it also regressed relative to width two. HBM peaks were 89.781,
84.443, 84.444 and 84.442 GiB; Grace peaked at 242.422 GB against an initial
53.823 GB. Maxwell remained capped at 15 (relative residual 2.091e-4); Ohm
reached 7.715e-11 in seven iterations. Neither wider tile is recommended.

### Caching allocator experiment

The platform allocator frees device workspace after each call. Direct query
on node `jpbo-010-44` reported 97,871 MiB usable HBM per GPU. An experimental
`GENEJAX_HBM_FRACTION=0.95` with `GENEJAX_MEMORY_ALLOCATOR=default` enables a
95% preallocated caching pool; the normal default remains 90%. The override
is restricted to positive fractions at most 0.97 and affects neither platform
nor unified policy. All 18 allocator-policy tests passed (`allocator-hbm95.xml`).
GPU gate 1764456 completed with 15 passed and four eight-device skips, using
the native residual backend and width two with this pool.
Full-size job 1764457 follows that gate and width-eight job 1764413 on the same
node, retaining five warmup and five measured steps. Job 1764457 failed after
1:26 during initialization, requesting a second 43,496,857,600-byte distribution
buffer in `_fused_deterministic_noise`; no timestep was completed. The physical
peak of the platform run was not sufficient proof that this pool would fit
the original allocation pattern. Retry 1764532 changes only the initialization
flag described below, retaining 95%, width two and cap 15. It has allocated the
full distribution and is running; steady-state capacity and speed remain
unverified. Pool reservation can exceed live-byte occupancy.

### Isolated field-convergence investigation

Job 1764463 uses identical initial-case Maxwell sources and zero initial
guesses to compare FP32-preconditioned GMG caps 15, 30, 60 and 120, plus an
FP64-preconditioned cap-120 check. GMG remains four levels. It releases f after
forming the source moments; subsequent work is field-only. Each variant is
run twice to distinguish compilation from solve time and reports the true
residual diagnostics. This probe does not change case parameters or the
performance jobs, and cannot by itself establish endpoint convergence after
time evolution. The same-input FP32 runs already establish:

| Iteration cap | Warm field-only seconds | True maximum relative residual | Actual max iterations |
| --- | ---: | ---: | ---: |
| 15 | 0.113 | 3.477e-3 | 15 |
| 30 | 0.209 | 4.344e-7 | 30 |
| 60 | 0.285 | 9.840e-11 | 43 |
| 120 | 0.285 | 9.984e-11 | 43 |

Repeated cap-15 calls with identical sources/zero guesses varied (2.661e-3
and 3.477e-3), reproducing the effect without native residual storage. No
input donation is declared by these solve entry points. GMG transfers contain
repeated-index scatter-add reductions; they are a plausible source of
floating-point variation, not a proven root cause. Both cap-60 repeats met
the requested 1e-10 true relative tolerance, in 43--45 iterations. Probe 1764463
completed in 11:25. The FP64 cap-120 repeats both reported 42 iterations and
9.975e-11 relative residual; the warmed solve took 0.311 s versus FP32's 0.285 s.
These are diagnostics, not an all-value field repeatability comparison.

Full timestep job 1764489 tests cap 60 with native pinned storage, width two
and platform allocation, keeping rz=0.00136, phi32/vp80/mu20/species2, GMG4 and
dt=0.0004. It must establish endpoint convergence after evolution before an
accuracy-qualified performance recommendation. The original case file is
unchanged: `GENEJAX_FIELD_MAXITER=60` passes the explicit benchmark `--maxiter`
override, and `model_ready` reports the effective policy. Without that variable,
the case's cap 15 is preserved. CLI help and shell syntax checks passed.

### Fused initialization broadcast (opt-in)

The initializer currently broadcasts a single plane into the full owned block
before passing it to `_fused_deterministic_noise`, whose output is another full
block. `GENEJAX_FUSED_INITIAL_BROADCAST=1` now fuses the broadcast with noise
generation, retaining the original integer-noise formula and global offsets.
The default remains unchanged. CPU checks passed 14 tests with two GPU-only
skips (`cpu-initial-broadcast.xml`), covering exact helper values, zero noise,
packed row IDs and process-local initialization indexing. GPU gate 1764523
passed 23 tests with four eight-device skips, including coupled stepping.
The target-shape compiler test requires a 43,496,857,600-byte output, less than
2.8 GB of arguments and less than 1 MiB of temporaries: no full broadcast input
allocation remains. Retry 1764532 runs this path after the gate on `jpbo-010-44`
and has passed the prior initialization failure point. Whole-run physical peaks
and timestep rates still require its completion.

### Completed pooled run and accurate follow-up

Job 1764489 completed five warmup and five measured steps with cap 60:
median 42.979028 s/step, final Maxwell true relative residual
9.974620e-11 (41 iterations), Ohm 4.841825e-11 (6 iterations), all final
arrays finite. This qualifies the platform/native configuration against the
requested endpoint field tolerance. Sampled physical HBM peaks were
89.899, 79.026, 78.557 and 79.255 GiB; Grace node0--3 MemUsed rose from
96,162,480,128 to a peak 283,896,774,656 bytes (includes other host usage).

Job 1764532 completed the 95% caching-pool/fused-initialization trial:
median 15.927355 s/step. Its cap-15 Maxwell residual was 1.304475e-4,
so this is not yet an accuracy-qualified recommendation. Ohm met tolerance,
and all final arrays were finite. GPU0 allocator live peak was 82,589,390,080
bytes; the other GPUs peaked at 82,129,233,408 bytes. Each pool reserved
96,905,198,336 bytes. Physical HBM peaks were 92.647, 92.626, 92.627 and
92.626 GiB; Grace MemUsed baseline/peak were 57,604,702,208 and
256,425,721,856 bytes. Reservation, live bytes and physical occupancy are
different quantities and must not be conflated.

Measured step 9 took 15.931 s: kinetic 13.793, Maxwell 0.090, Ohm 1.466,
other 0.581. Kinetic detail included RHS 8.354, update 0.734, download
2.053 and upload 2.064 s. The large improvement over platform allocation
is consistent with avoiding repeated allocation/free overhead.

Job 1764579 combines fused initialization, native residual reuse, a 90%
caching pool and cap 60, on the same jpbo-010-44 node, with five warmup
and five measured steps. Its paired follow-up 1764597 enables
`GENEJAX_LSRK_UPLOAD_PREFETCH=1`, otherwise retaining the configuration.
Both results remain pending at this update.

Upload prefetch retains at most one additional 2,718,553,600-byte device
tile per GPU. Host ownership is retained until upload readiness, before the
slot can be reused. The new upload_submit detail is asynchronous; upload_wait
measures exposed waiting, and coarse kinetic time remains authoritative.
CPU and GPU gate 1764573 each passed 23 tests with four skips; targeted
ownership gate 1764559 also completed successfully. Initial gate 1764553
caught an incorrect duck-type dispatch because JAX arrays also implement
to_device; native dispatch now explicitly checks PinnedTile. No asynchronous
D2H storage has been introduced.

### Accurate cached baseline: 1764579 completed

The 90% pooled, width-two, synchronous-upload case completed in 10:38.
Five measured steps were 16.097905, 16.078403, 16.091358, 16.081920 and
16.089779 s: median **16.089779 s/step**, about 6.2x versus the approximate
100 s/step baseline. Final Maxwell true relative residual was 9.905965e-11
(41 iterations), Ohm 4.841795e-11 (6 iterations), and all final arrays were
finite. Thus the cached speedup survives restoring endpoint solver convergence.
Median timing components were kinetic 13.791495, Maxwell 0.088861,
Ohm 1.624483 and other 0.581136 s (component medians need not sum to the
median total).

Allocator peak live bytes were 82,589,390,080 on GPU0 and 82,129,233,408
on the other GPUs; each pool reserved 91,804,923,392 bytes. Sampled physical
HBM peaks were 87.895, 87.876, 87.877 and 87.876 GiB. Grace node0--3
MemUsed baseline/peak were 58,442,317,824 and 255,999,344,640 bytes;
this host figure includes operating-system and other usage, not just residuals.

Prefetch comparison 1764597 is running after this completed baseline.
Width-four comparison 1764601 is queued after it on the same node, with
prefetch disabled, cap 60 and the same 90% caching policy. Earlier width-four
platform-allocator regression does not establish its performance with caching;
this trial isolates the changed trade-off without combining optimizations.

### Bounded download overlap (opt-in, performance pending)

`GENEJAX_LSRK_DOWNLOAD_OVERLAP=1` enables one outstanding native residual
download while the next kinetic tile computes. It defaults off and requires
the native pinned pool. `PinnedTile` retains the GPU source until its CUDA
streams finish; readiness, upload and deletion all drain an unfinished store
before releasing the source or permitting host-slot reuse. The stage drains
the previous download before submitting another, and drains the final one
before returning. This retains at most one extra device residual tile for
downloads (2,718,553,600 bytes/GPU here), in addition to any upload-prefetch
tile. No full-distribution buffer or collective is added.

The asynchronous download_submit timer measures submission; download_wait is
the remaining exposed wait. Coarse kinetic time is the comparison metric.
CPU regression tests passed 23 with five GPU-only skips
(`cpu-download-overlap.xml`). GPU gate 1764629, with both upload and download
overlap enabled, passed 24 tests with four eight-device skips in 123.83 s.
Tests compare stage distributions and residuals against full-storage stencil
evaluation, assert at most one outstanding download source, and verify that
deleting an unfinished store drains it before slot reuse.

Job 1764631 is queued after the successful gate and the width-four trial,
on jpbo-010-44. It isolates download overlap with upload prefetch off, width
two, a 90% pool and cap 60, five warmup and five measured steps. Its full-size
capacity, speed and endpoint convergence remain unverified. Neither overlap
option is yet part of the 16.089779 s/step measured recommendation.

### Upload prefetch result: 1764597 completed

Median 16.030155 s/step versus 16.089779 s without prefetch: only 0.37%
lower in this matched pair, not a compelling gain given the extra workspace.
Final Maxwell true relative residual 9.942416e-11 (40 iterations), Ohm
4.841832e-11 (6 iterations); all final arrays finite. GPU0 live peak rose
to 85,307,943,680 bytes, exactly one 2,718,553,600-byte tile above baseline.
Other GPUs peaked at 84,847,787,008 bytes. Physical HBM peaks stayed at
87.894, 87.876, 87.877 and 87.875 GiB because the 90% pool reservation
was unchanged. Grace MemUsed baseline/peak were 59,192,901,632 and
256,499,646,464 bytes.

Measured step nine illustrates why upload waiting alone is misleading:
upload 0.146846 s, submission 0.035429 s and exposed wait 0.005041 s,
but RHS rose to 10.174332 s from about 8.354 s without prefetch. Coarse
kinetic time was 13.743229 s versus the baseline median 13.791495 s.
These timings do not distinguish GPU stream serialization from resource
contention; no causal claim is made without a timeline. Leave prefetch off
in the recommended baseline. Width-four job 1764601 is now running and
download-only job 1764631 remains queued.

One-timestep Nsight diagnostic 1764656 is queued after download-only timing.
It uses width two, upload prefetch on, download overlap off, cap 60 and
the 90% pool, with the same node and unchanged physical case. The new
`tools/profile_lsrk_step.sh` wrapper captures only step six via the existing
CUDA profiler API hook, recording CUDA graph nodes and exporting SQLite.
Local Nsight 2024.4.2 help confirms the options; shell syntax validation
passed. This profiled job is not a performance-rate comparison or physical
memory measurement. Its purpose is to establish whether upload time moved
into RHS through stream ordering or through overlapping resource contention.
No trace result is available yet.

### Cached width four: 1764601 completed

Median **15.294797 s/step**, 4.94% below cached width two's 16.089779 s.
Final Maxwell true relative residual 9.676664e-11 (39 iterations), Ohm
4.841849e-11 (6 iterations); all final arrays finite. Measured step seven:
kinetic 13.175022, Maxwell 0.089887, Ohm 1.098215, other 0.931305 s;
RHS 7.759539, update 0.731123, download 2.045844, upload 2.051477 s.
Thus the earlier platform-allocator width-four regression did not carry over
to caching. Keep both transfer-overlap options off for this measured result.

GPU0 peak live bytes were 85,063,273,472; other GPUs 84,603,116,800.
Each 90% pool reserved 91,804,923,392 bytes. Physical HBM peaks were
87.894, 87.875, 87.876 and 87.875 GiB; Grace MemUsed baseline/peak
were 59,503,476,736 and 257,125,122,048 bytes.

Job 1764675 tests width eight with the same accurate cached configuration,
five warmup plus five measured steps, after timeline job 1764656 on the same
node. Width-eight numerical/odd-tail tests already passed, but full-size
cached capacity, endpoint convergence and speed remain unmeasured. No
overlap is enabled in this comparison. Download-only job 1764631 still
uses width two to isolate its transfer change against 1764579.

### Production-style timing check (pending throughput result)

The scaling launcher previously forced `GENEJAX_TIMING=1`, adding explicit
readiness barriers to fine-grained tile timings. It now honors an explicit
`GENEJAX_TIMING=0`, retaining 1 as the default. The benchmark still waits
at each timestep end and measures its elapsed wall time. With fine-grained
timing disabled the JSON component mapping is empty, not null, so existing
summary tooling remains compatible; the selected mode is recorded in the
start environment.

Coupled full-storage reference tests now cover both timing modes. CPU tests
passed two cases with two GPU-only skips (`cpu-timing-modes.xml`). GPU gate
1764679 passed all four cases in 90.29 s, with native residuals, width four
and both transfer-overlap flags enabled. This validates the no-timer ownership
path, including startup and extrapolated field/distribution comparisons.

Job 1764680 is queued after that gate and width-eight trial 1764675 on the
same node: width four, both transfer-overlap options off, 90% pool, cap 60,
timing disabled, five warmup plus **20 measured steps**. It will check longer
evolution and whether instrumentation barriers affect attainable throughput.
Its speed, full-size memory peak and final convergence are not yet known.

### Download overlap: 1764631 completed

Width-two download overlap achieved **14.711249 s/step**, 8.57% below the
matching synchronous 16.089779 s baseline. Final Maxwell true relative
residual 9.991583e-11 (39 iterations), Ohm 4.841868e-11 (6 iterations),
all final arrays finite. Step nine: kinetic 12.426828, Maxwell 0.088987,
Ohm 1.617976, other 0.577085 s. RHS 8.445273, update 0.728052,
download submission 0.008783, exposed download wait 0.133861 and upload
2.521695 s. Unlike upload prefetch, the download change yields a material
net improvement despite some increased upload time.

GPU0 live peak was 85,307,943,680 bytes; other GPUs 84,847,787,008.
Physical HBM peaks were 87.894, 87.876, 87.877 and 87.876 GiB within
the unchanged 90% pool. Grace MemUsed baseline/peak were 59,899,052,032
and 257,856,438,272 bytes. Job elapsed 11:16, including startup; a read-only
GPU/process check during slow startup confirmed active GPU work, and the
job completed normally without intervention.

Combined candidate 1764704 is queued after the timing-mode gate and the
longer synchronous width-four baseline 1764680: width four, download
overlap on, upload prefetch off, cap 60, 90% pool, timing disabled, five
warmup plus 20 measured steps on jpbo-010-44. The component optimizations
are independently measured and numerical overlap tests passed, but this
combined full-size speed, peak and longer endpoint convergence are pending.

### Profiler-only failure and guarded retry

Timeline job 1764656 failed in 6:09 with exit signal 11 before completing
its first timestep or producing a trace. The stack enters CUPTI
`cuptiGetRecommendedBufferSize` and CUDA `cuGraphInstantiateWithFlags`
from XLA command-buffer initialization. It used Nsight 2024.4.2; the same
unprofiled configuration had completed as 1764597. This points to a profiler
interaction, not proof of the exact underlying bug, and yields no evidence
about overlap or performance.

The profiler wrapper now explicitly loads installed Nsight Systems 2025.3.1
and logs its version. Compatibility gate 1764724 runs the small resident-tile
GPU reference/ownership tests under that profiler, including conditional
command buffers. Full-size retry 1764725 depends on its success and runs
after combined timing trial 1764704; unprofiled jobs are not made dependent
on profiler success. Neither compatibility nor retry result is available yet.

Compatibility gate 1764724 subsequently aborted (signal 6) in the small
rolling RHS execution under Nsight 2025.3.1 node-level tracing; it produced
no report. Guarded retry 1764725 was automatically cancelled without running.
The wrapper now defaults to graph-level tracing (override
`GENEJAX_NSYS_GRAPH_TRACE`), and small gate 1764734 tests this less intrusive
mode before another full-size attempt. No claim about transfer ordering can
yet be supported by a trace.

Slurm briefly estimated a 12-hour wait for the comparison node. A replacement
single-allocation suite 1764733 was submitted, but Slurm backfilled the original
1764675 on jpbo-010-44 during that preparation. The duplicate 1764733 was
cancelled in configuration after 32 seconds, before trial computation, and
the unused fallback script was removed. Original same-node jobs 1764675,
1764680 and 1764704 remain the authoritative measurement chain.

Graph-level gate 1764734 also failed, with signal 11 after 1:25, in JAX
backend compilation after one fixture case; no timeline was generated.
Profiler retries are stopped for this configuration after the three failed
attempts. The optional wrapper is retained as an explicitly experimental
reproducer, not a validated profiling workflow. Whether H2D prefetch is
serialized or contends with compute remains unresolved; its negligible net
benefit and additional live memory are established by unprofiled measurements.
This diagnostic limitation does not prevent the queued capacity, throughput
and numerical comparisons from completing.

### Cached width eight: 1764675 completed, rejected for performance

Median **17.645556 s/step**, slower than width four's 15.294797 s, despite
fitting the 90% pool. Final Maxwell true relative residual 9.875245e-11
(40 iterations), Ohm 4.841778e-11 (6 iterations), all arrays finite.
Step nine had RHS 10.201555 and Ohm 1.784412 s. Compiler logs reported
rematerialization under a tighter workspace budget, but do not establish
the exact cause of the regression. This width is not recommended.

GPU0 peak live bytes: 89,052,101,888; other GPUs: 88,502,543,616.
Physical HBM peaks: 87.905, 87.875, 87.892 and 87.893 GiB. Grace MemUsed
baseline/peak: 62,008,852,480 and 261,906,497,536 bytes. Job completed
in 11:06. Longer timing-disabled width-four baseline 1764680 has started;
combined width-four/download run 1764704 remains queued behind it.

### Longer baseline and broader regression validation

Job 1764680 completed in 13:53: five warmup plus 20 measured steps with
width four, both overlap options off and fine-grained timing disabled.
Median **15.133797 s/step**, range 15.102669--15.152089 s. Final Maxwell
true relative residual 9.945985e-11 (42 iterations), Ohm 7.007377e-11
(5 iterations); all final arrays finite. GPU0 live peak was 85,083,662,848
bytes, others 84,603,118,592, with end live occupancy unchanged at
44,446,353,920 and 43,959,016,192 bytes respectively. No continuing
live-memory growth was seen during these 25 total steps.

Physical HBM peaks: 87.878, 87.848, 87.861 and 87.863 GiB. Grace
MemUsed baseline/peak: 63,174,410,240 and 260,475,453,440 bytes.
Existing summary tooling successfully reads the empty timing breakdown;
the whole-step median remains available. Combined trial 1764704 is now
running with the same longer sampling window and download overlap enabled.

The expanded CPU regression suite passed **91 tests, six skips** in 511.66 s
(`cpu-final-regression.xml`), covering LSRK54, initial noise fusion, minimum
memory, allocator policy, runtime loop/step contracts, scaling summary,
FERK4, owned tiles and bounded maps. The six skips are exactly the two
GPU-pinned coupled timing modes, two native pool ownership modes and two
GPU compiler-workspace tests; separate GPU gates cover those paths.

### Final combined result and completion audit

Job **1764704** completed in 13:37 on jpbo-010-44, one node/four GPUs,
with five warmup and 20 measured steps. Median **13.8612033095 s/step**,
range 13.8452424390--13.8830797160 s. True final Maxwell relative residual
9.854195e-11 (42 iterations), Ohm 7.007382e-11 (5 iterations), all final
distribution/field arrays finite. Compared with matched longer baseline
1764680 (15.1337973620 s), download overlap saves 8.41% of timestep time.

GPU0 live peak: **87,802,216,448 bytes**; other GPUs: 87,321,672,192.
End live occupancy: 44,446,353,920 and 43,959,016,192 bytes respectively.
Each pool reserved 91,804,923,392 bytes. Physical HBM peaks: 87.876,
87.848, 87.858 and 87.860 GiB. Grace node0--3 MemUsed baseline/peak:
62,915,084,288 and **261,161,549,824 bytes**. These whole-node host samples
include operating-system and other usage. No continuing live-memory growth
occurred across the 25 total steps. All optimization jobs are terminal;
there are no pending submissions at handoff.

Requirement-by-requirement evidence:

- Fixed physics/grid and one-node capacity: original params explicitly retain
  rz=0.00136, phi32/vp80/mu20/species2, GMG4 and dt=0.0004; job start/model
  records confirm FE-LSRK54, four GPUs, 2/1/1/2 ownership, 212,387 RZ rows,
  FP64 f and the explicit cap-60 policy. Slurm and physical samples confirm
  successful one-node completion, without unified-memory oversubscription.
- Bounded buffers and transfers: full-size compiler probes and GPU workspace
  tests check zero-temporary donated f updates and direct tiled residual
  outputs; fused initialization removes the second full broadcast input.
  The host residual schedule retains one f in HBM, a Grace residual register,
  bounded backward-plane/workspace tiles and at most one outstanding D2H
  source. No endpoint f/RHS history or new inner-tile collective is retained.
- Numerical validation: full-size fixed-field native/JAX residual replay
  1764440 checked every f value with zero error. Coupled full-storage GPU
  fixtures cover bootstrap, extrapolation, both timing modes and ownership.
  RK conditions/nonlinear fourth-order tests, expanded GPU gates and the
  91-pass CPU regression suite supplement final full-case residual/finite
  checks. The fixed-field replay is not misrepresented as a full-size coupled
  trajectory comparison; this hybrid has its documented stability limits.
- Evidence-driven selection: native pinned reuse eliminates repeated host
  allocation cost; caching removes large platform-allocation overhead; width
  four beats widths two/eight under caching; upload prefetch is not selected
  because its net gain was negligible; bounded downloads produce a measured
  gain; disabling detailed timers has a small measured effect. Cap 60 restores
  true field convergence without sacrificing the major speedup.
- Reproducibility: the exact launch recipe above matches the completed job;
  its shell syntax and the empty-timing JSON summary path were checked. Prior
  integrators/defaults remain unchanged and experiments are explicit opt-ins.
  Work remains uncommitted; no commit or push was requested for this goal.

The main remaining costs are tile RHS evaluation and required residual
movement. This pass has tested the practical tiling/allocator/transfer choices
above. More aggressive resident caches would reduce the remaining HBM margin,
while precision or integrator changes would require a separate accuracy study.
The exact H2D-prefetch scheduling cause remains unresolved because all three
profiler attempts failed; no profiling-derived performance claim is made.
