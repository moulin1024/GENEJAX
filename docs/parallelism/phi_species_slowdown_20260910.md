# Phi/species slowdown diagnosis, 2026-09-10

The 1×1 slowdown is reproducible without phi/species sharding. It is a
velocity-grid-shape performance cliff in the production static Vlasov kernel.
The earlier explanations involving a GMG configuration change or 1×1 dispatch
were incorrect for the two benchmark jobs being compared.

## Controlled timestep profiles

Job 30136858 completed on an A100 on ravg1002. All four experiments used the
same 40,986-point spatial mesh, 16 phi planes, two species, five GMG levels,
fp32 preconditioning, tolerance 1e-10, absolute tolerance 1e-12, maximum 50
iterations, and RK4 dt=0.0004. The only input differences were vp and mu counts.
Means below use steps 3–4, excluding compilation and initial warmup. Profiling
synchronizes each component, so totals are slightly above unprofiled timings.

| Velocity grid | Execution | Total s/step | Static + collision s/step | Maxwell s/step | Ohm s/step |
|---|---|---:|---:|---:|---:|
| 40×10 | phi_species 1×1 | 1.0293 | 0.6527 | 0.1487 | 0.0334 |
| 40×10 | ordinary single | 1.0361 | 0.6534 | 0.1500 | 0.0334 |
| 20×16 | phi_species 1×1 | 5.3751 | 5.0312 | 0.1514 | 0.0339 |
| 20×16 | ordinary single | 5.3785 | 5.0294 | 0.1540 | 0.0352 |

The final measured step has identical solver iteration counts in all four
experiments: Maxwell stages [0, 13, 10, 13], Ohm stages [3, 4, 4, 4].
The additional 4.38 seconds in static/collision explains the entire net slowdown;
most other distribution-sized operations get faster on the smaller grid.

## Isolated RHS measurements

Job 30137030 separated static Vlasov and collision evaluations at a frozen
initial physical state. Compilation and the first invocation were excluded.

| Velocity grid | Mu scheduling | Static Vlasov s/call | Collision s/call | Fused RHS s/call |
|---|---|---:|---:|---:|
| 40×10 | default vmap | 0.1487 | 0.0141 | 0.1636 |
| 20×16 | default vmap | 1.2457 | 0.0107 | 1.2573 |
| 20×16 | sequential lax.map | 0.4864 | 0.0110 | 0.5012 |

The existing `GENEJAX_STATIC_LAX_MAP_AXES=phi,mu` option reduces the affected
kernel time but is not a validated production fix. Static-kernel temporary
allocation increases from about 1.38 GB to 5.07 GB. Full timestep accuracy and
multi-GPU scaling were not tested with this option.

The relevant implementation is `src/genejax/kinetic/static_operator.py`:
`static_toroidal_kernel`, `static_species_kernel`, and the mu vmap/lax.map selection.
Both grids use the same physics path. Optimized GPU HLO differs in fusion and
layout; at this stage hardware attribution was unverified. The follow-up below
confirmed register spilling through a kernel-level GPU trace and assembly.

## Follow-up: register spilling confirmed

Subsequent tracing and assembly inspection identified severe register spilling
in the new grid's toroidal mapped-reduction fusion. This resolves the previously
unverified hardware mechanism above.

Nsight Systems job 30137272 captured one warmed static Vlasov call for each grid,
using `--cuda-graph-trace=node` to expose kernels inside JAX's CUDA graphs.

| Metric | 40×10 grid | 20×16 grid |
|---|---:|---:|
| Hotspot kernel | `loop_transpose_fusion` | `loop_multiply_transpose_fusion` |
| Invocations per RHS | 16 | 16 |
| Total hotspot time | 76.924 ms | 1194.222 ms |
| Mean time per phi plane | 4.808 ms | 74.639 ms |
| Registers/thread (runtime trace and assembler agree) | 92 | 32 |
| Block size | 128 threads | 128 threads |
| A100 assembler stack frame | 0 bytes | 2720 bytes |
| Assembler-reported spill stores | 0 bytes | 5604 bytes |
| Assembler-reported spill loads | 0 bytes | 7688 bytes |
| Local-load instructions in disassembly | 0 | 1062 |
| Local-store instructions in disassembly | 0 | 744 |

The spill byte counts are compiler statistics, not measured dynamic DRAM traffic.
The disassembly counts are static instruction counts, not execution counts.
The near-register-limit stencil/update kernel is *not* the regressing kernel:
its total time decreases from 42.45 to 31.11 ms per RHS.

The hotspot maps back to `padded_map_apply` and `y_first_hyper_toroidal` in
`src/genejax/kinetic/_stencils.py`. These gather the toroidal neighbor-plane
distributions through padded spatial interpolation maps and reduce their weights.
Changing the velocity shape changes XLA's fusion choice: the old fusion returns
four mapped arrays; the new fusion also incorporates velocity-derivative work
and returns five arrays. The new GPU assembly repeatedly spills temporaries to
thread-local stack storage. Local memory is backed by device memory and caches,
so these accesses add work absent from the register-resident old kernel.

This is a compiler fusion/register-allocation performance cliff, not five times
as much physics work. The exact compiler heuristic that selects the pathological
allocation remains uninvestigated. The production fix below separates this
fusion and validates numerical agreement and multi-GPU scaling.

Nsight Compute failed for both shapes with a driver-resource-unavailable error.
Consequently no hardware-counter occupancy, cache-hit, or DRAM-traffic claims
are made. The spill evidence instead comes from compiling the captured PTX with
CUDA 13.0.1 `ptxas -arch=sm_80 -v` and inspecting the resulting cubins with
`cuobjdump --dump-sass --function ...`. Its register counts match the actual
Nsight runtime kernel records.

Artifacts:

- `local_artifacts/phi_sp_trace_30137272/{old,new}.nsys-rep` and `.sqlite`.
- `local_artifacts/phi_sp_assembly_30137456/old/module_0936.jit_static.ptx`.
- `local_artifacts/phi_sp_assembly_30137456/new/module_0932.jit_static.ptx`.
- The assembly directories also contain optimized LLVM IR and HLO.
- `tools/submit_trace_phi_species.sh` reproduces graph-node traces and attempts counters.
- `tools/submit_dump_phi_species.sh` reproduces the focused assembly dump.

The first graph-level trace (30137159) was cancelled because it hid graph-internal
kernels. A broad LLVM-pass dump (30137405) was also cancelled; approximately
11 GB of regenerable intermediate pass files were removed, preserving logs and
final outputs. The focused replacement (30137456) completed successfully.

These diagnosis experiments did not change the production kernel. The
subsequent implementation and validation are described below.

## Production fix: separate derivatives and batch species arrays directly

`static_species_kernel` now places an identity `jax.lax.optimization_barrier`
between the mapped toroidal/velocity derivative construction and its stencil
consumers. This prevents the pathological combined fusion without changing
the interpolation or derivative formulas. Experimental interpolation reshapes
were not retained.

Both toroidal entry points now vmap directly over distribution and derivative
arrays on their species axis, instead of vmapping integer indices into those
arrays. The index-based form generated distribution-sized species all-reduces
in the two-GPU static operator. Direct array batching keeps this work local.

Final isolated static-kernel probe 30137701 measured approximately 0.0943 s/call
on one GPU and 0.0480 s/call on two species-sharded GPUs. Before the fix, the
one-GPU value was 1.2457 s/call. The barrier-only assembly probe 30137539 showed
zero spills in both the separated mapping and stencil kernels; the final
two-GPU stencil assembly likewise has zero spills. The old 40×10 grid's
barrier-only probe remained approximately unchanged (0.151 versus 0.149 s/call).

Regression coverage includes numerical interpolation checks for both velocity
shapes and a production static-operator test that compares species-sharded
outputs with the unsharded result and rejects all-reduce/all-gather operations
in its compiled HLO. The targeted CPU suite passed 22 tests, and the added
species-locality test passed separately (23 tests total).

### Full-timestep validation

Job 30137729 completed successfully on one gpudev node with A100 GPUs.
All layouts retain phi–vp–mu–species = 16–20–16–2, RZ spacing 0.0032,
the same 40,986-point mesh, and the solver/time-step settings above.
Each mean includes five warmed steps after two excluded warmup steps.

| Phi × species | Before, job 30136602 (s/step) | Fixed (s/step) | Improvement |
|---|---:|---:|---:|
| 1×1 | 5.350 | 0.7447 | 7.18× |
| 1×2 | 4.667 | 1.1695 | 3.99× |
| 2×2 | 4.620 | 1.7417 | 2.65× |

The fusion regression is removed, but the complete timestep still does not
scale with GPU count. Near-ideal species scaling of the isolated static
operator does not imply whole-timestep scaling. Remaining bottlenecks require
separate component profiling; these results do not establish their cause.

Artifacts are in `local_artifacts/phi_species_30137729/{1x1,1x2,2x2}`.
`tools/compare_phi_species_scaling.py` compares their initial/final distributions
and all four saved fields with the pre-fix 1×1 and, for multi-GPU layouts,
the fixed 1×1 result. Run it with that artifact root and
`--baseline local_artifacts/phi_species_30136602/1x1`.

The comparison completed successfully; `comparison.json` records all checks.
Every saved array was finite. Across baseline and cross-layout comparisons,
the largest final-distribution relative L2 error was 2.72e-16 and the largest
final-field relative L2 error was 7.09e-13. Including initial fields, the maximum
relative L2 error was 6.77e-10 and normalized maximum error was 1.15e-9;
all checks passed the specified 1e-8 tolerance. This validates the seven-step
benchmark, not long-time trajectory equivalence.

## Follow-up: full-timestep scaling bottlenecks

After the derivative-fusion fix, job 30138328 profiled the exact same grid and
solver settings across all three layouts. Means of warmed steps 3–4:

| Phi × species | Total (s/step) | Static + collision | Maxwell solver | Ohm solver |
|---|---:|---:|---:|---:|
| 1×1 | 0.7634 | 0.4236 | 0.1509 | 0.0330 |
| 1×2 | 1.1897 | 0.9031 | 0.1512 | 0.0339 |
| 2×2 | 1.7721 | 1.5143 | 0.1580 | 0.0404 |

Moments and RK updates get faster with more GPUs; static plus collision
accounts for the net regression. Production GPU HLO identifies two causes:

- The unrolled collision alpha-species loop slices `f_stack[alpha]`, dropping
  its ownership axis. SPMD emits species all-reduces on full velocity arrays,
  including `[16,1,40986,20,16]` and `[16,40986,20,16]` in 1×2 (1.68 GB each).
  Cross-species physics requires moments from other species, not their full
  distributions. Directly batching alpha-species arrays preserves ownership.
- The global phi `lax.map` evaluates all 16 planes on each phi partition and
  communicates dynamically selected distribution planes inside that loop.
  `kinetic/phi_species.py` now uses `shard_map` to exchange two periodic halo
  planes in each direction once per static RHS, then calls the existing
  center-plane kernel on only the owned planes. Geometry and stencil formulas
  are unchanged. A separate branch handles one owned phi plane correctly.

The mesh-local static callable is installed in a run-owned model copy only for
native `phi_species` execution. Other execution paths retain their existing
static kernels. Collision batching preserves support for species offsets and
structured distributions.

Tests check numerical agreement of mesh-local and global static evaluation,
including one-plane-per-shard partitions, and reject all-reduce/all-gather in
the static executable. Collision tests check numerical agreement and reject
collectives larger than a six-moment buffer.

Baseline component reports and optimized HLO:
`local_artifacts/phi_sp_profile_30138328/{1x1,1x2,2x2}*`.
Reproduction: `tools/submit_profile_phi_species_scaling.sh`.

### Scaling after local-communication fixes

Job 30138473 completed on one gpudev node with the same 16–20–16–2 grid,
RZ spacing, mesh, and solver settings. Five warmed steps per layout:

| Phi × species | Before (30137729), s/step | Fixed, s/step | Speedup vs fixed 1×1 |
|---|---:|---:|---:|
| 1×1 | 0.7447 | 0.7431 | 1.00× |
| 1×2 | 1.1695 | 0.4835 | 1.54× |
| 2×2 | 1.7417 | 0.3745 | 1.98× |

The four-GPU case improves 4.65× over its previous result, without regressing
the one-GPU case. This restores scaling but does not claim ideal four-GPU
efficiency. The follow-up component profile is job 30138474.

That profile completed successfully. Means of warmed steps 3–4:

| Phi × species | Profiled total | Static + collision | Maxwell solver | Ohm solver |
|---|---:|---:|---:|---:|
| 1×1 | 0.7600 | 0.4216 | 0.1500 | 0.0330 |
| 1×2 | 0.5034 | 0.2176 | 0.1513 | 0.0338 |
| 2×2 | 0.3986 | 0.1418 | 0.1573 | 0.0403 |

All values are seconds per step. Explicit section synchronization makes these
totals slightly higher than unprofiled timings. Static plus collision now
scales 2.97× from one to four GPUs. Maxwell/Ohm solves remain approximately
constant and consume about half of the profiled four-GPU timestep, limiting
whole-step scaling. Their internal scalability is not changed by this fix.

Final GPU HLO confirms moment-sized species gathers and two boundary-plane
distribution permutes, shape `[2,1,40986,20,16]`, before local static evaluation.
The former distribution-sized species all-reduces and repeated global-plane
collectives are absent from the fixed pre-dynamic kernel. Reports and HLO are
under `local_artifacts/phi_sp_profile_30138474`.

The targeted CPU suite passed 47 tests covering static/collision numerical
agreement, native sharding, local collectives, runtime ownership, and profiling.
Static-error lint and `git diff --check` also passed.

Saved-state validation passed for all three layouts against job 30137729's
1×1 result, and for both multi-GPU layouts against the fixed 1×1 result.
All initial/final distributions and phi/apar/bpar/epar fields were finite and
passed relative L2 and normalized-maximum-error checks at tolerance 1e-8.
The maximum final-distribution relative L2 error was 4.60e-16; the maximum
final-field relative L2 error was 2.95e-13. Including initial fields, the maxima
were 9.03e-10 relative L2 and 1.26e-9 normalized maximum error. These are
seven-step checks, not a claim of long-time trajectory equivalence.

Full results: `local_artifacts/phi_species_30138473/comparison.json`.
Reproduce with `tools/compare_phi_species_scaling.py
local_artifacts/phi_species_30138473
--baseline local_artifacts/phi_species_30137729/1x1`.

## Earlier artifacts and reproduction

- `local_artifacts/phi_sp_diagnose_30136858/*.json`: component times and solver diagnostics.
- `local_artifacts/phi_sp_probe_30137030/{old,new,new_serial_mu}/report.json`: isolated timings and compiled memory statistics.
- The probe directories also contain optimized `static.hlo.txt`, `collision.hlo.txt`, and `fused.hlo.txt`.
- `tools/submit_diagnose_phi_species.sh`: four controlled timestep profiles.
- `tools/submit_probe_phi_species_rhs.sh`: three isolated RHS comparisons.

Both Slurm scripts use the gpudev partition and one A100. They create fresh
output directories keyed by job ID.
