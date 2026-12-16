# Redundant field solves

Opt in with `GENEJAX_FIELD_OWNERS=phi` and
`GENEJAX_FIELD_OWNER_PLACEMENT=redundant` on the bounded phi/species/mu
runtime. The default remains `mu_zero`; the experimental
`mu_round_robin` mode retains one solver per phi block.

The redundant mode runs Maxwell and Ohm solves on every species/mu
replica of each owned phi block. Source moments and initial guesses are
already replicated. Each RZ linear system stays entirely on one GPU;
distribution ownership, solver tolerances, precision, CSR interpolation,
and FERK4 endpoint RHS caching are unchanged.

The owner conditional and field-output psums disappear. Source-moment
reductions still precede the solve, and six Maxwell diagnostic scalars
or three Ohm diagnostic scalars are max-reduced first through the existing
species/mu groups and then through the phi groups. At 16 x 1 x 4 x 2 these
groups contain eight and sixteen GPUs, respectively, never 128 GPUs.
An `optimization_barrier` between the reductions is essential: GPU XLA's
AllReduceFolder otherwise merges consecutive maxima into a full-mesh
all-reduce. CPU compilation alone did not catch this. The barrier does not
stage data on the host or change the mathematical maximum; tests deliberately
make replicas disagree, rather than assuming their diagnostics are identical.
This is not a communication-free timestep. Extra local solver
work and workspace trade against broadcast synchronization and owner
imbalance; benchmark both time and the maximum live allocator peak.

Six CPU tests in `tests/test_phi_field_owner.py` passed for the default,
round-robin and redundant modes, with and without mu sharding. Runtime
callbacks check the exact executing replicas, numerical tests check fields
and global diagnostics, and redundant-mode jaxprs contain no field psum.
The multi-host reference worker also checks that every replica executes
in redundant mode and compares four FERK4 steps against an unsharded run.
Both the unit test and multi-host worker now inspect **optimized** HLO,
including asynchronous GPU all-reduces, to reject a full-mesh diagnostic group.

Historical 2026-09-11 rz=0.0024 trial (pre-HYPRE GMG4; current `main` uses
HYPRE XLA FFI): benchmark job 1760499 is
16 x 1 x 4 x 2 on 128 GPUs; numerical gate 1760500 uses the small
production-velocity case on four hosts. Both were submitted with the
validated CSR/tuple-stencil setup, conditional striped halos, local prefix
unroll disabled, GMG4 with smoother loop unroll 10, and 90% HBM allocation.
The original redundant run completed at 0.1815373435 s/step (45.47%);
gate 1760500 passed. The owner-solve comparator is job 1760448:
0.1779633265 s/step (46.38%), 7.426 GB maximum live peak/GPU.

The accepted four-GPU reference is 2.6413000685 s/step (job 1760393).
Exceeding 50% efficiency at 128 GPUs requires less than 0.1650812543
s/step. Do not infer that the threshold has been met from submission
or finite-output checks alone.

## Launch-overhead optimization (2026-09-11)

`GENEJAX_BATCH_FIELD_DISPATCH=1` submits the two four-field FERK4
extrapolations together and unpacks each diagnostic matrix/vector in one
compiled dispatch. This removes many separate scalar indexing and field
launches. It does not add a distribution buffer or pack/copy the distribution.
History, source moments, solver tolerances, FP64 arithmetic and endpoint RHS
buffer ownership are unchanged.

The worker preserves submission `XLA_FLAGS` across module loading and appends
them to the module's CUDA data-directory setting. Previously the JAX module
silently overwrote compiler experiments. Always inspect the start-event
environment: job 1760703 was intended to enable conditional command buffers
but actually ran with defaults, as did the command-buffer portion of 1760716.
Neither is evidence about conditional command-buffer performance.

All measurements below use the median of the per-step slowest rank, after
five warm-up steps, with 20 measured steps and all 32 ranks completing with
finite outputs. Memory is the maximum live allocator peak over all 128 GPUs,
not the reserved 90% pool. Section timing remains enabled, as in the baseline.

| Job | Actual configuration | Seconds/step | Efficiency | Peak GB/GPU |
| --- | --- | ---: | ---: | ---: |
| 1760702 | Hierarchical diagnostics, compiler barrier | 0.1851301175 | 44.59% | 7.426 |
| 1760703 | Same; module discarded requested graph flag | 0.1863992975 | 44.28% | 7.426 |
| 1760716 | Hierarchical diagnostics + batched field dispatch | 0.1679940770 | 49.13% | 7.426 |
| 1760726 | Above + conditional command buffers (flag verified) | 0.1625987190 | 50.76% | 7.426 |
| 1760779 | Independent repeat of 1760726 | 0.1643341075 | 50.23% | 7.426 |

Validation: 39 CPU regression tests passed with batched dispatch, redundant
solves and tuple stencils enabled. Four-host GPU gate 1760717 passed for
batched dispatch, including the retained endpoint derivative and optimized
diagnostic group sizes. GPU unit audit 1760698 passed after reproducing the
AllReduceFolder regression without the barrier in 1760683.

Conditional command-buffer execution uses
`--xla_gpu_enable_command_buffer=+CONDITIONALS`, now verified in the recorded
environment. Benchmark 1760726 crossed the 50% threshold with all ranks
finite and no peak-memory increase. Four-host gate 1760727 passed with that
flag genuinely enabled. Independent repeat 1760779 also completed with all
ranks finite and crossed 50% (50.23%). Both runs meet the goal, but the margin
is narrow; this is not evidence of a large margin against cluster variability.

Reproduction on this workspace (same mesh, five warm-up + twenty measured
steps, 32 nodes / 128 GPUs):

```sh
bash /e/scratch/training2644/run_genex/submit_rz0024_128_probe.sh redundant-batched 20
```

The three changes from the original redundant path are the compiler-protected
hierarchical diagnostic maxima, `GENEJAX_BATCH_FIELD_DISPATCH=1`, and the
preserved `--xla_gpu_enable_command_buffer=+CONDITIONALS` flag. Owner solving
and compiler defaults are still available; these opt-ins are not silently
applied to the one-node memory-fit baseline.
