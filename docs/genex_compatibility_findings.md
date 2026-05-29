# GENEX Compatibility Findings

This note records implementation details found while debugging the direct
one-level TCV case.  These are not general gyrokinetic identities; they are
GENEX/PARALLAX compatibility constraints that GeneJAX must preserve when the
goal is bit-level or near-bit-level audit alignment.

## Reference Case

Primary case:

```bash
case/genex_tcv_direct_1level
case/genejax_tcv_direct_1level
```

The case uses:

- `dt = 0.00004`
- `n_timesteps = 10`
- one multigrid level, effectively direct field solves
- deterministic initial perturbation
- `steps_diagnostics = 1`
- `steps_checkpoint = 10`

The expected post-fix 10-step agreement is approximately:

```text
final checkpoint:
  ions      rel_l2 ~= 1e-15
  electrons rel_l2 ~= 1e-13

final fields:
  phi       rel_l2 ~= 5e-12
  A_par     rel_l2 ~= 3e-11
```

## Comparison Scope

Be careful with `--max-frames 1` in timestep visualization/comparison tools.
For GENEX diagnostic files, frame 1 is usually the initial or first available
diagnostic frame, not necessarily a checkpoint-to-checkpoint one-step audit.
For true one-step verification, run a case with:

```text
n_timesteps = 1
steps_checkpoint = 1
```

and compare `part_1/checkpoint_1.nc` against `part_2/checkpoint_1.nc`.

## PARALLAX Field-Line Tracing

The local PARALLAX RK4 trace patch reads these environment variables:

```bash
PARALLAX_TRACE_INTEGRATOR=rk4
PARALLAX_TRACE_RK4_SUBSTEPS=1
```

The older names below are stale for the current patched build and do not select
the RK4 tracer:

```bash
PARALLAX_FIELDLINE_INTEGRATOR
PARALLAX_FIELDLINE_SUBSTEPS
```

Using the stale names makes GENEX generate field-line maps with the default
tracer while GeneJAX audit code generates RK4 maps.  The base magnetic fields
still agree, but the map matrices and field-line lengths do not.  This produces
rapid timestep divergence that is much larger than normal floating-point
accumulation.

A healthy mesh audit has:

```text
passed=True
fll_* max_abs ~= 1e-15
map_matrix i/j identical
map_matrix val max_abs ~= 1e-13
```

## BGK Coulomb Logarithm Cache

GENEX's BGK collision operator computes the Coulomb logarithm only on the first
operator application:

```fortran
if(.not. this%is_initialized) then
    call calc_collog(da_moments, this%da_collog)
    this%is_initialized = .true.
endif
```

After that, `this%da_collog` is reused for later RK stages and later
timesteps.  GeneJAX must use the same cached `collog` when running in
GENEX-compatible mode.

The first failing step before this fix was:

```text
step2 stage1:
  stage_state   passed
  static_rhs    passed
  ohms_state    passed
  pre_dynamic   failed
```

`pre_dynamic_rhs` is `static_rhs + collisions`, so this isolates the issue to
the collision contribution.  Replaying step 2 stage 1 with a per-step `collog`
gave:

```text
collision_rhs/electrons max_abs ~= 5.34e-07
collision_rhs/ions      max_abs ~= 7.17e-09
```

Replaying with the GENEX-style cached `t=0` `collog` gave:

```text
collision_rhs/electrons max_abs ~= 1e-14
collision_rhs/ions      max_abs ~= 3e-16
```

This was the main source of the earlier `phi` drift.  After caching `collog`,
10-step `phi` moved from roughly `1e-6` relative L2 to roughly `1e-10`.

## RK4 Stage 3 `A_par`

The direct 1-level case must solve Ampere normally at RK4 stage 3.  A temporary
GeneJAX compatibility rule that reused stage-2 `A_par` at stage 3 matched one
older small-step audit setup, but it is wrong for the current direct 1-level
GENEX case.

With `dt = 4e-4`, stage-level hot-path replay showed:

```text
with stage3 stage2-A_par reuse:
  stage3 A_par max_abs ~= 4.10e-05
  stage3 combined_rhs/electrons max_abs ~= 2.54e-05
  final A_par max_abs ~= 1.11e-08

with fresh stage3 Ampere solve:
  stage3 A_par max_abs ~= 1e-11 class
  stage3 combined_rhs/electrons max_abs ~= 2e-11 class
  final A_par max_abs ~= 6.95e-14
```

So the current GENEX-compatible RK4 rule is:

- stage 2 solves `phi` and `A_par`
- stage 3 solves `phi` and `A_par` again from the stage-3 distribution
- final fields are solved from the RK4-combined distribution

### Source Of The Earlier Misread

The earlier stage-3 reuse conclusion came from over-interpreting one stage-dump
observation instead of first anchoring it to the GENEX control flow.  In one
small-step audit setup, the dumped stage-2 and stage-3 `A_par` arrays appeared
identical, and this was interpreted as an algorithmic rule.  That inference was
wrong.

The GENEX source confirms the actual path:

- `src/timestep/rk4_s.f90`: stages 2-4 rebuild an increment state from
  `initial_state + node(j) * dt * k`, then call `step_evolve`.
- `src/timestep/timestep_s.f90`: inside `step_evolve`, every stage with
  `current_stage /= 1` calls `solve_maxwells_eq`.
- `solve_maxwells_eq` calls `op_solve_amps_law`, so parallel Ampere is solved
  again and `A_par` is updated for stages 2, 3, and 4.

Likely contributors to the misleading dump observation were: the dump insertion
point not being a complete statement of algorithm semantics, small `dt` making
stage-2/stage-3 differences easy to miss, and the fact that dump labels encode
an observation point rather than the full field-update history.

Rule for future audits: use stage dumps to localize numerical differences, but
confirm algorithmic conclusions against the source control flow before changing
the production implementation.

## Stage Dump Audit

The local GENEX source can be instrumented with `GENEX_STAGE_AUDIT=1` to write
binary stage dumps:

```bash
GENEX_STAGE_AUDIT=1 \
PARALLAX_TRACE_INTEGRATOR=rk4 \
PARALLAX_TRACE_RK4_SUBSTEPS=1 \
mpiexec -n 1 /path/to/genex -o ./ params_in.txt
```

The dump files are named:

```text
stage_audit_stage_state_s<stage>_r<rank>.bin
stage_audit_static_rhs_s<stage>_r<rank>.bin
stage_audit_pre_dynamic_rhs_s<stage>_r<rank>.bin
stage_audit_ohms_state_s<stage>_r<rank>.bin
stage_audit_combined_rhs_s<stage>_r<rank>.bin
stage_audit_final_state_s4_r<rank>.bin
```

The file names do not include timestep.  GENEX opens them with replace
semantics, so a multi-step run leaves dumps for the last timestep only.  To
audit step 2, run `n_timesteps = 2` and provide GeneJAX with a restart created
from GENEX step 1.

Use:

```bash
PYTHONPATH=src python tools/runtime_stage_audit.py \
  --dump-dir /path/to/genex_case \
  --params /path/to/genex_case/params_in.txt \
  --mesh /path/to/genex_case/mesh.nc \
  --equilibrium /path/to/genex_case/TCV-X21.nc \
  --restart /path/to/restart_for_audit.h5 \
  --output /private/tmp/runtime_stage_audit.json \
  --spline-backend parallax-numpy \
  --rk4-substeps 1
```

## Practical Debugging Order

When a GENEX/GeneJAX timestep comparison diverges:

1. Check mesh products first with `tools/genex_parallax_audit.py`.
   Map matrix index mismatches point to tracing or topology, not RK4.

2. Compare a true one-step checkpoint case.
   If this passes but 10 steps drift, inspect cached state and stage ordering.

3. Use stage dumps to find the first failing label.
   `stage_state` failure means the RK accumulation or previous stage fields
   differ.  `static_rhs` failure points to static Vlasov terms or field inputs.
   `pre_dynamic_rhs` failure with passing `static_rhs` points to collisions.
   `ohms_state` failure points to Ohm inputs or solve.  `combined_rhs` failure
   with passing previous labels points to dynamic RHS.

4. For field diagnostics, distinguish final field solve error from distribution
   error by re-solving fields from both final checkpoints with the same solver.

These checks avoid confusing a downstream amplified field difference with the
first implementation difference that caused it.
