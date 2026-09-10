# Runtime Step Runner

The runtime step runner is the first runtime skeleton. It owns lifecycle events
around an injected timestep function, not timestep implementation details.

```text
RuntimePlan + DynamicState
  -> run_one_step(step_function=...)
  -> RuntimeStepResult
```

The multi-step loop wraps the same single-step runner:

```text
RuntimePlan + DynamicState
  -> run_steps(num_steps, step_function=...)
  -> RuntimeRunResult
```

## Responsibilities

- hold a `RuntimePlan`
- call an injected step function
- emit `step_started`
- emit `step_finished`
- return the next `DynamicState`
- preserve diagnostics from the injected step function
- aggregate per-step results in the multi-step loop
- aggregate lifecycle events in execution order
- optionally dispatch events to runtime observers

## Non-Responsibilities

- parsing case files
- loading mesh artifacts
- constructing static model arrays
- building kinetic or field-solver inputs
- choosing backend lowering
- implementing observer behavior
- collecting timing or memory samples

## Records

`RuntimePlan` contains:

- `static_model`
- `dt`
- optional `stepper`
- metadata

`RuntimeStepResult` contains:

- `state`
- `diagnostics`
- `events`

`RuntimeRunResult` contains:

- final `state`
- per-step `RuntimeStepResult` records
- flattened runtime events

`RuntimeEvent` contains:

- `name`
- optional `step`
- JSON-friendly payload

## Current Validation

The runtime tests cover two levels:

- a fake step function validates event emission and diagnostics preservation
- a fake loop validates multi-step aggregation, zero-step runs, and negative
  step rejection
- a fake RK4 step function validates the intended runtime-to-timestep call
  shape:

```text
run_one_step
  -> injected step_function
  -> step_kinetic_field_rk
  -> RuntimeStepResult
```

The RK validation uses a fake stage evaluator. It does not load cases, build
meshes, solve fields, or import physics internals from the runtime layer.

## Dependency Direction

Allowed direct dependencies:

- `runtime`
- `model`
- `state`
- `timestep`

Forbidden direct dependencies:

- `kinetic`
- `field_solver`
- `math_ops`
- `mesh`
- `io`
- `backend`
- `cli`

The runtime can invoke injected timestep functions, but it must not import
physics or field-solver internals directly.

## Opt-in timestep component profiling

For single-layout GMG runs, enable synchronized component timing with:

```bash
python -m genejax.cli.run params_in.txt --field-solver gmg --sharding single \
  --profile --profile-warmup-steps 3 --output-dir profiled_run
```

The workflow writes `profiled_run/profile.json`, with one record per completed
step and mean, median, minimum, and maximum times after the configured warmup.
Warmup steps are ordinary simulation steps: they advance the state, count toward
`n_timesteps`, and remain in the records. If no steps remain after warmup, the
summary is `null`. No extra steps are run. The Python API exposes the same options
as `RunRequest.from_paths(..., profile=True, profile_warmup_steps=3)`.

All times are host wall seconds with device synchronization. Component calls
are summed across the entire RK4 timestep:

| Component | Included work |
| --- | --- |
| `static_rhs_collision` | Fused static Vlasov and collision RHS, composition, and any prescribed kinetic source |
| `exchange` | Zero for the supported single layout |
| `maxwell_solver` | Maxwell solves, including the endpoint solve |
| `ohm_solver` | Ohm solves |
| `maxwell_inputs_stage` | Maxwell inputs for the four RK stages, including stage Maxwell sources |
| `maxwell_inputs_endpoint` | Endpoint Maxwell inputs using the unchanged production endpoint builder |
| `ohm_inputs` | Ohm coefficients and source construction |
| `induction_rhs` | Dynamic induction RHS and addition to the pre-dynamic RHS |
| `rk_stage_update` | Three intermediate RK distribution updates |
| `rk_accumulation_initial` | First weighted accumulation into a new buffer |
| `rk_accumulation_update` | Three subsequent weighted accumulations with buffer donation |
| `input_synchronization` | Readiness waits and input inspection before all component calls |
| `rest` | Residual host orchestration, buffer release, record construction, uninstrumented source corrections, and profiling overhead |
| `total` | Complete synchronized timestep |

Input construction is excluded from solver timings. Input buffers are ready
before each component's timer starts; output buffers are ready before it stops.
Initial model/state construction, output, and observers are outside the timestep
timer. Per-step call counts make the covered evaluations explicit. Forced cases
also include their additional endpoint RHS and Ohm evaluations.

Profiling retains the production fused static RHS/collision kernel and records
its combined time. Schema `genejax.step_profile.v3` retains the combined
`static_rhs_collision` measurement from v2 and decomposes the former `rest`
into input construction, induction, RK updates, synchronization, and a smaller
residual. Every component time is exclusive; component times plus `rest` sum
to `total`. Call counts describe the number of evaluations within each step.
The endpoint builder keeps its original compilation boundaries, separate from
the stage input kernel.
Synchronization still adds overhead, so profiled totals need not match ordinary
steady-state timings. With profiling disabled, the existing fused execution path
is retained, and no profile file is written. Axis-sharded and direct-solver runs
currently reject profiling rather than reporting incomplete component timings.

Completed records are also written when the timestep loop raises an exception;
a failed, incomplete step is excluded. A process killed externally may not flush
the report. For callers using `build_step_context`, records are available at
`prepared.plan.stepper.profiler.records`; only `run_case` writes the JSON file.
