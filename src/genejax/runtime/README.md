# runtime

Owns planning, execution lifecycle, and the runtime event stream.

Allowed responsibilities:

- combine case, model, state, sharding, backend lowering, and timestep policy
- emit lifecycle events
- provide one shared production/profile/memory path

Forbidden responsibilities:

- command-line parsing
- direct output formatting
- memory sampling
- duplicating physics algorithms for diagnostics
- importing legacy `genejax`

## Prepared runs and retention

`PreparedRun` owns a `RuntimePlan` with per-run solver resources and a reusable
step callable. Reprepare after replacing the model or initial collision inputs;
prepared runners reject stale inputs. `ExecutionSpec` carries execution choices.

`RunRetention` defaults to no state/event history. `RuntimeRunResult` carries
completed-step and event counts independently. Workflow-owned sinks stream
output; the runtime never closes caller-owned observers. See
[hardening](../../../docs/overview/runtime_hardening.md) for migration examples.
