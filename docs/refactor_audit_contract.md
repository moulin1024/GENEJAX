# Refactor Audit Contract

The functional refactor is staged, but every stage must keep the lightweight
GENEX/PARALLAX alignment gate green.

## Default Stage Gate

Write transient reports under `/private/tmp` so stage checks do not mutate
tracked references:

```bash
PYTHONPATH=src pytest -q
PYTHONPATH=src python tools/genex_parallax_audit.py \
  --output /private/tmp/genejax_audit/parallax_audit.json
PYTHONPATH=src python -m genejax.workflows.runtime_cli \
  --output /private/tmp/genejax_audit/runtime_static_context_audit.json
PYTHONPATH=src python tools/compare_genex_genejax_timesteps.py \
  --genex-run-dir run_genex \
  --params run_genex/params_in.txt \
  --mesh run_genex/mesh.nc \
  --equilibrium run_genex/TCV-X21.nc \
  --initial-perturbation params \
  --max-frames 1 \
  --variables phi apar \
  --output-dir /private/tmp/genejax_audit/genex_genejax_compare_1step
```

Acceptance:

- pytest passes.
- Mesh and runtime audits report `passed=True`.
- The one-step timestep comparison keeps `phi` and `apar` relative L2 error at
  or below `1e-5`.

## Milestone Checks

The 10-step timestep comparison is a milestone check after larger model,
preprocessing, and final audit-boundary changes. It is not the default gate
because it is too slow for every mechanical stage.

For the 10-step milestone, compare only the final checkpoints.  Do not use the
per-frame diagnostic plotting path unless debugging a specific drift:

```bash
PYTHONPATH=src python tools/compare_genex_genejax_checkpoints.py \
  --genex-run-dir case/genex_tcv_direct_1level \
  --genejax-run-dir case/genejax_tcv_direct_1level/genejax_run_direct_10step \
  --part 2 \
  --atol 1e-10 \
  --output /private/tmp/genejax_audit/genex_genejax_checkpoint_10step.json
```

The RK4 stage dump audit is currently blocked by the old restart fixture
schema. It should become a milestone check after the restart fixture is
migrated to the current runtime schema.

Detailed implementation differences discovered through this audit path are
recorded in `docs/genex_compatibility_findings.md`.
