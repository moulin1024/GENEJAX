# Test suite

The suite covers numerical correctness, solver integration, runtime output and
restart, distributed communication, invalid-input handling, and package
boundaries. Cases generate their own test data; multiprocess gates remain opt-in.

Keep tests that can identify an observable regression. Prefer independent
numerical references and realistic behavior over assertions that repeat a
constructor, configuration literal, or helper's implementation. Do not add
file-length tests; `tools/report_module_sizes.py` provides an informational
size report. Keep one architecture guard for each dependency rule.

Keep the complete suite within 200 expanded cases, including parametrized and
opt-in tests. Prefer replacing overlapping coverage rather than hiding tests
behind markers or combining unrelated assertions to disguise the count.

The retained coverage is organized around:

- Independent Maxwell/Ohm references, finite-difference primitives, kinetic
  terms, and HYPRE manufactured solutions.
- Real coupled RK stages and production workflows, including field placement,
  output cadence, restart, bounded retention, and failed-run recovery.
- Actual local/JAX data movement, uneven shards, halo boundaries, and four-axis
  multiprocess parity.
- Public CLI behavior, serialization, invalid inputs, and package boundaries.

Intermediate mock-only execution, lowering, and record-forwarding layers are
covered through those integration paths instead of separate test modules.
The single-process materialization test retains every distribution axis; its
redundant even-size variant was removed because no partition occurs there.
Multi-rank even/uneven coverage remains intact.

On the cluster, run validation on an allocated compute node:

```bash
mkdir -p logs
GENEJAX_TEST_PYTHON=/path/to/environment/bin/python sbatch tools/sbatch_tests.sh
```

Submit from the repository root. The launcher refuses to run without a Slurm
allocation. Do not execute the suite on a login node. Results go to
`logs/genejax_tests_<job-id>.out` and `.validation/pytest.xml`.

The `gpu` marker runs only when JAX exposes a GPU. The circular electromagnetic
MMS test generates its own equilibrium and mesh, exercises the coupled
production HYPRE/RK4 workflow, and checks analytic accuracy, output, and restart. The larger convergence
study is an optional developer tool.
See [circular MMS](../docs/validation/circular_mms.md) for the equations and
single-GPU invocation.

CI runs this suite once per CPU, CUDA, and AMD ROCm backend. CPU enables two
virtual JAX devices and checks emulated phi-sharded workflow parity at every
step against single-process execution. See [backend CI](../docs/validation/ci.md)
for runner setup, backend checks, and test reports.

The native direct fallback is checked against independent SciPy sparse solves,
including pivoting and singular systems, and through the phi workflow parity
test. These checks execute on every backend, even where native dispatch must
be forced to exercise the ROCm path.
