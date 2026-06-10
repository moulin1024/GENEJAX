# Chapter 10 · Validation

> Mirror: [Theory §10](../theory/10-validation.en.md)

## 10.1 Two Senses of Correct: Regression and Convergence

"Is it correct?" has, in fact, two meanings, with two different answers.

**First, does it reproduce the target implementation's discrete output? (regression / audit)** Both GENEX and the current Python GeneJAX compute a particular discrete scheme — the same FCI grid, the same stencils. The refactor computes the same scheme. So in a same-scheme comparison the differences should come from round-off, reduction order, and implementation detail — not from $O(h^k)$ truncation error. The current Python GeneJAX is used to hold a one-step internal regression through the migration; the true production audit target is the GENEX output fixtures. `test_run_workflow` carries both the live-GeneJAX one-step slices and the ten-step GENEX checkpoint/`em_fields` milestone.

**Second, does the discrete scheme approximate the true physics? (convergence)** Both the refactor and the old code are only discretizations; both differ from the true continuous solution by a truncation error $O(h^k)$ (the $\mathrm{sample}_g$ of Chapter 3, the FCI stencil of Chapter 5). To check this you need a problem **whose true answer you know** — a manufactured solution (MMS): pick an analytic field, put it through the operator, see what source it demands, then solve and check that you recover the analytic field, watching the error shrink as $h^k$ under refinement. `test_gmg_field_solver_mms` (the annulus MMS) does this for the field solve.

The two are different and must never be conflated:

- against a same-scheme reference: the target is round-off; the current production milestone uses a declared fixture error budget against the GENEX ten-step output.
- against the truth (MMS): $O(h^k)$.

The $+O(h^k)$ bookkeeping the book has carried since Chapter 1 is about the **second** — the gap between the discrete scheme and the truth. The **first**, regression, is about faithfully reproducing a fixed scheme, where the only gap is round-off.

> **Promise (Claim 10.1, regression / audit):** the refactor reproduces the target discrete scheme, so the selected outputs fall within the declared same-scheme error budget against the GENEX fixtures or the migration-period GeneJAX reference (an $O(\varepsilon_{\text{machine}})$-order target, not $O(h^k)$). Guarded by `test_run_workflow`.

> **Promise (Claim 10.2, convergence):** the discrete scheme converges to the true solution at $O(h^k)$. Guarded by `test_gmg_field_solver_mms` / MMS.

## 10.2 The Oracle Policy: GENEX is the Production Audit Target

The GENEX output fixtures are the production audit oracle. The current Python GeneJAX is used **only** as a migration-period regression reference, and **never** as a dependency the refactor imports (Chapter 1, and the README's import rule).

How does the comparison happen? The production audit goes through **files** (the checked-in GENEX checkpoints and em_fields, those NetCDF files); the migration regression may run the **live** current GeneJAX inside the test and compare arrays — `test_run_workflow` imports `genejax` only inside the test, while the `src` package never imports it.

Why does this boundary matter? If the refactor imported the old code, "reproduces the old code" would be circular, and the rewrite would no longer be independent. By keeping GENEX behind file fixtures, and the current GeneJAX in a test-only call, the refactor stands on its own feet, and the oracle is a genuine external check. The architecture test (the import guard) keeps `src` from ever importing `genejax`.

The current production audit gate:

```bash
GENEJAX_REFACTOR_GENEX_MILESTONE=1 \
  python -m pytest tests/test_run_workflow.py::test_tcv_direct_10step_genex_milestone_gate -q
```

One GENEX detail matters here: the BGK collision Coulomb logarithm is computed
from the initial distribution and reused as a cache for the whole run.  If the
refactor recomputes it every timestep, the first step still matches, but `phi`
drifts smoothly by about $10^{-6}$ starting at step two.  The runtime now uses
the GENEX semantics, and the ten-step gate checks the final checkpoint
distribution and fields with a uniform `1e-10` tolerance.

## 10.3 Claims-Tests Correspondence: the Book's Closure

Recall the design set down on the very first pages: two manuals, chapter for chapter, bound together by a registry of numbered claims; each claim appearing in three places — Theory (a theorem), User (a plain promise), and a test (an executable proof).

This chapter is where that structure closes upon itself. Every promise the book makes is, by construction, mechanically checkable: the registry lists each `Claim N.k` with its Theory §, its User §, and the test that guards it. The book does not merely **assert** its design; for each assertion it points to the code that verifies it.

One last walk along the spine, as a list of claims, each with its test:

| Claim | Statement | Test |
|---|---|---|
| 2.1 | model/state neutral in backend and coordinates | `test_architecture_layers` |
| 3.1 | single process is a layout | `test_sharding_*` |
| 4.1 / 4.2 | operator names carry no execution variant / $\sigma$ lax | architecture / communication contract |
| 5.1 | the FCI parallel operator | `test_static_vlasov_term` / MMS |
| 6.1 | solver orthogonal to equation | `test_gmg_field_solver_mms` |
| 7.1 / 7.2 / 7.3 | assemble anywhere / layout-blind / $\sigma$ carried | `test_backend_lowering`, `test_sharding_*`, communication contract |
| 8.1 | stepper and term decoupled | `test_timestep_rk_contract` |
| 9.1 / 9.2 / 9.3 | observers do not feed back / one path / entry resolves legacy | observers, execution, `test_run_workflow` |
| 10.1 / 10.2 | regression / convergence | `test_run_workflow`, MMS |

The book began with one sentence: **describe what is true separately from how it is represented; then guarantee that the two never disagree, save for a truncation error.** Every chapter since has been its unfolding: $\mathbf{Phys}$ (the true) against $\mathbf{Lay}/\mathbf{Exec}$ (the representation), joined by $\pi_\Lambda$ and $\Pi_\Lambda$, with the gap named honestly at every step — $O(h^k)$ wherever the sampling is crossed, exact wherever only rearrangement is. And every promise along the way is checked. That is the whole book: one idea, two manuals, and a registry that holds them to it.
