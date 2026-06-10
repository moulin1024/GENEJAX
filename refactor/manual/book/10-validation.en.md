# Chapter 10 · Validation

> This chapter integrates the User and Theory manuals: plain language leads the way, and definitions and theorems crystallize where they should.

## 10.1 Two Senses of Correct: Regression and Convergence

"Is it correct?" has, in fact, two meanings, with two different answers and two different error budgets. They must be stated apart.

**First, does it reproduce the target implementation's discrete output? (regression / audit)** Both GENEX and the current Python GeneJAX compute a particular discrete scheme — the same FCI grid, the same stencils. The refactor computes the same scheme. So in a same-scheme comparison the differences should come from round-off, reduction order, and implementation detail — not from $O(h^k)$ truncation. The current Python GeneJAX holds a one-step internal regression through the migration; the true ten-step production audit target is the GENEX direct output fixture. GENEX's GMG path uses a GMRES/GSRB solver policy, so it is not the numerical oracle for the refactor's BiCGSTAB/JAX GMG path.

**Second, does the discrete scheme approximate the true physics? (convergence)** Both the refactor and the old code are only discretizations, both differing from the true continuous solution by $O(h^k)$ (the $\mathrm{sample}_g$ of Chapter 3, the FCI stencil of Chapter 5). To check it you need a problem whose true answer you know — a manufactured solution (MMS): pick an analytic field, put it through the operator, see what source it demands, then solve and check that you recover the analytic field, watching the error shrink as $h^k$ under refinement.

> **Theorem 10.1 (same-scheme regression, Claim 10.1).** The refactor and a same-scheme reference (the current Python GeneJAX, or the same GENEX direct discrete output surface) differ only by floating-point round-off and reduction order: $\|\text{refactor}-\text{reference}\|=O(\varepsilon_{\text{machine}})$, not $O(h^k)$. Guarded by the live-GeneJAX one-step slices of `test_run_workflow` and the ten-step GENEX direct checkpoint/em_fields milestone.

> **Theorem 10.2 (convergence, Claim 10.2).** The discrete scheme's error against the true solution is $\|\text{discrete}-\text{truth}\|=O(h^k)$. Guarded by `test_gmg_field_solver_mms` / MMS.

The two must not be conflated. Regression compares two **same-scheme** discrete quantities, whose difference is only round-off and reduction order; convergence compares a discrete quantity with the **continuous truth**, whose difference is the truncation $O(h^k)$ of $\mathrm{sample}_g$ and the FCI stencil.

> **Remark.** The $+O(h^k)$ bookkeeping the book has carried since Chapter 1 refers to the gap of Theorem 10.2 — between discrete and truth. The regression of Theorem 10.1 is the faithful reproduction of a **fixed scheme**: the reference is not the truth but another implementation of the same scheme, so the gap is only round-off. This is the same honesty as §7.3's "layout-independence is exact, off only by $O(\varepsilon)$": a comparison that crosses only a rearrangement, or stays within one scheme, is exact; only one crossing the sampling toward the truth carries $O(h^k)$.

## 10.2 The Oracle Policy: GENEX Direct is the Production Audit Target

The GENEX direct output fixture is the production audit oracle. GMG quality is guarded by MMS, because GENEX GMG and refactor GMG use different Krylov/smoother policies. The current Python GeneJAX is used **only** as a migration-period regression reference, and **never** as a dependency the refactor imports (Chapter 1, the README import rule).

> **Remark (the oracle boundary).** The direct production audit goes through files (the checked-in GENEX checkpoints and em_fields); the GMG convergence audit goes through MMS; the migration regression may run the live current GeneJAX inside the test and compare arrays — `test_run_workflow` imports `genejax` only inside the test, while the `src` package never imports it. The architecture guard (the import guard) keeps this line. This preserves independence: were the refactor to import the old code, "reproduces the old code" would be circular, and the rewrite no longer independent.

To push the same-scheme regression down to round-off means reproducing even the unglamorous runtime semantics exactly, and here is one real example worth recording.

> **Remark (an honesty in the trenches: the BGK Coulomb-log cache).** GENEX's BGK collision term computes its Coulomb logarithm **once, from the initial distribution, and reuses it as a cache for the whole run**. If the refactor recomputes it every timestep, the first step still matches, but `phi` drifts smoothly by about $10^{-6}$ starting at step two. The runtime now uses the GENEX semantics, and the ten-step gate is tightened accordingly: final checkpoint distribution `1e-12`, `phi` `3e-12`, `apar` `2e-11`. This is the footnote to Theorem 10.1 — "same-scheme to round-off" requires reproducing the *whole* scheme, a one-shot cache semantics included. The current production audit gate:

```bash
GENEJAX_REFACTOR_GENEX_MILESTONE=1 \
  python -m pytest tests/test_run_workflow.py::test_tcv_direct_10step_genex_milestone_gate -q
```

## 10.3 Claims-Tests Correspondence: the Book's Closure

Recall the design set down on the first pages: two manuals, chapter for chapter, bound by a registry of numbered claims; each claim in three places — a theorem, a plain promise, a test. This chapter is where that structure closes upon itself.

> **Remark (the three-way correspondence).** Each `Claim N.k` appears in three places and must agree: a theorem, a plain promise, an executable proof. The registry ([claims.md](claims.md)) records all three for each. The book does not merely **assert** its design; for each assertion it names the code that verifies it.
> $$\text{theorem}\quad\xleftrightarrow{\ \text{denotes}\ }\quad\text{promise}\quad\xleftrightarrow{\ \text{guards}\ }\quad\texttt{test\_*}$$

One last walk along the spine, as a list of claims, each with its test:

| Claim | Statement | Test |
|---|---|---|
| 2.1 | model/state neutral in backend and coordinates | `test_architecture_layers` |
| 3.1 | single process is a layout | `test_sharding_*` |
| 4.1 / 4.2 | names carry no execution variant / $\sigma$ lax | architecture / communication contract |
| 5.1 | the FCI parallel operator | `test_static_vlasov_term` / MMS |
| 6.1 | solver orthogonal to equation | `test_gmg_field_solver_mms` |
| 7.1 / 7.2 / 7.3 | assemble anywhere / layout-blind / $\sigma$ carried | `test_backend_lowering`, `test_sharding_*`, communication contract |
| 8.1 | stepper and term decoupled | `test_timestep_rk_contract` |
| 9.1 / 9.2 / 9.3 | observers do not feed back / one path / entry resolves | observers, execution, `test_run_workflow` |
| 10.1 / 10.2 | regression / convergence | `test_run_workflow`, MMS |

The book began with one sentence: **describe what is true separately from how it is represented; then guarantee that the two never disagree, save for a truncation error.** Every chapter since has been its unfolding: $\mathbf{Phys}$ (the true) against $\mathbf{Lay}/\mathbf{Exec}$ (the representation), joined by $\pi_\Lambda=\mathrm{arrange}_\ell\circ\mathrm{sample}_g$ and the functor $\Pi_\Lambda$; the gap named honestly at every step — $O(h^k)$ wherever $\mathrm{sample}_g$ is crossed, exact wherever only $\mathrm{arrange}_\ell$ (rearrangement) is; the support $\sigma$ carried across, lax, as a join-semilattice; and naturality making the physics exactly independent of the layout. The two coordinate independences — the physical (FCI) and the computational (lowering) — are one naturality, used twice. And every promise along the way is checked. That is the whole book: one idea, and a registry that holds it to that idea.
