# Chapter 10 · Validation: $O(h^k)$ and the Claims–Tests Correspondence

> Mirror: [User §10](../user/10-validation.en.md)

## 10.1 Two Senses of Correct: Regression and Convergence

"Correct" carries, in this book, two distinct meanings, each with its own error budget. They must be stated apart.

> **Theorem 10.1 (same-scheme regression, Claim 10.1).** The refactor and a same-scheme reference implementation (the current Python GeneJAX, or the same GENEX discrete output surface) should differ only by floating-point round-off and reduction order, so
> $$\|\,\text{refactor}-\text{reference}\,\|=O(\varepsilon_{\text{machine}}),$$
> not $O(h^k)$. Guarded by the live-GeneJAX migration regression slices of `test_run_workflow` and the GENEX checkpoint/em_fields milestone.

> **Theorem 10.2 (convergence, Claim 10.2).** The discrete scheme's error against the true solution (manufactured / analytic) is
> $$\|\,\text{discrete}-\text{truth}\,\|=O(h^k).$$
> Guarded by `test_gmg_field_solver_mms` / MMS.

The two must not be conflated. Regression compares two **same-scheme** discrete quantities, whose difference is only floating-point round-off and reduction order ($O(\varepsilon)$); convergence compares a discrete quantity with the **continuous truth**, whose difference is the truncation $O(h^k)$ of $\mathrm{sample}_g$ (Chapter 3) and the FCI stencil (Chapter 5).

> **Remark.** The $+O(h^k)$ bookkeeping the book has carried since Chapter 1 refers to the gap of Theorem 10.2 — between discrete and truth. The regression of Theorem 10.1 is the faithful reproduction of a **fixed scheme**: the reference implementation is not the truth but another implementation of the same scheme, so the gap is only round-off. This is the same honesty as §7.3's "layout-independence is exact, off only by $O(\varepsilon)$": a comparison that crosses only a rearrangement, or stays within one scheme, is exact; only one that crosses the sampling toward the truth carries $O(h^k)$.

## 10.2 The Oracle Policy

> **Remark (the oracle boundary).** The production audit oracle is the GENEX output fixtures (checkpoints, em_fields). The current Python GeneJAX serves only as a migration-period regression reference, never as a dependency imported by `src` (Chapter 1, the README import rule). Comparison proceeds through files (checked-in GENEX fixtures) or through a test-only call to the live GeneJAX code — `test_run_workflow` imports `genejax` only inside the test, and the `src` package never imports it.

This boundary preserves independence: were the refactor to import legacy, "reproduces legacy" would be circular and the rewrite no longer independent. Holding GENEX behind file fixtures, and the current GeneJAX behind a test-only call, the refactor stands on its own, and the oracle is a genuine external check. The architecture guard (the import guard) ensures `src` never imports `genejax`. The current ten-step gate is:

```bash
GENEJAX_REFACTOR_GENEX_MILESTONE=1 \
  python -m pytest tests/test_run_workflow.py::test_tcv_direct_10step_genex_milestone_gate -q
```

This gate also fixes a GENEX runtime semantic: the BGK collision Coulomb
logarithm is computed from the initial distribution and reused as a run-wide
buffer.  Recomputing it at every timestep still matches the first step, but
introduces a smooth `phi` drift at the $10^{-6}$ level starting with the second
step. The current gate checks the final checkpoint distribution and fields
with a uniform `1e-10` tolerance.

## 10.3 Claims–Tests Correspondence: the Book's Closure

> **Remark (the three-way correspondence).** Each `Claim N.k` appears in three places and must agree across them: Theory §N (a theorem), User §N (a plain promise), and a test (an executable proof). The registry ([claims.md](../claims.md)) records all three for each. The book does not merely **assert** its design; for each assertion it names the code that verifies it.

$$
\text{Theory }\S N.k\ (\text{theorem})\quad\xleftrightarrow{\ \text{denotes}\ }\quad\text{User }\S N.k\ (\text{promise})\quad\xleftrightarrow{\ \text{guards}\ }\quad\texttt{test\_*}
$$

With this, the self-referential structure laid down on the first pages closes upon itself: two manuals corresponding chapter for chapter, bound by numbered claims, each claim mechanically checkable. A walk along the spine (claim — test) is tabulated in User §10.3.

**Coda.** The book began with one sentence: describe what is true separately from how it is represented, and guarantee that the two never disagree but for a truncation error. Every chapter since has been its unfolding — $\mathbf{Phys}$ (the true) against $\mathbf{Lay}/\mathbf{Exec}$ (the representation), joined by $\pi_\Lambda=\mathrm{arrange}_\ell\circ\mathrm{sample}_g$ and the functor $\Pi_\Lambda$; the gap named honestly at each step, $O(h^k)$ wherever $\mathrm{sample}_g$ is crossed, exact wherever only $\mathrm{arrange}_\ell$ (rearrangement) is; the support $\sigma$ carried across, lax, as a join-semilattice; and naturality making the physics exactly independent of the layout. The two coordinate independences — the physical (FCI) and the computational (lowering) — are one naturality, used twice. And every promise along the way is checked. That is the whole book: one idea, two manuals, and a registry that holds them to it.
