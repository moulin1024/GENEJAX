# Chapter 10 · Validation

> This chapter integrates the User and Theory manuals: plain language leads the way, and definitions and theorems crystallize where they should.

The first nine chapters built the spine piece by piece, each section dropping the line "this is guarded by some test." This chapter gathers those scattered promises and makes clear on what, exactly, we believe this design is correct. At its centre is a distinction: "correct" has two meanings — **reproducing** the target scheme (regression/audit) and **approximating** the true solution (convergence) — with different error budgets, different oracles, different tests, and to conflate them is to be able to say nothing clearly. Having distinguished the two "corrects," this chapter returns to the opening registry of claims, and watches the whole book close on itself: for each Claim, theorem, promise, and test agree.

## 10.1 Two kinds of correct: regression and convergence

"Is it right?" — the question really has two meanings, with different answers and different error budgets. They must be stated apart.

**One, does it reproduce the discrete output of the target implementation? (regression / audit)** GENEX and current Python GeneJAX both compute a particular discrete scheme — the same FCI grid, the same stencils. The refactor computes the same scheme. So in a same-scheme comparison, the difference should come from rounding, reduction order, and implementation detail — **not** $O(h^k)$ truncation. Current Python GeneJAX is used for a one-step internal regression that holds the migration period; the real ten-step production audit oracle is the GENEX direct output fixture. GENEX's GMG path uses a GMRES/GSRB solver policy and is not used as a numerical oracle for the refactor's BiCGSTAB/JAX GMG.

**Two, does this discrete scheme approximate the true physics? (convergence)** The refactor and the legacy code are both only discretizations, and both differ from the true continuous solution by a truncation error $O(h^k)$ ($\mathrm{sample}_g$, the FCI stencil). To check this you need a problem whose **answer you know** — a manufactured solution (MMS): pick an analytic field, substitute into the operator, see what source it needs, then solve and check whether you recover that analytic field, watching the error shrink as $h^k$ under grid refinement.

> **Theorem 10.1 (same-scheme regression, Claim 10.1).** The refactor and a same-scheme reference (current Python GeneJAX, or the same GENEX direct discrete output surface) differ only by floating-point rounding and reduction order: $\|\text{refactor}-\text{reference}\|=O(\varepsilon_{\text{machine}})$, not $O(h^k)$. Guarded by `test_run_workflow`'s live-GeneJAX one-step slice, and the GENEX direct ten-step checkpoint/em_fields milestone.

> **Theorem 10.2 (convergence, Claim 10.2).** The discrete scheme's error against the true solution is $\|\text{discrete}-\text{truth}\|=O(h^k)$. Guarded by `test_gmg_field_solver_mms` / MMS.

The two must not be conflated. Regression compares two **same-scheme** discrete quantities, their difference only floating-point rounding and reduction order; convergence compares a discrete quantity with the **continuous truth**, their difference the truncation $O(h^k)$ of $\mathrm{sample}_g$ and the FCI stencil.

> **Remark.** The book's $+O(h^k)$ accounting, since Chapter 1, refers specifically to Theorem 10.2's seam — between discrete and truth. Theorem 10.1's regression is the faithful reproduction of a **fixed scheme**: the reference is not the truth, only another implementation of the same scheme, so the seam is only rounding. This is the same honesty as §7.3's "layout independence exact, off only by $O(\varepsilon)$": any comparison crossing only a rearrangement or staying within one scheme is exact, and only one crossing sampling toward the truth carries $O(h^k)$.

Why must these two "corrects" be kept apart? Because when they fail, the place to look is completely different. A regression that does not match (same scheme, yet off by far more than rounding) says your implementation is **wrong** — a stencil coefficient miscopied, a term dropped in a reduction; go look at the code, not refine the grid. A convergence that is off (the error does not descend as $h^k$) says your **scheme** has a problem — the discretization itself does not converge, or the order is wrong; go look at the numerical scheme, not hunt an implementation bug. Conflate the two, and you would treat an implementation bug by "refining the grid" (in vain), or a scheme problem by "looking at the code" (never finding it). So this chapter splits them at the outset into two theorems: 10.1 minds "is the implementation faithful," 10.2 minds "does the scheme converge" — each with its own oracle, its own error budget.

## 10.2 Oracle strategy: GENEX direct is the production audit oracle

The GENEX direct output fixture is the production audit oracle. GMG's production quality is guarded by MMS, because GENEX GMG and refactor GMG differ in Krylov/smoother policy. Current Python GeneJAX is treated **only** as a migration-period regression reference, and **never** as a dependency the refactor imports (Chapter 1, the README import rules).

> **Remark (the oracle boundary).** The direct production audit goes through files (checked-in GENEX checkpoint, em_fields); the GMG convergence audit through MMS; the migration regression may run live current GeneJAX in a test and compare arrays — `test_run_workflow` imports `genejax` only inside the test, and the `src` package never imports it. The architecture guard (import guard) ensures this line. This preserves independence: if the refactor imported the legacy code, "reproducing the legacy code" would become a circular argument, and the rewrite would no longer be independent.

This "never import the legacy code" discipline is worth making fully clear, for it is the crux of whether the whole rewrite **means anything**. The rewrite's goal is "independently reproduce the legacy code's numerical results"; but if you import the legacy code and call its functions, what you reproduce is not "what the legacy code computes" but "what the legacy code ran this time" — you have taken the thing to be proved as a premise, a circular argument. For "reproduction" to be genuinely convincing, the refactor must compare against **files** (checked-in GENEX checkpoint, `em_fields.nc`), or run live GeneJAX in a test subprocess and compare arrays, while the `src` package has not **one line** of `import genejax`. This line is held by the architecture test `test_no_legacy_genejax_imports` — not by good intention, but by a test that will fail. Between the allowed uses (reading the legacy code to understand the algorithm, comparing against checked-in fixtures, running regression in a subprocess) and the forbidden (importing the legacy code, wrapping the legacy runtime), this test draws a hard border.

To press the same-scheme regression down to rounding level means reproducing even the unremarkable runtime semantics to the letter, and there is a real example worth recording here.

> **Remark (one real honesty: the BGK Coulomb-logarithm cache).** GENEX's BGK collision term has its Coulomb logarithm as a cache **computed once from the initial distribution and reused for the whole run**. If the refactor recomputed it every step, the first step would still match, but from the second step `phi` would drift smoothly by about $10^{-6}$. The runtime now adopts GENEX's caching semantics, and the ten-step gate tightens accordingly: final-step checkpoint distribution `1e-12`, `phi` `3e-12`, `apar` `2e-11`. This is precisely a footnote to Theorem 10.1 — "same scheme to rounding level" requires reproducing the whole scheme, down to even a semantics like a one-time cache. The current production audit gate:

```bash
GENEJAX_REFACTOR_GENEX_MILESTONE=1 \
  python -m pytest tests/test_run_workflow.py::test_tcv_direct_10step_genex_milestone_gate -q
```

## 10.3 Claim–test correspondence: the book's closing

Recall the layout set at the outset: two manuals, corresponding chapter by chapter, bound by one numbered registry of claims; each claim appears in three places — a theorem, a plain promise, a test. This chapter is where that structure closes on itself.

> **Remark (three-way correspondence).** Each `Claim N.k` appears in three places and must agree: theorem, plain promise, executable proof. The registry ([claims.md](claims.md)) registers all three for each. This book does not merely **claim** its design but points, for every claim, to the code that validates it.
> $$\text{theorem}\quad\xleftrightarrow{\ \text{denotes}\ }\quad\text{promise}\quad\xleftrightarrow{\ \text{guards}\ }\quad\texttt{test\_*}$$

Those import guards that run through the whole book — model may not touch backend, kinetic may not touch field_solver, advection may not touch interpolation — are not exhortations written in comments but a whole class of **architecture tests** standing guard. `test_architecture_layers` writes each layering boundary as an assertion: `math_ops` may not import runtime/backend/mesh; `kinetic` may not import field-solver/runtime/backend; `field_solver` may not import timestep/runtime; `runtime.execution` is the **only** runtime module allowed to import backend lowering; `backend` may not even import JAX in the stub phase; even each file's line count has a budget. These tests verify no numbers, they guard only boundaries — yet it is precisely they that turn the first nine chapters' "this layer does not know that layer" from design intent into a fact nailed down at compile/test time. Chapter 2's guard rail, Chapter 4's dependency direction, Chapter 5's isolation of four narrow modules — all are named, by name, in this class of tests.

Finally walk the spine once more, as a column of claims, each with its test:

| Claim | Content | Test |
|---|---|---|
| 2.1 | model/state independent of backend and coordinate | `test_architecture_layers` |
| 3.1 | single process is a layout | `test_sharding_*` |
| 4.1 / 4.2 | operator name carries no execution variant / $\sigma$ lax | architecture / communication contract |
| 5.1 | FCI parallel operator | `test_static_vlasov_term` / MMS |
| 6.1 | solver orthogonal to equation | `test_gmg_field_solver_mms` |
| 7.1 / 7.2 / 7.3 | assembly freedom / layout independence / σ carried | `test_backend_lowering`, `test_sharding_*`, communication contract |
| 8.1 | stepper decoupled from term | `test_timestep_rk_contract` |
| 9.1 / 9.2 / 9.3 | observers do not flow back / one path / entry resolves | observers, execution, `test_run_workflow` |
| 10.1 / 10.2 | regression / convergence | `test_run_workflow`, MMS |

This table is no decoration; it is the ledger of this book's "honesty." Each row: on the left a promise about the system, on the right a test that runs and can fail; the theorem in between gives "why it should be so." The three are of one number and one source, and changing one makes the other two disagree. So this book is not a manifesto of "we intend to design it this way" but a contract of "we designed it this way, and here is the evidence" — you may believe not one line of prose, and only run that column of tests.

The whole book began with one sentence: **describe what is true separately from how it is represented; then guarantee that the two never contradict, save for a truncation error.** Every chapter since has been its unfolding: $\mathbf{Phys}$ (the true) against $\mathbf{Lay}/\mathbf{Exec}$ (the representation), joined by $\pi_\Lambda=\mathrm{arrange}_\ell\circ\mathrm{sample}_g$ and the functor $\Pi_\Lambda$; that seam named honestly at every step — $O(h^k)$ wherever $\mathrm{sample}_g$ is crossed, exact wherever only $\mathrm{arrange}_\ell$ (a rearrangement) is passed; the support $\sigma$ carried across lax by a join-semilattice; naturality making the physics exactly independent of the layout. Two coordinate-independences — the physical FCI and the computational lowering — are one naturality used twice. And every promise along the way is tested. That is the whole book: one idea, two manuals, and one registry of claims pinning them to that idea.
