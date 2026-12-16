# Chapter 10 · Validation

> This chapter integrates the User and Theory manuals: plain language leads the way, and definitions and theorems crystallize where they should.

## 10.1 Two Senses of Correct: Regression and Convergence

"Is it correct?" has, in fact, two meanings, with two different answers and two different error budgets. They must be stated apart.

**First, does it reproduce the target implementation's discrete output? (regression / audit)** Both GENEX and GeneJAX compute the same discrete scheme — the same single-layer FCI grid, the same stencils. So in a same-scheme comparison the differences come from floating-point round-off, reduction order, and iterative solver tolerance — not from $O(h^k)$ truncation.

**Second, does the discrete scheme approximate the true physics? (convergence)** Any discrete solver differs from the continuous solution by $O(h^k)$ (the $\mathrm{sample}_g$ of Chapter 3, the FCI stencil of Chapter 5). To check it you need a problem whose true answer you know — a manufactured solution (MMS): pick an analytic field or distribution, apply the continuous operators to determine the prescribed sources, solve, and verify $O(h^k)$ convergence (Annulus elliptic MMS for HYPRE in `test_hypre_field_solver.py` and full electromagnetic BGK Circular MMS in `test_circular_mms_gpu.py`).

> **Theorem 10.1 (same-scheme regression, Claim 10.1).** The solver and a same-scheme reference (direct oracle or GENEX direct discrete output surface) differ only by floating-point round-off, reduction order, and iterative solve tolerance: $\|\text{solver}-\text{reference}\|=O(\varepsilon_{\text{machine}} + \text{tol})$, not $O(h^k)$. Guarded by `test_run_workflow.py`, `test_hypre_field_solver.py`, `test_kinetic_pallas.py`, and `test_owned_tiles.py`.

> **Theorem 10.2 (convergence, Claim 10.2).** The discrete scheme's error against the true solution is $\|\text{discrete}-\text{truth}\|=O(h^k)$. Guarded by `test_hypre_field_solver.py` (Annulus MMS) and `test_circular_mms_gpu.py` (coupled electromagnetic BGK MMS + restart).

The two must not be conflated. Regression compares two **same-scheme** discrete quantities, whose difference is only round-off and reduction order; convergence compares a discrete quantity with the **continuous truth**, whose difference is the truncation $O(h^k)$ of $\mathrm{sample}_g$ and the FCI stencil.

> **Remark.** The $+O(h^k)$ bookkeeping the book has carried since Chapter 1 refers to the gap of Theorem 10.2 — between discrete and truth. The regression of Theorem 10.1 is the faithful reproduction of a **fixed scheme**: the reference is not the truth but another implementation of the same scheme, so the gap is only round-off. This is the same honesty as §7.3's "layout-independence is exact, off only by $O(\varepsilon)$": a comparison that crosses only a rearrangement, or stays within one scheme, is exact; only one crossing the sampling toward the truth carries $O(h^k)$.

## 10.2 The Oracle Policy: Direct Oracle, HYPRE MMS, and Pallas Parity

The small banded direct field solver (`field_solver/stage/direct.py`) and pure-JAX kinetic reference operators (`kinetic/terms/`) serve as exact same-scheme verification oracles. Production HYPRE BoomerAMG is validated against both the direct oracle and Annulus MMS (`test_hypre_field_solver.py`); the fused Pallas-Triton GPU kinetic backend is validated against pure-JAX reference kernels (`test_kinetic_pallas.py`, `test_owned_tiles.py`); and end-to-end coupled time stepping is validated with Circular electromagnetic BGK MMS (`test_circular_mms_gpu.py`).

> **Remark (the oracle boundary).** Production `src/genejax` never imports retired solver modules (`test_source_does_not_import_retired_solver_modules`). Structural laws — operator naming, lax communication semilattice, lowering naturality, skew-symmetric discrete energy conservation, and FERK4/FE-LSRK54 extrapolation order conditions — are additionally machine-verified in Lean 4 (`formal/Formal/`).

To push the same-scheme regression down to round-off means reproducing even the unglamorous runtime semantics exactly, and here is one real example worth recording.

> **Remark (an honesty in the trenches: the BGK Coulomb-log cache).** GENEX's BGK collision term computes its Coulomb logarithm **once, from the initial distribution, and reuses it as a cache for the whole run**. If the solver recomputes it every timestep, the first step still matches, but `phi` drifts smoothly by about $10^{-6}$ starting at step two. The runtime now uses the GENEX semantics, and the ten-step gate is tightened accordingly: final checkpoint distribution `1e-12`, `phi` `3e-12`, `apar` `2e-11`. This is the footnote to Theorem 10.1 — "same-scheme to round-off" requires reproducing the *whole* scheme, a one-shot cache semantics included.

The fixture-dependent ten-step production test has since been removed from the suite.

## 10.3 Claims-Tests Correspondence: the Book's Closure

Recall the design set down on the first pages: two manuals, chapter for chapter, bound by a registry of numbered claims; each claim in three places — a theorem, a plain promise, a test. This chapter is where that structure closes upon itself.

> **Remark (the three-way correspondence).** Each `Claim N.k` appears in three places and must agree: a theorem, a plain promise, an executable proof. The registry ([claims.md](claims.md)) records all three for each. The book does not merely **assert** its design; for each assertion it names the code that verifies it.
> $$\text{theorem}\quad\xleftrightarrow{\ \text{denotes}\ }\quad\text{promise}\quad\xleftrightarrow{\ \text{guards}\ }\quad\texttt{test\_*}$$

One last walk along the spine, as a list of claims, each with its test:

| Claim | Statement | Test / Proof |
|---|---|---|
| 2.1 | model/state neutral in backend and coordinates | `test_architecture_layers` |
| 3.1 | single process is a 1-partition layout | `test_sharding_*`, `test_operators` |
| 4.1 / 4.2 | names carry no execution variant / $\sigma$ lax | `test_architecture_layers`, `test_operators`, `formal/Formal/Lowering.lean` |
| 5.1 | coordinate-independent FCI parallel operator | `test_static_vlasov_term`, `test_circular_mms_gpu`, `formal/Formal/SkewSymmetric.lean` |
| 6.1 | solver orthogonal to equation (HYPRE / direct) | `test_hypre_field_solver` |
| 7.1 / 7.2 / 7.3 | assemble anywhere / layout-blind / $\sigma$ carried | `test_operators`, `test_kinetic_pallas`, `test_owned_tiles`, `formal/Formal/Lowering.lean` |
| 8.1 | stepper and term decoupled | `test_timestep_rk_stage_integration`, `test_integrators_and_observers`, `formal/Formal/TimeIntegration.lean` |
| 9.1 / 9.2 / 9.3 | observers do not feed back / one path / entry resolves | `test_runtime_observers_contract`, `test_runtime_hardening`, `test_step_profiling`, `test_run_workflow` |
| 10.1 / 10.2 | regression / convergence | `test_run_workflow`, `test_hypre_field_solver`, `test_circular_mms_gpu` |

The book began with one sentence: **describe what is true separately from how it is represented; then guarantee that the two never disagree, save for a truncation error.** Every chapter since has been its unfolding: $\mathbf{Phys}$ (the true) against $\mathbf{Lay}/\mathbf{Exec}$ (the representation), joined by $\pi_\Lambda=\mathrm{arrange}_\ell\circ\mathrm{sample}_g$ and the functor $\Pi_\Lambda$; the gap named honestly at every step — $O(h^k)$ wherever $\mathrm{sample}_g$ is crossed, exact wherever only $\mathrm{arrange}_\ell$ (rearrangement) is; the support $\sigma$ carried across, lax, as a join-semilattice; and naturality making the physics exactly independent of the layout. The two coordinate independences — the physical (FCI) and the computational (lowering) — are one naturality, used twice. And every promise along the way is checked. That is the whole book: one idea, and a registry that holds it to that idea.
