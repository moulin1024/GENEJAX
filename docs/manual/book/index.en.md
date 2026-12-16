# GeneJAX: a Manual with Proofs

> 中文:[index.md](index.md)

## One sentence

> Describe what is true separately from how it is represented; then guarantee that the two never disagree, save for a truncation error.

This is at once the idea of FCI (a physics that commits to no coordinate system) and the idea of this program's software design (a computation that commits to no execution representation). The whole book is its unfolding.

## How this book is written

It integrates two formerly parallel manuals — a plain User manual and a category-theoretic Theory manual — into one. **Plain language carries you up to each definition and each theorem; the definitions and theorems then crystallize what you have just grasped into a shape that can bear weight.** The two alternate, and neither suffices alone: prose without them is vague, formulas without prose are cold.

Two conventions run throughout:

- Wherever it says "doing it this way and doing it that way give the same result," a test stands behind that sentence; these claims, with their numbers and tests, are recorded in [the registry of claims](claims.md).
- Wherever it says "up to a truncation error," that error's order and origin are accounted for, and it appears only where the sampling ($\mathrm{sample}_g$) is crossed, while a comparison that crosses only a rearrangement ($\mathrm{arrange}_\ell$) is exact.

## The spine

```text
         π_Λ = arrange_ℓ ∘ sample_g           Π_Λ : Phys → Exec
continuous truth ──────────────────▶ discrete repr. ─────────────▶ executable
   Phys             (lossy/lossless)     Lay/Exec    (functorial · natural)
```

The physical operator and the execution layout, two lines, meet only at **lowering**; naturality makes the physics exactly independent of the layout. The two coordinate independences — the physical (FCI) and the computational (lowering) — are one naturality, used twice.

## Contents

1. [The Central Idea](01-the-idea.en.md) — the three categories $\mathbf{Phys}/\mathbf{Exec}/\mathbf{Lay}$, the spine $\Pi_\Lambda$
2. [State and Model](02-state-and-model.en.md) — object vs point; the tensor product $\mathcal{V}_{\text{dist}}$
3. [Discretization and Layout](03-discretization-and-layout.en.md) — $\pi_\Lambda=\mathrm{arrange}_\ell\circ\mathrm{sample}_g$; the groupoid $\mathbf{Lay}$
4. [Operators](04-operators.en.md) — $\mathsf{op}=([\![\mathsf{op}]\!],\sigma)$; the join-semilattice
5. [FCI Geometry](05-fci-geometry.en.md) — $b\cdot\nabla$ as the generator of the field-line-flow pullback
6. [Field Solve](06-field-solve.en.md) — the fixed point $Au=b$; the $M$/$\Gamma$ adapter; HYPRE BoomerAMG (single-layer mesh)
7. [Lowering](07-lowering.en.md) — **the central theorem**: functoriality · naturality · lax carrying
8. [Time Stepping](08-time-stepping.en.md) — affine combination; the stepper parametric in the term
9. [Runtime, Events, Observers](09-runtime-events-observers.en.md) — catamorphism; observer = monoid homomorphism
10. [Validation](10-validation.en.md) — regression vs convergence; the claims–tests correspondence, the book's closure

Appendix: [the registry of claims](claims.md) — the theorem / promise / test correspondence for each `Claim N.k`.
