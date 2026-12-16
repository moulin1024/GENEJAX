# Chapter 7 · Lowering

> This chapter integrates the User and Theory manuals: plain language leads the way, and definitions and theorems crystallize where they should.

## 7.1 What Lowering Does: Laying an Operator onto a Layout

Chapter 1 gave the shape of the spine:

```text
operator = StaticRhs(model)
layout   = RuntimeLayout(sharding)
lowered  = backend.lower(operator, layout, policies)
state    = stepper.apply(lowered, state)
```

The previous six chapters built the first two lines: the operator (Chapter 4, recipe plus support) and the layout (Chapter 3, $\mathbf{Lay}$). This chapter stands on the third — `backend.lower`. Lowering takes three things and makes runnable code: the operator, the layout, and a policy (which backend, and what it is capable of); it produces an executable stage — a kernel that, given the laid-out state, computes the laid-out right-hand side.

> **Definition 7.1 (Lowering).** Given an operator $\mathsf{op}=([\![\mathsf{op}]\!],\sigma)$ (`GyrokineticRhsOperator`), a unified layout $\Lambda$ (`PhiSpeciesSharding` / `RZSharding`, with single-device represented as a 1-partition `PhiSpeciesSharding.single_device`), and a policy $p$ (`ExecutionPolicies`), $\Pi_\Lambda(\mathsf{op},p)=\texttt{LoweredStageBundle}$, comprising the executable kinetic kernels realizing $[\![\mathsf{op}]\!]$ on $\mathcal{S}_\Lambda$, the field-coupling bridge (`JaxFieldBridge`), and the validated communication schedule realizing $\sigma$ on $\Lambda$. In the code: `lower_gyrokinetic_stage_bundle` + `resolve_operator_communication` → `JaxLoweredStageBundle`.

> **Remark (the backend boundary).** This is the **sole** locus of backend-specific data (JAX compilation, `shard_map`, Pallas-Triton GPU kernels, HYPRE XLA FFI, device meshes, partition specs) (Chapter 1, the design rules). Above it, the physics (`operators/`, `kinetic/`, `model/`) knows nothing of these; below it, there is nothing else. Lowering is the single point at which physical intent and execution detail meet. Neither $\mathbf{Phys}$ nor $\mathbf{Lay}$ carries any of it.

> **Remark (production JAX + Pallas-Triton realization).** The JAX backend realizes `LoweredStageBundle` directly via `OwnedTileKernels` / `RZTileKernels` (native JAX Pallas-Triton fused GPU kernels with a pure-JAX fallback) and `JaxFieldBridge` (HYPRE BoomerAMG via XLA FFI). Single-device runs pass through the same `PhiSpeciesSharding` contract as a 1-partition layout (`is_single_device=True`), avoiding `shard_map` overhead while keeping one unified representation. Guarded by `test_operators.py`, `test_kinetic_pallas.py`, `test_owned_tiles.py`, and machine-verified in `formal/Formal/Lowering.lean`.

The rest of the chapter is the three promises lowering must keep: assemble anywhere (§7.2), layout-blind (§7.3), communication carried (§7.4). It is these three that make a single runtime path possible.

## 7.2 Assemble Anywhere: Functoriality and Additivity

Section 4.4 made a promise: lowering would respect the plus sign. Here it is kept, with a second like it for composition. **Additivity:** lower static, collision, and induction separately, then add — the same as lowering the whole sum at once; because laying arrays out and adding them commute (laying out is mere rearrangement, transparent to addition). **Functoriality:** a sequence of stages lowers to: do the lowered $f$, then the lowered $g$.

> **Theorem 7.1 (Claim 7.1: assemble anywhere).** $\Pi_\Lambda$ is additive and functorial: $\Pi_\Lambda(f+g)=\Pi_\Lambda(f)+\Pi_\Lambda(g)$, $\Pi_\Lambda(0)=0$; $\Pi_\Lambda(g\circ f)=\Pi_\Lambda(g)\circ\Pi_\Lambda(f)$, $\Pi_\Lambda(\mathrm{id})=\mathrm{id}$. Error: exact (structural). Guarded by `test_operators.py`, `test_owned_tiles.py`, and `formal/Formal/Lowering.lean`.

> **Proof.** On operators, lowering takes the conjugate form $\Pi_\Lambda(\,\cdot\,)=\mathrm{arrange}_\ell\circ(\,\cdot\,)_g\circ\mathrm{arrange}_\ell^{-1}$, with $(\,\cdot\,)_g$ the grid-level operator and $\mathrm{arrange}_\ell$ a linear isomorphism (§3.1). Linearity gives additivity; conjugation gives functoriality ($\mathrm{arrange}_\ell^{-1}\mathrm{arrange}_\ell=\mathrm{id}$ telescopes). All exact: $\mathrm{arrange}_\ell$ is lossless, and the comparison crosses no $\mathrm{sample}_g$ (both sides share the one grid $g$). $\qquad\blacksquare$

The reward is "assemble anywhere." Since both $+$ and $\circ$ pass safely through lowering, you may regroup the terms and stages however suits you — split them for diagnostics, merge them for fusion, time them for profiling — and the result is identical, to the letter; and this "identical" is **exact**, with no truncation (it speaks of how arrays add and compose, which is exact). It is exactly this that lets one runtime path serve production, profiling, and memory (Claim 9.2).

## 7.3 Layout-Blind: Naturality

This is the one the whole book has been walking toward — the right half of the spine, meeting the promise of Chapter 1. **The statement:** take a resharding — a move from one layout to another, say cutting an axis across more processes. Then "reshard, then take a step" gives the **same result** as "take a step, then reshard."

> **Theorem 7.2 (Claim 7.2: layout-blindness / naturality).** For every resharding $\rho:\Lambda\to\Lambda'$ in $\mathbf{Lay}$, $R_\rho\circ\Pi_\Lambda(\mathsf{op})=\Pi_{\Lambda'}(\mathsf{op})\circ R_\rho$. That is, $\Pi_{(-)}(\mathsf{op})$ is a natural transformation over the layout functor — lowering is natural in $\mathbf{Lay}$. Error: exact in exact arithmetic; the two sides differ by $O(\varepsilon_{\text{machine}})$, from non-associative floating-point reductions.

$$
\begin{array}{ccc}
\mathcal{S}_\Lambda & \xrightarrow{\ \Pi_\Lambda(\mathsf{op})\ } & \mathcal{S}_\Lambda\\[2pt]
{\scriptstyle R_\rho}\big\downarrow & & \big\downarrow{\scriptstyle R_\rho}\\[2pt]
\mathcal{S}_{\Lambda'} & \xrightarrow{\ \Pi_{\Lambda'}(\mathsf{op})\ } & \mathcal{S}_{\Lambda'}
\end{array}
$$

> **Proof.** By the groupoid of §3.2, $R_\rho=\mathrm{arrange}_{\ell'}\circ\mathrm{arrange}_\ell^{-1}$; by §7.2, $\Pi_\Lambda(\mathsf{op})=\mathrm{arrange}_\ell\circ A_g\circ\mathrm{arrange}_\ell^{-1}$. Both sides reduce to $\mathrm{arrange}_{\ell'}\,A_g\,\mathrm{arrange}_\ell^{-1}$, hence are equal. The same $A_g$ (the one grid $g$) appears on both sides, so the truncation of $\mathrm{sample}_g$ is shared and does not enter the equality. $\qquad\blacksquare$

**Why exact, not $O(h^k)$.** Resharding is pure rearrangement, losing nothing (§3.1); both orders use the same grid, so whatever discretization error the step carries is the same in either order — and in the comparison it cancels. The two answers are not "close"; they are **equal**. The one honest qualification is small: in floating-point the two can differ in the last bit or two, because a different layout's halo-sums and gathers add a set of numbers in a different order — this is $O(\varepsilon_{\text{machine}})$, not $O(h^k)$.

> **Remark (the spine).** This is the central theorem. The lowering $\Pi_{(-)}:\mathbf{Phys}\to[\mathbf{Lay},\mathbf{Exec}]$ is natural in $\mathbf{Lay}$; and naturality is the categorical name for "independent of the choice." It is the coordinate independence of Chapters 1 and 5, one level up — and **exact**, not even off by truncation order. The physics genuinely does not know, and does not care, how many GPUs it runs on or which axis you cut. In practice: you may debug on one process and trust the answer on a thousand; the bit-for-bit agreement of serial and parallel (`test_sharding_*`) is its empirical face.

## 7.4 Carrying the Communication: Lax Compatibility

Two promises are paid, both on the **value** side. The third concerns the operator's **other half** — the support $\sigma$ (Chapter 4). Lowering takes $\sigma$ and turns it into a real communication schedule for this layout: each halo becomes an exchange between neighbours, each reduction an all-reduce, each gather a gather. The layout knows who neighbours whom (Chapter 3), $\sigma$ knows what to send, and lowering marries the two.

> **Definition 7.2 (Lowering of $\sigma$).** $\Pi_\Lambda^{\sigma}:\text{CommPlans}\to\text{Schedules}_\Lambda$ resolves each halo / reduction / gather requirement, against the process topology of $\Lambda$ (§3.4), into a collective. In the code, `resolve_operator_communication`.

> **Theorem 7.3 (Claim 7.3: lax compatibility).** $\Pi_\Lambda^{\sigma}$ is a join-semilattice homomorphism: $\Pi_\Lambda^{\sigma}(p\vee q)=\Pi_\Lambda^{\sigma}(p)\vee\Pi_\Lambda^{\sigma}(q)$, $\Pi_\Lambda^{\sigma}(\bot)=\varnothing$. Hence a composite's communication lowers to the same schedule whether one joins then lowers or lowers then joins; and the lax inequality of §4.3 is carried faithfully: $\Pi_\Lambda^{\sigma}(\sigma(g\circ f))\sqsubseteq\Pi_\Lambda^{\sigma}(\sigma(g))\vee\Pi_\Lambda^{\sigma}(\sigma(f))$. Error: the lowering itself is exact; the laxness is inherited from §4.3. Guarded by `test_operators.py` and `formal/Formal/Lowering.lean`.

> **Proof.** Resolution proceeds requirement by requirement, so a union of requirements maps to a union of resolved collectives (deduplication preserved), and $\bot$ to the empty schedule; hence a join-semilattice homomorphism. The $\sqsubseteq$ follows from $\sigma(g\circ f)\le\sigma(g)\vee\sigma(f)$ (§4.3) and monotonicity. $\qquad\blacksquare$

> **Remark (operator $\times$ layout is a sum, communication side).** The physics declares $\sigma$, the layout supplies the topology, and lowering alone resolves and joins the two. $\sigma$ never learns the process topology, $\Lambda$ never learns the stencil — the former grid/stencil (Chapters 4–5), the latter process topology (Chapter 3) — and they meet only at lowering. This is the central design principle in its communication-side instance.

All three promises are paid — assemble anywhere, layout-blind, communication carried. Together they say one thing: **lowering preserves everything the operator is.** The recipe crosses over (exactly, and regroupable), the layout-independence crosses (exactly), the communication crosses (as the lax union). Both halves of $([\![\mathsf{op}]\!],\sigma)$ arrive intact on the executable side. The right half of the spine now stands. What remains is to **drive** it: to let the timestepper compose the lowered stages (Chapter 8), and the runtime run the loop and report (Chapter 9).
