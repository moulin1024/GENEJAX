# Chapter 7 · Lowering

> Mirror: [Theory §7](../theory/07-lowering.en.md)

## 7.1 What Lowering Does: Laying an Operator onto a Layout

Chapter 1 gave the shape of the spine:

```text
operator = StaticRhs(model)
layout   = RuntimeLayout(sharding)
lowered  = backend.lower(operator, layout, policies)
state    = stepper.apply(lowered, state)
```

The previous six chapters built the first two lines: the operator (Chapter 4, recipe plus support) and the layout (Chapter 3, $\mathbf{Lay}$). This chapter stands on the third — `backend.lower`.

Lowering takes three things and makes runnable code: the **operator** (its recipe and its support, Chapter 4), the **layout** ($\Lambda$, Chapter 3), and a **policy** (which backend, and what it is capable of). It produces an executable stage — a kernel that, given the laid-out state, computes the laid-out right-hand side.

In the code this is an assembly line: `lower_runtime_plan` + `lower_dynamic_state` + `lower_communication_plan` → `build_executable_stage` → an `ExecutableStage`. The three inputs each find their place: the recipe becomes a kernel; the support $\sigma$ becomes a communication schedule; the layout becomes the shapes of the arrays (global and local).

This is the one and only place backend-specific things may live (Chapter 1, the design rules): JAX compilation, device placement, partition specs — all of it only at this layer. **Above** it, the physics knows nothing of these; **below** it, there is nothing else. Lowering is the single point at which the two lines — physical intent and execution detail — meet; the "meeting place" the whole book keeps pointing to.

> **Note (current implementation).** The backend today is "fake": a contract-level lowering that exercises this boundary and the laws it must keep (§7.2–7.4), with the tests to match; the real JAX backend is still a stub. By the "documentation before code" stance, the lowering boundary and its three theorems are defined and tested at the contract level, and the JAX realization is future work.

The rest of the chapter is the three promises lowering must keep: **assemble anywhere** (§7.2), **layout-blind** (§7.3), and **communication carried** (§7.4). It is these three that make a single runtime path possible — one path for production, profiling, and memory alike.

## 7.2 Assemble Anywhere: Functoriality and Additivity

Section 4.4 made a promise: lowering would respect the plus sign. Here that promise is kept, and a second like it is added — for composition.

**Additivity.** Lower static, collision, and induction **separately**, then add the lowered results; this is the **same thing** as lowering the whole sum $\mathcal{L}$ at once. The reason is plain: laying arrays out onto a layout, and adding arrays, commute — lay out then add equals add then lay out (laying out is mere rearrangement, and rearrangement is transparent to addition). So the plus sign passes through lowering untouched.

**Functoriality.** A sequence of stages — do $f$, then $g$ — lowers to: do (lowered $f$), then (lowered $g$). That is, $\Pi_\Lambda(g\circ f)=\Pi_\Lambda(g)\circ\Pi_\Lambda(f)$. And to lower "do nothing" is "do nothing." So composition passes through as well.

The reward is "assemble anywhere." Since both $+$ and $\circ$ pass safely through lowering, you may **regroup** the terms and stages however suits you: for diagnostics, split them out and read each term's contribution; for fusion, merge them into one large kernel; for profiling, time them separately — and the result is identical, to the letter. Note that this "identical" is **exact**, with no truncation: it speaks of how arrays add and compose, which is exact (laying out is lossless, §3.1; nor does this comparison cross the lossy sampling). It is exactly this that lets one runtime path serve production, profiling, and memory (Claim 9.2).

> **Promise (Claim 7.1):** lowering the terms separately and adding equals lowering the whole sum; lowering the stages separately and composing equals lowering the whole sequence. Error: exact (structural). It is guarded by `test_backend_lowering`.

## 7.3 Layout-Blind: Naturality

This is the one the whole book has been walking toward. Chapter 1 made the promise: change the layout, and the physics does not change. Here that promise is kept — and kept exactly.

**The statement.** Take a resharding — a move from one layout to another, say cutting an axis across more processes. Then "reshard, then take a step" gives the **same result** as "take a step, then reshard." The two orders commute.

**Why it holds, and why it is exact.** Resharding is pure rearrangement — it only moves numbers between processes and loses nothing (§3.1). And both orders use the **same grid**: the same number of points, the same stencils. So whatever discretization error the step carries, it is the **same** error in either order — and in the comparison it cancels. The two answers are not "close"; they are **equal**.

One honest qualification, but a small one: in real floating-point arithmetic the two can differ in the last bit or two — because summing a set of numbers in a different order (which the halo-sums and gathers of a different layout do) rounds slightly differently. This is $O(\varepsilon_{\text{machine}})$, not $O(h^k)$. Reorder a sum and you nudge the last digit; that is all.

**Why it matters.** This is "coordinate independence, one level up" (Chapter 1), now made exact. The physics genuinely does not know, and does not care, how many GPUs it runs on or which axis you cut. Not "approximately does not care" — **exactly** does not care, down to round-off. This is the strongest form the promise could take.

In practice: you may debug on one process and trust the answer on a thousand; you may check serial against parallel and have them agree bit for bit (up to reduction order); single-process (Claim 3.1) and multi-process are the same physics, and verified to be so.

> **Promise (Claim 7.2):** reshard then advance equals advance then reshard. Error: exact (in exact arithmetic); the two sides differ only by $O(\varepsilon_{\text{machine}})$, from the reordering of additions in parallel reductions. It is guarded by `test_sharding_*`.

## 7.4 Carrying the Communication: Lax Compatibility

Two promises are paid, both on the **value** side (assemble anywhere, layout-blind). The third concerns the operator's **other half** — its support $\sigma$, the communication (Chapter 4).

Recall: an operator is recipe plus support. Sections 7.2–7.3 were about the recipe. Section 7.4 is about the support.

Lowering takes $\sigma$ — that list of needs (halo / reduction / gather, §4.3) — and turns it into an actual **communication schedule** for this layout: each "halo of width 2 on $\varphi$" becomes a real exchange between the right neighbouring processes; each reduction becomes an all-reduce; each gather becomes a gather. The layout knows who neighbours whom and who holds what (Chapter 3); $\sigma$ knows what to send; lowering marries the two. In the code this is `lower_communication_plan`.

And it **respects the combining**. Recall §4.3: chain operators, and their $\sigma$'s combine by union (the join). Lowering respects that union: lower each term's communication and union the schedules, or union the $\sigma$'s and lower once — the same schedule either way. So the communication assembles as freely as the values did (§7.2); this is why regrouping for diagnostics or fusion does not break the communication either.

The lax part is carried faithfully: $\sigma$ is a safe over-estimate (§4.3), and lowering passes that over-estimate through unchanged — the schedule provisions at most the union, the safe upper bound. The lowering itself is exact (it merely resolves needs into collectives); the laxness it carries is the account we already owned from §4.3.

This is "operator $\times$ layout is a sum," on the communication side. The physics says what it needs ($\sigma$); the layout says who is where (the topology); lowering, and lowering alone, puts the two together. $\sigma$ never learns the process topology, and $\Lambda$ never learns the stencil. They meet only here.

> **Promise (Claim 7.3):** lowering each term's communication and taking the union equals taking the union of the $\sigma$'s and lowering once; and lowering carries the lax over-estimate of §4.3 faithfully. Error: the lowering itself is exact; the laxness is inherited from §4.3. It is guarded by `test_kinetic_communication_contract`.

All three promises are paid — assemble anywhere, layout-blind, communication carried. Together they say one thing: **lowering preserves everything the operator is.** The recipe crosses over (exactly, and regroupable), the layout-independence crosses (exactly), the communication crosses (as the lax union). Both halves of the pair $([\![\mathsf{op}]\!],\sigma)$ arrive intact on the executable side. The right half of the spine now stands. What remains is to **drive** it: to let the timestepper compose the lowered stages (Chapter 8), and the runtime run the loop and report progress (Chapter 9).
