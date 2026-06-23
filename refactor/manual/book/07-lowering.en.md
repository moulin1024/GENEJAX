# Chapter 7 · Lowering

> This chapter integrates the User and Theory manuals: plain language leads the way, and definitions and theorems crystallize where they should.

The first six chapters built the left half of the spine: the operator (Chapter 4's pair), the layout (Chapter 3's $\mathbf{Lay}$), and the field solve that steps out of $\mathbf{Phys}$ (Chapter 6). This chapter stands at the right half — the lowering $\Pi_\Lambda$, the one meeting point that brings physical intent and execution detail together. It must keep three promises: assembly freedom, layout independence, communication carried (§7.2–7.4). The second is the book's central theorem — Chapter 1's "change the layout, the physics is unchanged" is here proved as a naturality. To read this chapter is to watch the spine joined.

## 7.1 What lowering does: spreading the operator onto the layout

Chapter 1 gave the shape of the spine:

```text
operator = StaticRhs(model)
layout   = RuntimeLayout(sharding)
lowered  = backend.lower(operator, layout, policies)
state    = stepper.apply(lowered, state)
```

The first six chapters have been building the first two lines: the operator (Chapter 4, recipe plus support) and the layout (Chapter 3, $\mathbf{Lay}$). This chapter stands at the third line — `backend.lower`. Lowering takes three things and makes runnable code: the operator, the layout, and a policy (which backend, what capabilities it has); the product is an executable stage — a kernel that, given spread-out state, computes a spread-out right-hand side.

> **Definition 7.1 (Lowering).** Given an operator $\mathsf{op}=([\![\mathsf{op}]\!],\sigma)$, a layout $\Lambda$, and a backend policy $p$, $\Pi_\Lambda(\mathsf{op},p)=\texttt{ExecutableStage}$, consisting of a kernel realizing $[\![\mathsf{op}]\!]$ on $\mathcal{S}_\Lambda$ and a communication schedule realizing $\sigma$ on $\Lambda$. This is exactly the two **halves** of Chapter 4's pair each landing: the denotation becomes a kernel, the support becomes a communication schedule. In the code it is an assembly line: `lower_runtime_plan` + `lower_dynamic_state` + `lower_communication_plan` → `build_executable_stage`.

> **Remark (the backend boundary).** This is the **one** place where backend-specific things live (`BackendKind`, `BackendCapabilities`: JAX compilation, device mesh, partition spec) (Chapter 1, the design rules). Above it, the physics knows nothing; below it, there is only this. Lowering is the one point where the two lines of physical intent and execution detail meet — the "meeting place" the book keeps speaking of. $\mathbf{Phys}$ and $\mathbf{Lay}$ carry none of it.

> **Remark (the current implementation).** The backend is currently "fake": a contract-layer lowering that runs and tests this boundary and the three laws it must keep (§7.2–7.4); the real JAX backend is still a stub. On the stance of "documentation before code," the lowering boundary and its three theorems are defined and tested at the contract layer; the JAX landing comes later.

Lay out lowering's products, and it makes a set of backend-facing records: `LoweredArray` (payload, storage mode, axes, global/local shape), `LoweredState` (lowered distribution and fields), `LoweredCommunicationAction` (a declaration of one halo/reduction/gather action), `CommunicationSchedule` (one stage's ordered action steps), `ExecutableStage` (that executable boundary). The lowering functions correspond one to one: `lower_array_view`, `lower_dynamic_state`, `lower_runtime_plan`, `lower_communication_plan`, `schedule_communication_actions`. Of these, `lower_communication_plan` maps abstract requirements to actions one by one: `HaloRequirement → halo_exchange`, `ReductionRequirement → reduction`, `GatherRequirement → gather`.

The layer that actually moves data hides behind a protocol called `CommunicationAdapter`, which declares only four methods: `exchange_halo`, `reduce`, `gather`, `broadcast`. Different backends implement this one protocol: `FakeCommunicationAdapter` only checks capabilities and returns metadata, moving no data (the contract layer uses it now); `LocalCommunicationAdapter` really moves, with local numpy; `JaxCommunicationAdapter` is the JAX-payload prototype. What matters is: a new prototype of real communication need only implement this adapter protocol, and **not** touch the runtime, state, stage, or physics code. This is the boundary discipline of the "meeting place" — shut everything backend-volatile behind this one protocol.

The rest of this chapter is the three promises lowering must keep: assembly freedom (§7.2), layout independence (§7.3), communication carried (§7.4). It is exactly these three that make "one run path" possible.

## 7.2 Assembly freedom: functoriality and additivity

§4.4 made a promise: lowering will respect that plus sign. Here we repay it, and add another of the same kind — about composition. **Additivity**: lowering static, collision, and induction each and adding, and lowering the whole sum at once, are the same thing; the reason is plain — spreading arrays onto a layout, and adding arrays, commute (spreading is only a rearrangement, and rearrangement is transparent to addition). **Functoriality**: a chain of successive stages lowered is just doing the lowered $f$, then the lowered $g$.

> **Theorem 7.1 (Claim 7.1: assembly freedom).** $\Pi_\Lambda$ is both additive and a functor: $\Pi_\Lambda(f+g)=\Pi_\Lambda(f)+\Pi_\Lambda(g)$, $\Pi_\Lambda(0)=0$; $\Pi_\Lambda(g\circ f)=\Pi_\Lambda(g)\circ\Pi_\Lambda(f)$, $\Pi_\Lambda(\mathrm{id})=\mathrm{id}$. Error: exact (structural). Guarded by `test_backend_lowering`.

> **Proof.** On operators, lowering takes the conjugate form $\Pi_\Lambda(\,\cdot\,)=\mathrm{arrange}_\ell\circ(\,\cdot\,)_g\circ\mathrm{arrange}_\ell^{-1}$, with $(\,\cdot\,)_g$ the grid-level discrete operator and $\mathrm{arrange}_\ell$ a linear isomorphism (§3.1). Linearity gives additivity; conjugation gives functoriality ($\mathrm{arrange}_\ell^{-1}\mathrm{arrange}_\ell=\mathrm{id}$ cancels). All exact: $\mathrm{arrange}_\ell$ is lossless, and this comparison crosses no $\mathrm{sample}_g$ (the same grid $g$ on both sides). $\qquad\blacksquare$

The reward is "assembly freedom." Since both $+$ and $\circ$ pass safely through lowering, you may regroup the terms and stages however convenient: take them apart for diagnostics to see each term's contribution, merge them into one big kernel for fusion, time them separately for profiling — and the result is identical to the letter, and this "identical" is **exact** (it concerns how arrays are added and composed, which is exact). It is exactly this that lets production, profiling, and memory share one run path (Claim 9.2).

Take an example of how "assembly freedom" saves trouble. In production you want to fuse static, collision, and induction into one big kernel, sparing a few memory round-trips; for diagnostics you want the three split apart, each computed to see who contributes how much; for profiling you want each timed separately. Functoriality and additivity guarantee: these three ways of assembling compute the total RHS **bit for bit identically** (not approximately — the exact identity of array addition and composition). So you need not write a separate set of operators for a "diagnostics mode," nor fear that the "fused version" and the "split version" compute different physics. The same batch of lowered parts, assembled however you like, the physics unchanged. This is the root, on the operator side, of Chapter 9's "one run path serving production/profiling/memory at once": that path can be only one precisely because the freedom of assembly does not change the result.

## 7.3 Layout independence: naturality

This is the one the whole book has been walking toward, the meeting of the spine's right half with Chapter 1's promise.

**Statement.** Take a reshard — a change from one layout to another, say cutting some axis across more processes. Then "reshard, then take a step" and "take a step, then reshard" give **the same result**.

> **Theorem 7.2 (Claim 7.2: layout independence / naturality).** For every reshard $\rho:\Lambda\to\Lambda'$ in $\mathbf{Lay}$, $R_\rho\circ\Pi_\Lambda(\mathsf{op})=\Pi_{\Lambda'}(\mathsf{op})\circ R_\rho$. That is, $\Pi_{(-)}(\mathsf{op})$ is a natural transformation on the layout functor — lowering is natural in $\mathbf{Lay}$. Error: exact in exact arithmetic; the two sides differ only by $O(\varepsilon_{\text{machine}})$, from non-associative floating-point reduction.

$$
\begin{array}{ccc}
\mathcal{S}_\Lambda & \xrightarrow{\ \Pi_\Lambda(\mathsf{op})\ } & \mathcal{S}_\Lambda\\[2pt]
{\scriptstyle R_\rho}\big\downarrow & & \big\downarrow{\scriptstyle R_\rho}\\[2pt]
\mathcal{S}_{\Lambda'} & \xrightarrow{\ \Pi_{\Lambda'}(\mathsf{op})\ } & \mathcal{S}_{\Lambda'}
\end{array}
$$

> **Proof.** By §3.2's groupoid $R_\rho=\mathrm{arrange}_{\ell'}\circ\mathrm{arrange}_\ell^{-1}$; by §7.2, $\Pi_\Lambda(\mathsf{op})=\mathrm{arrange}_\ell\circ A_g\circ\mathrm{arrange}_\ell^{-1}$. Each side reduces to $\mathrm{arrange}_{\ell'}\,A_g\,\mathrm{arrange}_\ell^{-1}$, hence equal. The same $A_g$ appears on both sides (the same grid $g$), so $\mathrm{sample}_g$'s truncation is common to both and does not enter this equation. $\qquad\blacksquare$

**Why exact, not $O(h^k)$.** Reshard is pure movement, losing nothing (§3.1); the two orders use the same grid, so the discretization error that step carries is the same on both sides and cancels in the comparison. The two answers are not "close," they are **equal**. The one small honesty to add: in real floating point, the two may differ in the last bit or two, because different layouts sum halos and gather a string of numbers in different orders, with slightly different rounding — this is $O(\varepsilon_{\text{machine}})$, not $O(h^k)$.

> **Remark (the spine).** This is the central theorem. The lowering $\Pi_{(-)}:\mathbf{Phys}\to[\mathbf{Lay},\mathbf{Exec}]$ is natural in $\mathbf{Lay}$; and naturality is precisely the categorical name for "not depending on a choice." It is the coordinate independence of Chapters 1 and 5 raised one level — and **exact**, not off even by the truncation order. The physics genuinely does not know, and genuinely does not care, on how many GPUs it runs, which axis you cut. In practice: you may debug on one process and trust the answer on a thousand; serial and parallel agreeing bit for bit (`test_sharding_*`) is its face on the empirical side.

One more word on the weight of this theorem's "exact," for it is not of a kind with the $O(h^k)$ equals signs elsewhere. Layout independence is **exact** (at most the last floating-point bits differ), not an approximation in the convergence sense — the reason is §3.1: reshard passes only through $\mathrm{arrange}_\ell$ (lossless), crossing no $\mathrm{sample}_g$ (lossy). This fits exactly the analogy of Chapter 1's "natural = independent of a choice of basis": just as $V\cong V^{**}$ does not depend on which basis you pick and is an exact canonical isomorphism, the lowered operator does not depend on which axis you cut and is exactly layout-independent. So "debug on one, trust on a thousand" is no engineering optimism but a direct corollary of this exact naturality; `test_sharding_*` comparing single-machine and multi-shard results bit for bit is exactly its empirical face.

## 7.4 Carrying the communication: lax compatibility

Two promises repaid, both on the **value** side. The third concerns the operator's **other** half — the support $\sigma$ (Chapter 4). Lowering takes $\sigma$ and turns it into an actual communication schedule under this layout: each halo becomes an exchange between neighbouring processes, each reduction an all-reduce, each gather a gather. The layout knows who neighbours whom (Chapter 3), $\sigma$ knows what to send, and lowering brings the two together.

> **Definition 7.2 (Lowering of $\sigma$).** $\Pi_\Lambda^{\sigma}:\text{CommPlans}\to\text{Schedules}_\Lambda$, resolving each halo/reduction/gather requirement into a collective according to layout $\Lambda$'s process topology (§3.4). In the code this is `lower_communication_plan`.

> **Theorem 7.3 (Claim 7.3: lax compatibility).** $\Pi_\Lambda^{\sigma}$ is a join-semilattice homomorphism: $\Pi_\Lambda^{\sigma}(p\vee q)=\Pi_\Lambda^{\sigma}(p)\vee\Pi_\Lambda^{\sigma}(q)$, $\Pi_\Lambda^{\sigma}(\bot)=\varnothing$. So a composite operator's communication, whether "join then lower" or "lower then join," gives the same schedule, and §4.3's lax inequality is carried over faithfully: $\Pi_\Lambda^{\sigma}(\sigma(g\circ f))\sqsubseteq\Pi_\Lambda^{\sigma}(\sigma(g))\vee\Pi_\Lambda^{\sigma}(\sigma(f))$. Error: lowering itself exact; the laxness inherited from §4.3. Guarded by `test_kinetic_communication_contract`.

> **Proof.** Resolution proceeds requirement by requirement, the union of requirements mapping to the union of resolved collectives (dedup preserved), $\bot$ to the empty schedule, hence a join-semilattice homomorphism. The $\sqsubseteq$ follows from $\sigma(g\circ f)\le\sigma(g)\vee\sigma(f)$ (§4.3) and monotonicity. $\qquad\blacksquare$

> **Remark (operator × layout = sum, communication side).** Physics declares $\sigma$, the layout furnishes the topology (who neighbours whom), and lowering, and lowering alone, resolves and joins the two. $\sigma$ never asks after the process topology, $\Lambda$ never asks after the stencil — the former is grid/stencil (Chapters 4, 5), the latter process topology (Chapter 3) — and the two meet only at lowering. This is the central design principle, an instance on the communication side.

Set the three promises side by side, and you find they are really one thing said twice, once on each side. On the value side (§7.2, §7.3): the denotation $[\![\mathsf{op}]\!]$, lowered, both respects addition and composition (regroupable) and is exactly unchanged under a change of layout. On the communication side (§7.4): the support $\sigma$, lowered, carries the join-semilattice structure across intact (join then lower = lower then join), inheriting even that lax inequality faithfully. The two halves of the pair $([\![\mathsf{op}]\!],\sigma)$ go their own ways at the lowering gate yet both pass intact — the denotation half exact, the support half lax, which are exactly their respective properties as defined in Chapter 4. Lowering has neither secretly added anything to the operator nor dropped anything: it only faithfully translates that pair in $\mathbf{Phys}$ into $\mathbf{Exec}$.

The three promises are all repaid — assembly freedom, layout independence, communication carried. Together they say one sentence: **lowering preserves the whole of the operator.** The recipe passes over (exact, regroupable), layout independence passes over (exact), the communication passes over (by the lax join). The two halves of the pair $([\![\mathsf{op}]\!],\sigma)$ both arrive intact on the executable side. The right half of the spine now stands firm. What remains is to **drive** it: let the timestep chain the lowered stages (Chapter 8), let the runtime run that loop and report its progress (Chapter 9).
