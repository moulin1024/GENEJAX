# Chapter 7 · Lowering: the Functor $\Pi_\Lambda$

> Mirror: [User §7](../user/07-lowering.en.md)

## 7.1 What Lowering Does: Laying an Operator onto a Layout

Chapter 1 (Definition 1.4) recorded lowering as the functor $\Pi_\Lambda:\mathbf{Phys}\to\mathbf{Exec}$, with $\Pi_\Lambda([\![\mathsf{op}]\!])=\mathrm{lower}(\mathsf{op},\Lambda,p)$. This section gives its action on morphisms and lays out the three theorems of the chapter.

On objects, $\Pi_\Lambda$ carries $\mathcal{S}$ to the laid-out array space $\mathcal{S}_\Lambda$ — that is $\pi_\Lambda$ (Chapter 3). On morphisms, it consumes **both halves** of the pair $\mathsf{op}=([\![\mathsf{op}]\!],\sigma)$ of Chapter 4: the denotation $[\![\mathsf{op}]\!]$ becomes a kernel on $\mathcal{S}_\Lambda$, and the support $\sigma$ becomes a communication schedule on $\Lambda$.

> **Definition 7.1 (Lowering).** Given an operator $\mathsf{op}=([\![\mathsf{op}]\!],\sigma)$, a layout $\Lambda$, and a backend policy $p$,
> $$\Pi_\Lambda(\mathsf{op},p)=\texttt{ExecutableStage},$$
> comprising a kernel that realizes $[\![\mathsf{op}]\!]$ on $\mathcal{S}_\Lambda$ and a communication schedule that realizes $\sigma$ on $\Lambda$. In the code: `lower_runtime_plan`, `lower_dynamic_state` (giving the $\pi_\Lambda$-image, the `LoweredState` with global and local shapes), `lower_communication_plan`, and `build_executable_stage`.

> **Remark (the backend boundary).** This is the sole locus of backend-specific data (`BackendKind`, `BackendCapabilities`: JAX compilation, the device mesh, partition specs) (Chapter 1, the design rules). Neither $\mathbf{Phys}$ nor $\mathbf{Lay}$ carries any of it.

> **Remark (implementation slice).** The backend at present is "fake": a contract-level lowering that exercises the three laws §7.2–7.4 of this chapter, with tests; the JAX backend is still a stub. By the "documentation before code" stance, the lowering boundary and its three theorems are defined and tested at the contract level, and the JAX realization is future work.

The next three sections give the theorems lowering must satisfy: §7.2 functoriality and additivity (Claim 7.1); §7.3 naturality (Claim 7.2, the centre of the spine); §7.4 compatibility with the support's join-semilattice (Claim 7.3). Together they are the whole warrant for a single runtime path serving production, profiling, and memory.

## 7.2 Assemble Anywhere: Functoriality and Additivity

In §4.4 the RHS contributions formed a commutative monoid under $+$, and stages composed under $\circ$. This section proves lowering compatible with both.

> **Theorem 7.1 (Claim 7.1: assemble anywhere).** $\Pi_\Lambda$ is both additive and functorial:
> $$\Pi_\Lambda(f+g)=\Pi_\Lambda(f)+\Pi_\Lambda(g),\quad \Pi_\Lambda(0)=0;$$
> $$\Pi_\Lambda(g\circ f)=\Pi_\Lambda(g)\circ\Pi_\Lambda(f),\quad \Pi_\Lambda(\mathrm{id})=\mathrm{id}.$$
> Error: exact (structural). Guarded by `test_backend_lowering`.

> **Proof.** On operators, lowering takes the conjugate form $\Pi_\Lambda(\,\cdot\,)=\mathrm{arrange}_\ell\circ(\,\cdot\,)_g\circ\mathrm{arrange}_\ell^{-1}$, where $(\,\cdot\,)_g$ is the grid-level discrete operator and $\mathrm{arrange}_\ell$ is a linear isomorphism (§3.1). Linearity of $\mathrm{arrange}_\ell$ gives additivity; conjugation gives functoriality — the $\mathrm{arrange}_\ell^{-1}\mathrm{arrange}_\ell=\mathrm{id}$ telescopes, and $(g\circ f)_g=g_g\circ f_g$ carries over. All exact: $\mathrm{arrange}_\ell$ is lossless (§3.1), and the comparison crosses no $\mathrm{sample}_g$ (both sides share the one grid $g$). $\qquad\blacksquare$

> **Remark (assemble anywhere).** Additivity and functoriality together mean that the summands and the stages may be regrouped without changing the lowered result. Diagnostics (split out the terms to read their contributions), fusion (merge them into one kernel), and profiling (time them separately) are all such regroupings; hence one code path serves all three (Claim 9.2). On the value side the regrouping is by the exact $+$ (this section); on the communication side, by the join $\vee$ of the semilattice (§4.3, lax, treated in §7.4). Each side is conserved separately, and lowering respects both at once.

## 7.3 Layout-Blind: Naturality

This is the central theorem of the book: the right half of the spine, meeting the promise of Chapter 1.

> **Theorem 7.2 (Claim 7.2: layout-blindness / naturality).** For every resharding $\rho:\Lambda\to\Lambda'$ in $\mathbf{Lay}$,
> $$R_\rho\circ\Pi_\Lambda(\mathsf{op})=\Pi_{\Lambda'}(\mathsf{op})\circ R_\rho.$$
> That is, $\Pi_{(-)}(\mathsf{op})$ is a natural transformation over the layout functor — lowering is natural in $\mathbf{Lay}$. Error: exact in exact arithmetic; the two sides differ by $O(\varepsilon_{\text{machine}})$, from non-associative floating-point reductions.

$$
\begin{array}{ccc}
\mathcal{S}_\Lambda & \xrightarrow{\ \Pi_\Lambda(\mathsf{op})\ } & \mathcal{S}_\Lambda\\[2pt]
{\scriptstyle R_\rho}\big\downarrow & & \big\downarrow{\scriptstyle R_\rho}\\[2pt]
\mathcal{S}_{\Lambda'} & \xrightarrow{\ \Pi_{\Lambda'}(\mathsf{op})\ } & \mathcal{S}_{\Lambda'}
\end{array}
$$

> **Proof.** By the groupoid of §3.2, $R_\rho=\mathrm{arrange}_{\ell'}\circ\mathrm{arrange}_\ell^{-1}$; by §7.2, $\Pi_\Lambda(\mathsf{op})=\mathrm{arrange}_\ell\circ A_g\circ\mathrm{arrange}_\ell^{-1}$ with $A_g$ the grid-level operator. Then
> $$R_\rho\circ\Pi_\Lambda(\mathsf{op})=\mathrm{arrange}_{\ell'}\,\mathrm{arrange}_\ell^{-1}\,\mathrm{arrange}_\ell\,A_g\,\mathrm{arrange}_\ell^{-1}=\mathrm{arrange}_{\ell'}\,A_g\,\mathrm{arrange}_\ell^{-1},$$
> $$\Pi_{\Lambda'}(\mathsf{op})\circ R_\rho=\mathrm{arrange}_{\ell'}\,A_g\,\mathrm{arrange}_{\ell'}^{-1}\,\mathrm{arrange}_{\ell'}\,\mathrm{arrange}_\ell^{-1}=\mathrm{arrange}_{\ell'}\,A_g\,\mathrm{arrange}_\ell^{-1}.$$
> The two are equal. The same $A_g$ (the one grid $g$) appears on both sides, so the truncation of $\mathrm{sample}_g$ is shared and does not enter the equality. $\qquad\blacksquare$

> **Remark (why exact, not $O(h^k)$).** The square lives entirely within $\mathrm{arrange}$ (the lossless half, §3.1), at fixed $g$. Both sides carry the identical $O(h^k)$ relative to the continuous evolution, which cancels in the comparison. The residual discrepancy is $O(\varepsilon_{\text{machine}})$: collectives (halo reductions, gathers) reorder floating-point additions, and addition is non-associative. This is stronger than $+O(h^k)$ — the physics is layout-independent exactly, not even to truncation order.

> **Remark (the spine).** This is the central theorem. The lowering $\Pi_{(-)}:\mathbf{Phys}\to[\mathbf{Lay},\mathbf{Exec}]$ is natural in $\mathbf{Lay}$; and naturality is the categorical name for "independent of the choice." It is the coordinate independence of Chapters 1 and 5, one level up — and exact, not approximate. Single-process (Claim 3.1) and any multi-process layout compute the same physics; the bit-for-bit agreement of serial and parallel (`test_sharding_*`) is its empirical face.

## 7.4 Carrying the Communication: Lax Compatibility

Sections 7.2–7.3 treated the value side of the operator ($[\![\mathsf{op}]\!]$). This section treats the other half — the support $\sigma$. Recall §4.3: $\sigma\in(\text{CommPlans},\vee,\bot)$ is a join-semilattice, lax under composition (Claim 4.2).

The lowering of $\sigma$ resolves each communication requirement against $\Lambda$ into a concrete collective:

> **Definition 7.2 (Lowering of $\sigma$).** $\Pi_\Lambda^{\sigma}:\text{CommPlans}\to\text{Schedules}_\Lambda$ resolves each halo / reduction / gather requirement, against the process topology of $\Lambda$ (§3.4), into a halo exchange / all-reduce / gather. In the code this is `lower_communication_plan`.

> **Theorem 7.3 (Claim 7.3: lax compatibility).** $\Pi_\Lambda^{\sigma}$ is a join-semilattice homomorphism:
> $$\Pi_\Lambda^{\sigma}(p\vee q)=\Pi_\Lambda^{\sigma}(p)\vee\Pi_\Lambda^{\sigma}(q),\qquad \Pi_\Lambda^{\sigma}(\bot)=\varnothing.$$
> Hence the communication of a composite operator lowers to the same schedule whether one joins then lowers or lowers then joins; and the lax inequality of §4.3 is carried faithfully:
> $$\Pi_\Lambda^{\sigma}\big(\sigma(g\circ f)\big)\ \sqsubseteq\ \Pi_\Lambda^{\sigma}(\sigma(g))\vee\Pi_\Lambda^{\sigma}(\sigma(f)).$$
> Error: the lowering itself is exact; the laxness is inherited from §4.3. Guarded by `test_kinetic_communication_contract`.

> **Proof.** Resolution proceeds requirement by requirement, so a union of requirements maps to a union of resolved collectives (deduplication preserved), and $\bot$ maps to the empty schedule; hence $\Pi_\Lambda^{\sigma}$ is a join-semilattice homomorphism. The $\sqsubseteq$ follows from $\sigma(g\circ f)\le\sigma(g)\vee\sigma(f)$ (§4.3) and the monotonicity of $\Pi_\Lambda^{\sigma}$. $\qquad\blacksquare$

> **Remark (operator $\times$ layout is a sum, communication side).** The physics declares $\sigma$; the layout $\Lambda$ supplies the topology (who neighbours whom, §3.4); lowering, and lowering alone, resolves and joins the two. $\sigma$ never learns the process topology, and $\Lambda$ never learns the stencil — the former is grid/stencil (Chapters 4–5), the latter process topology (Chapter 3) — and they meet only at lowering. This is the central design principle in its communication-side instance.

> **Remark (the spine complete).** Theorems 7.1–7.3 together: $\Pi_\Lambda$ preserves the value structure ($+,\circ$) exactly, preserves layout-independence (naturality) exactly, and preserves the communication ($\sigma$, lax) as a join-semilattice homomorphism. Both halves of the pair $([\![\mathsf{op}]\!],\sigma)$ cross to $\mathbf{Exec}$ intact. The right half of the spine is complete. What remains is to drive it: Chapter 8 sequences the lowered stages with a stepper, and Chapter 9 runs the loop and emits events.
