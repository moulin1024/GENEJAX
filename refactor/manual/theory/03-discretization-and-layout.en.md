# Chapter 3 · Discretization and Layout: $\pi_\Lambda$ and $\mathbf{Lay}$

> Mirror: [User §3](../user/03-discretization-and-layout.en.md)

## 3.1 Discretization: Sampling and Arrangement

The discretization map $\pi_\Lambda$ was named in Chapter 1. This section factors it, because its two factors behave very differently, and the book's whole accounting of error depends on telling them apart.

> **Definition 3.1 (Discretization).** A discretization $\Lambda=(g,\ell)$ consists of a grid $g$ — the number and placement of sample points on each axis — and a layout $\ell$ — how the sampled array is partitioned and spread across the devices. The discretization map factors as
> $$\pi_\Lambda=\mathrm{arrange}_\ell\circ\mathrm{sample}_g,$$
> where $\mathrm{sample}_g:\mathcal{S}\to\mathcal{S}_g$ samples the continuous state onto the grid, and $\mathrm{arrange}_\ell:\mathcal{S}_g\to\mathcal{S}_\Lambda$ rearranges the sampled array into its laid-out form.

> **Remark (lossy and lossless).** $\mathrm{sample}_g$ is lossy: it has no inverse (Chapter 1), and every equation that crosses it carries $+O(h^k)$. $\mathrm{arrange}_\ell$ is an isomorphism: it merely permutes and partitions array entries, losing nothing, and $\mathrm{arrange}_\ell^{-1}$ exists exactly. This is the precise form of the distinction drawn in §2.5 — the layout can be forgotten exactly, the sampling cannot. All of the book's truncation error lives in $\mathrm{sample}_g$; all of Chapter 7's naturality lives in $\mathrm{arrange}_\ell$.

This factoring fixes the weight of the chapter. The grid $g$ is largely set by the model (Chapter 2) and by mesh generation: it fixes the dimension of $\mathcal{S}_g$, and with it the unavoidable order of truncation. What genuinely varies, and genuinely needs to be organized, is the layout $\ell$. The seed left by §2.2 — that the distribution space factors along its axes, the factors independent — takes root here: $\ell$ decides, factor by factor, how each axis is cut and placed, and the independence of the factors guarantees that these decisions do not disturb one another.

The next three sections develop $\ell$. §3.2 gives the requested form of sharding, `ShardingSpec`, and shows that single-process execution is the special case in which every partition count is one (Claim 3.1). §3.3 gives the halo — the width of the neighbourhood a cut axis requires — which comes from the support $\sigma$ of an operator (Chapter 4) and is the place where physics lands on a layout. §3.4 packs all layouts into the category $\mathbf{Lay}$: objects are layouts, morphisms are reshardings $\rho:\Lambda\to\Lambda'$; this is the category over which Chapter 7's naturality ranges.

## 3.2 Sharding: Cutting Along Axes

The heart of the layout $\ell$ is sharding: along which axes to cut, and into how many pieces each.

> **Definition 3.2 (Sharding spec).** A sharding spec assigns to each axis $a$ a partition count $p_a\in\mathbb{N}_{\ge 1}$, with $p_a=1$ by default (the axis is replicated, not cut), together with a halo width (see §3.3). In the code this is `ShardingSpec`, built from several `AxisShardingSpec(axis, parts, halo_width)`.

Section 2.2 showed that the distribution space factors along its axes as a tensor product, $\mathcal{V}_{\text{dist}}\cong\bigotimes_a\mathbb{R}^{N_a}$. A sharding spec acts on it factor by factor: it subdivides the factor $\mathbb{R}^{N_a}$ into $p_a$ contiguous blocks, independently of the other factors. The processes then form the Cartesian product of these per-axis partitions, so their number is

$$
P=\prod_a p_a.
$$

The tensor product of axes is thereby mirrored by a Cartesian product of partitions; it is this mirroring that, structurally, keeps the choices on different axes from interfering. An axis of global size $N_a$ cut into $p_a$ pieces gives each process one contiguous block; in the resolved layout (§3.4) this is recorded as an interval $[\text{local\_start},\text{local\_end})$ together with $\text{global\_size}=N_a$. The local shape is the product of the per-axis block lengths, the global shape the product of the $N_a$.

> **Remark (current implementation).** The Cartesian product $P=\prod_a p_a$ is the general design that `ShardingSpec` (with its per-axis `AxisShardingSpec`) admits. The present `resolve_sharding_layout` implements only one slice of it: at most one axis may be partitioned, and that axis's $p_a$ must equal `process_count`, on pain of `NotImplementedError`. The multi-axis Cartesian mesh is the design contract, not yet filled in by the code. The book states the design contract, and notes the implemented slice here — one concrete discharge of the "documentation before code" stance.

By §3.1, every $\mathrm{arrange}_\ell$ is an isomorphism — it only permutes and partitions array entries, losing nothing. Hence every resharding $\rho:\Lambda\to\Lambda'$ is invertible ($\rho^{-1}$ being the reverse gather/scatter), and the category $\mathbf{Lay}$ is a **groupoid**: any two layouts are isomorphic through some resharding. Claim 3.1 then has a clean statement.

> **Theorem 3.1 (Claim 3.1: single process is a layout).** Single-process execution is the sharding spec with $p_a=1$ for every axis. It is an object of $\mathbf{Lay}$, not a separate construction; in the groupoid $\mathbf{Lay}$ it is isomorphic to every layout. Error: exact (structural).

> **Proof.** Take all $p_a=1$. Then $P=\prod_a p_a=1$, each axis's interval is $[0,N_a)$, the local shape equals the global shape, and $\mathrm{arrange}_\ell=\mathrm{id}$, so $\pi_\Lambda=\mathrm{sample}_g$: the single-process layout adds nothing on top of the sampling. And since $\mathbf{Lay}$ is a groupoid, any layout $\Lambda'$ is joined to the single-process object by an invertible resharding. Single process is therefore not a separate architecture, but the distinguished object of this groupoid at which $\mathrm{arrange}=\mathrm{id}$. Nothing here crosses $\mathrm{sample}_g$; no numerical approximation is involved, and the equality is exact and structural. $\qquad\blacksquare$

## 3.3 Halo: Stencils Need Neighbours

Cutting an axis makes an operator's stencil reach, at the edge of a block, into the data of a neighbouring process. The halo is the fringe of ghost entries provided for this.

> **Definition 3.3 (Halo).** Let an operator have stencil reach $w_a$ on axis $a$. On a sharded axis it requires a halo of width $w_a$: each local block $[s,e)$ is extended to $[s-w_a,\,e+w_a)$, the added entries being ghosts. At a process boundary the ghosts are filled by exchange from the neighbour; at a domain boundary they are filled by a boundary mode (such as the periodic wrap on $\varphi$). The width $w_a$ is a datum of the operator's support $\sigma$ (Chapter 4), not of the layout.

> **Remark (physics landing on a layout).** The halo is the first concrete meeting of $\sigma$ (physics) with $\ell$ (layout). The operator declares its reach; the layout allocates the ghosts and schedules the exchange. In the code this declaration is a `CommunicationPlan`, made of `requires_halo(axis, width, boundary)` entries.

The ghosts are redundant: they are a function of the owned data, together with the boundary mode, and carry no new information. Hence $\mathrm{arrange}_\ell$ with halos is still an isomorphism onto the un-haloed array — the losslessness of §3.1 and the groupoid structure of §3.2 are undisturbed by halos. A halo is a convenience at execution time, not an enlargement of the state space.

> **Remark (lax composition).** Chaining operators combines their halo requirements: on each axis the required width is the maximum (for distinct neighbour sets, the union), that is, $\sigma(g\circ f)\le\sigma(g)\star\sigma(f)$. This is the laxness foretold in Chapter 1; Chapter 4 makes it precise.

## 3.4 The Category Lay: Resharding as Morphisms

The previous three sections made all the choices of the layout $\ell$. This section gathers them into a category.

> **Definition 3.4 (The category Lay).** The objects of $\mathbf{Lay}$ are the resolved layouts: a layout gives each axis a partition $\mathrm{AxisPartition}(\text{global\_size},\text{local\_start},\text{local\_end},\text{halo\_width})$, together with a process grid $(\text{process\_index},\text{process\_count}=\prod_a p_a)$. Its morphisms are the reshardings $\rho:\Lambda\to\Lambda'$, the maps that redistribute data from one partition to another; the identity is the no-op, and composition is the concatenation of redistributions. By §3.2 every morphism is invertible, so $\mathbf{Lay}$ is a groupoid.

The request and the object must be kept apart. The request is `ShardingSpec` (§3.2), carrying only the intent "cut $\varphi$ into 4." Resolution combines the request, the grid sizes, and the process information into an object:

$$
\texttt{resolve\_sharding\_layout}:(\texttt{ShardingSpec},\ \{N_a\}_a,\ \texttt{ProcessInfo})\longmapsto \texttt{ShardingLayout}\in\mathbf{Lay}.
$$

`ShardingSpec` is the syntax; the `ShardingLayout` in $\mathbf{Lay}$ is the object. Each `AxisPartition` records a `halo_width`, and the halo a layout reserves must meet the requirement an operator declares in §3.3. The operator's communication requirement itself — the `CommunicationPlan`, the support $\sigma$ of Chapter 4 — is not fused into the layout; it travels alongside it, bound together in the runtime context below.

> **Remark (the runtime contract).** The resolved `ShardingLayout` bound together with its `CommunicationPlan` is the `RuntimeShardContext` — the single object consumed by the runtime, the observers, and IO. The runtime must receive it before state allocation, compilation, stepping, or output (Chapter 9); nothing downstream may reinvent the sharding metadata from ad hoc sources. One resolved layout runs the length of the run.

With this, the two factors of $\pi_\Lambda$ are each in place: the lossy $\mathrm{sample}_g$ is fixed by the model (Chapter 2) and mesh generation, the lossless $\mathrm{arrange}_\ell$ is organized by this chapter's groupoid $\mathbf{Lay}$. The left half of the spine — discretization and layout — now stands. The right half is the lowering $\Pi_\Lambda:\mathbf{Phys}\to\mathbf{Exec}$, which takes $\Lambda\in\mathbf{Lay}$ as a parameter; the central proposition of Chapter 7, that lowering is natural in $\mathbf{Lay}$, is a natural transformation indexed by the groupoid built here. This chapter has built that index category; the proposition is left to Chapter 7.
