# Chapter 3 · Discretization and Layout

> This chapter integrates the User and Theory manuals: plain language leads the way, and definitions and theorems crystallize where they should.

## 3.1 Discretization: Sampling and Arrangement

The state of the previous chapter — the distribution function and the fields — is a continuous thing, a function. But a machine cannot hold a function; it can hold only a finite string of numbers. So the first thing any run does is turn the continuous state into a finite one: write down the values at a finite set of grid points. That act is discretization.

But discretization is not only "how fine the grid." When you discretize, you make two quite different kinds of decision at once, worth seeing apart. The first: how many points, and where — how dense the R–Z mesh, how many toroidal planes, how many cells in $v_\parallel$ and $\mu$. The second: once you have the points, how to spread them over the machines — all on one card, or this half here and that half there.

These differ in a deep way. The first loses information: a continuous function sampled at finitely many points can never be recovered exactly — that is where the truncation error of Chapter 1 comes from. The second loses nothing: split a string of numbers across two cards and gather it back, and you have exactly the string you began with. One is lossy; the other is mere rearrangement. Pack both decisions into a single object, and you have what we call the discretization.

> **Definition 3.1 (Discretization).** A discretization $\Lambda=(g,\ell)$ consists of a grid $g$ (the number and placement of sample points on each axis) and a layout $\ell$ (how the sampled array is partitioned and spread across devices). The discretization map factors as
> $$\pi_\Lambda=\mathrm{arrange}_\ell\circ\mathrm{sample}_g,$$
> where $\mathrm{sample}_g:\mathcal{S}\to\mathcal{S}_g$ samples the continuous state onto the grid, and $\mathrm{arrange}_\ell:\mathcal{S}_g\to\mathcal{S}_\Lambda$ rearranges the sampled array into its laid-out form.

The factoring is not for its own sake — it pins the two kinds of decision onto the two factors, and the book's whole accounting of error depends on telling them apart.

> **Remark (lossy and lossless).** $\mathrm{sample}_g$ is lossy: it has no inverse (Chapter 1), and every equation crossing it carries $+O(h^k)$. $\mathrm{arrange}_\ell$ is an isomorphism: it merely permutes and partitions array entries, losing nothing, and $\mathrm{arrange}_\ell^{-1}$ exists exactly. This is the precise form of §2.5's distinction — the layout can be forgotten exactly, the sampling cannot. All of the book's truncation error lives in $\mathrm{sample}_g$; all of Chapter 7's naturality lives in $\mathrm{arrange}_\ell$.

The factoring also sets the weight of the chapter. The grid $g$ is largely fixed by the model (Chapter 2) and mesh generation: it fixes the dimension of $\mathcal{S}_g$ and the unavoidable order of truncation. What varies, and needs organizing, is the layout $\ell$. The seed of §2.2 — the distribution space factors along its axes, the factors independent — takes root here: $\ell$ decides, factor by factor, how each axis is cut and placed, and their independence keeps the decisions from disturbing one another. The next three sections take $\ell$ apart: §3.2 sharding, §3.3 the halo, §3.4 the category $\mathbf{Lay}$.

## 3.2 Sharding: Cutting Along Axes

To shard is to cut. Take an axis — the toroidal planes, say — and hand the first few to one process, the next few to another. The only real choice is which axes to cut, and into how many pieces each. Every axis carries its own `parts`. And — here Chapter 2's "the axes are independent" pays off — the choice on one does not touch the others; you decide each axis on its own.

> **Definition 3.2 (Sharding spec).** A sharding spec assigns to each axis $a$ a partition count $p_a\in\mathbb{N}_{\ge 1}$, with $p_a=1$ by default (the axis is replicated, not cut), and a halo width (§3.3). In the code this is `ShardingSpec`, built from `AxisShardingSpec(axis, parts, halo_width)`.

Cut an axis of 16 planes into 4, and each process holds 4. Globally there are still 16; the logical axes (§2.4) are unchanged; only how much of each axis a process physically holds has changed. The processes form a grid: one per combination of pieces.

> **Remark (a Cartesian product mirroring the tensor product).** Because the factors are independent, sharding acts factor-wise: it subdivides $\mathbb{R}^{N_a}$ into $p_a$ contiguous blocks, independently of the rest. The processes form the Cartesian product of these per-axis partitions, so their number is $P=\prod_a p_a$. The tensor product of axes (§2.2) is thus mirrored by a Cartesian product of partitions — and it is this mirroring that keeps the choices on different axes from interfering. *Current implementation:* `resolve_sharding_layout` realizes only one slice — at most one axis partitioned, its $p_a$ equal to the process count, else `NotImplementedError`. The multi-axis Cartesian mesh is the design contract `ShardingSpec` admits, not yet filled in.

Now the payoff. What is a single-process run? It is the spec with $p_a=1$ everywhere: nothing cut, one process holding all. From there, scattering the data out or gathering it back is only a moving-about, losing nothing (§3.1, the arrangement is lossless). To say this precisely, note a structure: since every $\mathrm{arrange}_\ell$ is an isomorphism, every resharding $\rho:\Lambda\to\Lambda'$ is invertible (its inverse the reverse gather/scatter), so $\mathbf{Lay}$ is a **groupoid** — any two layouts are isomorphic through some resharding.

> **Theorem 3.1 (Claim 3.1: single process is a layout).** Single-process execution is the spec with $p_a=1$ for every axis. It is an object of $\mathbf{Lay}$, not a separate construction; in the groupoid it is isomorphic to every layout. Error: exact (structural).

> **Proof.** With all $p_a=1$, $P=1$, each axis's interval is $[0,N_a)$, the local shape equals the global, and $\mathrm{arrange}_\ell=\mathrm{id}$, so $\pi_\Lambda=\mathrm{sample}_g$: the single-process layout adds nothing over the sampling. Since $\mathbf{Lay}$ is a groupoid, any layout is joined to it by an invertible resharding. Single process is therefore not a separate architecture, but the distinguished object at which $\mathrm{arrange}=\mathrm{id}$. Nothing crosses $\mathrm{sample}_g$; the equality is exact and structural. $\qquad\blacksquare$

This is why the serial case never needs an architecture of its own: it is a layout, not an exception.

## 3.3 Halo: Stencils Need Neighbours

Cutting an axis brings a problem. The derivative at a point uses not just that point but its neighbours; a fourth-order centred difference reaches two cells each way. Cut the axis, and a point at the edge of a block needs two cells living on the next process — not local. What do you do?

The answer is the halo, or ghost cells. On each side of its block a process keeps a thin fringe of copies of the neighbour's edge data — two cells wide here — so every local point has the neighbours its stencil needs, right there. Before the operator runs, a halo exchange fills that fringe from the neighbours. And the crucial point: the width is two because the stencil reaches two — set by the **operator**, not the layout. This is the first place where the physics and the layout actually meet.

> **Definition 3.3 (Halo).** Let an operator have stencil reach $w_a$ on axis $a$. On a sharded axis it requires a halo of width $w_a$: each local block $[s,e)$ is extended to $[s-w_a,\,e+w_a)$, the added entries ghosts. At a process boundary the ghosts are filled by exchange; at a domain boundary by a boundary mode (the periodic wrap on $\varphi$). The width $w_a$ is a datum of the operator's support $\sigma$ (Chapter 4), not of the layout. In the code this declaration is a `CommunicationPlan` of `requires_halo(axis, width, boundary)` entries.

There are two kinds of edge: a **process boundary** (filled by exchange) and a **domain boundary** ($\varphi$ wraps; other edges take a boundary condition). An axis not cut has no process boundaries and needs no exchange — the neighbours are already local; the halo exchange is the price of cutting, paid only on the axes you cut.

> **Remark (ghosts are redundant, and lax).** The ghosts are redundant: they are a function of the owned data (with the boundary mode) and carry no new information. So $\mathrm{arrange}_\ell$ with halos is still an isomorphism onto the un-haloed array — the losslessness of §3.1 and the groupoid of §3.2 are undisturbed. And when operators are chained, their halo requirements combine, the width on each axis the maximum (for distinct neighbour sets, the union): $\sigma(g\circ f)\le\sigma(g)\star\sigma(f)$ — the laxness foretold in Chapter 1, made precise in Chapter 4.

## 3.4 The Category Lay

The layout choices are made: which axes to cut (§3.2), how wide the halos (§3.3). Now gather them into one object and name the family. A layout, spelled out, says three things about each axis — how large it is globally, which slice this process owns, how wide its halo — plus the process grid. That is, in the code, a `ShardingLayout`, each axis an `AxisPartition` recording `global_size`, `local_start`, `local_end`, `halo_width`. Two stages must be kept apart: you **request** (`ShardingSpec`: "cut $\varphi$ into 4"), and the system **resolves** (given 16 planes and 4 processes, each owns 4, intervals $[0,4),[4,8),\dots$).

> **Definition 3.4 (The category Lay).** The objects of $\mathbf{Lay}$ are the resolved layouts: each axis an $\mathrm{AxisPartition}(\text{global\_size},\text{local\_start},\text{local\_end},\text{halo\_width})$, with a process grid $(\text{process\_index},\text{process\_count})$. Its morphisms are reshardings $\rho:\Lambda\to\Lambda'$; identity the no-op, composition the concatenation of redistributions; by §3.2 every morphism is invertible, so $\mathbf{Lay}$ is a groupoid. Resolution is
> $$\texttt{resolve\_sharding\_layout}:(\texttt{ShardingSpec},\{N_a\},\texttt{ProcessInfo})\longmapsto\texttt{ShardingLayout}\in\mathbf{Lay}.$$
> `ShardingSpec` is the syntax; the `ShardingLayout` in $\mathbf{Lay}$ is the object.

Why name the family? Because the very point of the book — physics that does not care how it is laid out — is a statement about it: swap one layout for another, and the physics comes out the same.

> **Remark (the runtime contract).** The resolved `ShardingLayout` bound together with its `CommunicationPlan` is the `RuntimeShardContext` — the single object the runtime, the observers, and IO consume. The runtime must receive it before allocation, compilation, stepping, or output (Chapter 9); nothing downstream may reinvent the sharding metadata. One resolved layout runs the length of the run.

With this, the two halves of $\pi_\Lambda$ are in place: the lossy $\mathrm{sample}_g$ fixed by the model and mesh generation, the lossless $\mathrm{arrange}_\ell$ organized by this chapter's groupoid $\mathbf{Lay}$. The left half of the spine — discretization and layout — now stands. The right half is the lowering $\Pi_\Lambda:\mathbf{Phys}\to\mathbf{Exec}$, taking $\Lambda\in\mathbf{Lay}$ as a parameter; Chapter 7's central proposition, that lowering is natural in $\mathbf{Lay}$, is a natural transformation indexed by the groupoid built here. This chapter built that index category; the proposition is left to Chapter 7.
