# Chapter 3 · Discretization and Layout

> Mirror: [Theory §3](../theory/03-discretization-and-layout.en.md)

## 3.1 Discretization: Sampling and Arrangement

The state described in the previous chapter — the distribution function and the fields — is a continuous thing, a function. But a machine cannot hold a function; it can hold only a finite string of numbers. So the first thing any run must do is turn the continuous state into a finite one: write down the values at a finite set of grid points. That act is what we call discretization.

But discretization is not only the matter of "how fine the grid is." When you discretize, you actually make two quite different kinds of decision at once, and it is worth seeing them apart. The first: how many points, and where — how dense the R–Z mesh, how many toroidal planes, how many cells in $v_\parallel$ and in $\mu$. The second: once you have those points, how to spread them over the machines you have — all on one card, or this half here and that half there.

These two decisions differ in a deep way. The first loses information: a continuous function sampled at finitely many points can never be recovered exactly — and that is where the truncation error of Chapter 1 comes from. The second loses nothing: split a string of numbers across two cards and gather it back, and you have exactly the string you began with. One is lossy; the other is mere rearrangement.

We pack both decisions into a single object $\Lambda$, the discretization, and write $\pi_\Lambda$ for the map that carries the continuous state into its discretized, laid-out form.

> **Definition 3.1 (Discretization).** A discretization $\Lambda$ consists of two parts: a grid (how many points are taken on each axis, and where) and a layout (how the sampled array is partitioned and spread across the devices). The map $\pi_\Lambda$ first samples the continuous state onto the grid, then arranges the sampled array across the devices.

The whole bookkeeping of this book hangs on keeping the two halves of $\Lambda$ straight: every truncation error rides on the first half (how fine), and the naturality that makes the physics blind to the layout (Chapter 7) rides on the second (how arranged). Chapter 2's forgetful functor already foretold this — which physical object a stored array represents can be told exactly, because the arrangement is lossless; but the continuous state behind the samples cannot, because the sampling is lossy.

This chapter is the taking-apart of $\Lambda$. §3.2 is the sharding — how an axis is cut across processes. §3.3 is the halo — why a cut axis must still carry a fringe of neighbouring data. §3.4 packs all the layout choices into the category $\mathbf{Lay}$, whose morphisms are the reshardings, and that is the object over which Chapter 7's naturality will range.

## 3.2 Sharding: Cutting Along Axes

To shard is to cut. Take one of the axes — the toroidal planes, say — and hand the first few to one process, the next few to another. That is sharding, and the only real choice it asks is: which axes do you cut, and into how many pieces each.

Every axis carries its own number, `parts`. The toroidal axis into 4, the mesh axis into 8, the rest left whole. And here — this is where Chapter 2's "the axes are independent" pays off — the choice on one axis does not touch the others. You decide each axis's pieces on its own.

Cut an axis of 16 planes into 4 pieces, and each process holds 4 planes instead of 16. Globally there are still 16; each local piece has 4. The logical axes of the state (§2.4) have not changed; what has changed is only how much of each axis a given process physically holds.

The processes themselves form a grid: one process for each combination of pieces. Cut $\varphi$ into 4 and the mesh into 8, and you have $4\times 8 = 32$ processes, each holding one pair — one $\varphi$-slab and one mesh-block. The number of processes is just the product of the per-axis pieces, which is the mirror, on the process side, of Chapter 2's tensor product of axes; the Theory Manual makes the mirroring exact. (One note: the code today cuts only one axis at a time; the multi-axis Cartesian grid is the design intent, not yet filled in. It changes nothing in what follows.)

In the code this is `ShardingSpec`: a list of `AxisShardingSpec(axis, parts, halo_width)`. An axis you do not mention defaults to one piece — not cut, so every process holds the whole axis (replicated).

Now comes the payoff. What is a single-process run? It is the `ShardingSpec` in which every axis has one piece: nothing cut, one process holding everything. It is not a second, simpler code path; it is one point in the same space of layouts — the point where all the piece-counts happen to equal 1. From that point, scattering the data out to more processes, or gathering it back, is only a moving-about and loses nothing (the arrangement is lossless, §3.1). This is why the serial case never needs an architecture of its own: it is a layout, not an exception.

> **Promise (Claim 3.1):** a single-process run is the layout with every partition count equal to 1 — a special case, not a separate architecture.

## 3.3 Halo: Stencils Need Neighbours

Cutting an axis brings a problem with it. The derivative at a point uses not just that point but its neighbours. A fourth-order centred difference reaches two cells to the left and two to the right. Now cut the axis: a point at the edge of one process's block needs two cells that live on the next process. Those cells are not local. What do you do?

The answer is the halo, also called ghost cells. On each side of its block a process keeps a thin fringe of copies of its neighbour's edge data — two cells wide, here — so that every local point has the neighbours its stencil needs, right there in local memory. Before the operator runs, a halo exchange fills that fringe from the neighbouring processes.

The crucial question is: how wide is the fringe? Two cells, because the stencil reaches two cells. The width is set by the **operator**, not by the layout. A fourth-order scheme needs 2; a wider stencil needs more. The layout has no say; it only has to make room. This is the first place where the physics and the layout actually meet: the operator says "on this axis I need a fringe two cells wide," and the layout obliges.

In the code an operator declares this through a `CommunicationPlan` — a set of `requires_halo(axis, width, boundary)` entries. (Chapter 4 will show that this halo requirement is part of what we call the operator's support $\sigma$.) The toroidal phi advection, for instance, declares `requires_halo("phi", 2, ...)`, because its parallel stencil is fourth-order.

There are two kinds of edge, and they must be kept apart. A **process boundary** is filled by exchange — copied from the neighbour. A **domain boundary** — the true edge of the physical domain — is filled differently: $\varphi$ is periodic and wraps around; other edges may impose a boundary condition. The `boundary` in `requires_halo` records which.

> **Remark.** An axis that is not cut (one piece) has no process boundaries on it, and so needs no exchange — the neighbours are already local. The stencil still reaches, but the data is at hand. Halo exchange is the price of cutting, paid only on the axes you cut.

## 3.4 The Category Lay

The layout choices are made: which axes to cut (§3.2), how wide the halos (§3.3). Now gather them into one object, and give the whole family a name.

A layout, spelled out in full, says three things about each axis: how large it is globally, which slice this process owns, and how wide its halo. Add the shape of the process grid. That fully-spelled-out thing is, in the code, a `ShardingLayout`; the `AxisPartition` for each axis records its `global_size`, `local_start`, `local_end`, and `halo_width`.

Two stages must be kept apart. First you **request**: a `ShardingSpec` says "cut $\varphi$ into 4." Then the system **resolves** (`resolve_sharding_layout`): given 16 planes and 4 processes, it works out that each process owns 4, with intervals $[0,4)$, $[4,8)$, and so on. The request is the intent you wrote; the resolved `ShardingLayout` is the layout that has actually taken shape — and the halo each axis reserves must meet what the operator declared in §3.3.

The whole family of layouts is what we call $\mathbf{Lay}$. To move between two layouts is a resharding — a gather or a scatter — and, as we saw, it loses nothing; from any layout you can always reach any other.

Why name the family at all? Because the very point of the book — physics that does not care how it is laid out — is a statement about this family: swap one layout for another, and the physics comes out the same. Before it allocates, compiles, or steps, the runtime hands every part of the program **one** resolved layout (that `ShardingLayout`, bound together with its communication requirements into a runtime context, the `RuntimeShardContext`), so that nothing downstream has to reinvent the sharding metadata. And Chapter 7 will write the promise — change the layout, the physics is unchanged — properly, over this family $\mathbf{Lay}$.

With that, the two halves of $\pi_\Lambda$ are both in place: the lossy $\mathrm{sample}_g$ is fixed by the model and mesh generation, and the lossless $\mathrm{arrange}_\ell$ is organized by $\mathbf{Lay}$. The left half of the spine — discretization and layout — now stands; the right half, the lowering $\Pi_\Lambda$, takes $\mathbf{Lay}$ as its parameter, and that is the work of Chapter 7.
