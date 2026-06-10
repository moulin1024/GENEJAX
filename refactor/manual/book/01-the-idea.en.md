# Chapter 1 · The Central Idea

> This chapter integrates the User and Theory manuals: plain language leads the way, and definitions and theorems crystallize where they should.

When you write a large simulation program, you are really doing two different things at once, and it is worth some trouble to keep them apart. One is physics: how the distribution function changes in time, how particles drift along the field lines, how the electric field answers the shifting of charge. The other is computation: numbers in one block of memory copied into another, one accelerator trading a few layers of boundary data with the next, a single loop broken into thousands of threads. These are two different things; but in the code they sit so close together that, if you are not careful, they get tangled.

And what happens when they get tangled? You end up somewhere like this: one and the same physical operator, because it has to run on the CPU and also on the GPU, has to be split this way and also that way, fused this way and also that way, gets rewritten again and again, until there are a dozen functions that look almost identical. In the physics they are the same thing; they differ only in how they execute. Yet nobody dares merge them into one. This is not a thought experiment — it is how the story keeps ending in this field.

This program decided, from the very start, not to let that happen. Its way of doing so can be squeezed into a single sentence:

> Describe what is true separately from how it is represented; then guarantee that the two agree, up to a truncation error you cannot avoid.

It sounds unremarkable. But the whole of this book, together with the code it describes, is about carrying that sentence through to the end. And what is interesting is that the sentence turns up twice in this program, on two levels — and it is the same idea both times.

A physicist knows the first face. A conventional gyrokinetic code, to make the derivative along the field cheap, deliberately picks coordinates that follow the field lines, so that the "parallel direction" lands exactly on one coordinate axis. This works nicely inside the closed flux surfaces; but the moment you reach the separatrix, the X-point, the scrape-off layer — where the magnetic topology turns a corner — the coordinates go singular and break, and that is exactly where the edge turbulence puts on its liveliest show. This program simply refuses to align: it nails its grid to the toroidal planes of the laboratory frame, and to take the parallel derivative it honestly traces the field lines and interpolates onto neighbouring planes. The price is a heavier parallel direction; the reward is the whole device on one grid that never degenerates. This is what "coordinate independence" means: not to weld one set of coordinates into the physics, but to describe the thing that never depended on coordinates, and give it, separately, an explicit representation.

Now look at the computational side, and you find the very same move. A physical operator says only what it computes and which neighbours' data it needs; it says nothing about how many cards it runs on, how the data are cut, which compilation is used. These execution matters are gathered apart, and meet the operator only at the last moment, when it is "lowered" into runnable code. So the physics need never be rewritten to suit a way of executing, just as it need never be rewritten to suit a system of coordinates. On one side, coordinate independence in the physics; on the other, representation independence in the computation; and beneath them both, a single idea — rather than weld in one privileged choice, describe the thing that does not change, and give it a representation you can spell out.

To turn that idea into something that can bear weight, it needs a language. We use category theory — not to look deep, but because "independence from a choice" is something it captures very nearly alone. We work between three categories. Let us first name the place the state lives and the physics that acts upon it.

> **Definition 1.1 (Phys).** The objects of the category $\mathbf{Phys}$ are state spaces $\mathcal{S}$, taken as function spaces on which one may speak of smoothness and of differential operators. Its morphisms are the operators $[\![\mathsf{op}]\!]:\mathcal{S}\to\mathcal{S}$, with their composition and addition. In $\mathbf{Phys}$ there is no grid resolution, no process count, no shadow of any device.

Once you settle how to discretize — how fine the grid, how it is sliced, how wide the halos, on which devices it sits — the continuous state is sampled into a finite collection of laid-out arrays. The place those arrays live, and the kernels that run upon them, make up the second category.

> **Definition 1.2 (Exec).** Given a discretization $\Lambda$, the objects of $\mathbf{Exec}$ are the finite-dimensional, laid-out array spaces $\mathcal{S}_\Lambda$, and its morphisms are kernels that run on a machine.

The third category is a little unusual: its objects are exactly those choices of discretization $\Lambda$. We make the choice itself an object so that we can speak of changing it — which is just what naturality, later, will need.

> **Definition 1.3 (Lay).** The objects of $\mathbf{Lay}$ are the discretizations $\Lambda$, each collecting the whole of the execution-level decisions: the grid, the sharding, the halo widths, the device topology. Its morphisms are the reshardings $\rho:\Lambda\to\Lambda'$.

What joins the first two categories is a pair of maps.

> **Definition 1.4 (Discretization and lowering).** The discretization is the sampling map $\pi_\Lambda:\mathcal{S}\to\mathcal{S}_\Lambda$; the lowering is the functor
> $$\Pi_\Lambda:\mathbf{Phys}\longrightarrow\mathbf{Exec},\qquad \Pi_\Lambda\big([\![\mathsf{op}]\!]\big)=\mathrm{lower}(\mathsf{op},\Lambda,p).$$
> In the code, `backend.lower` realizes $\Pi_\Lambda$ on morphisms, and the allocation on the `state` side realizes $\pi_\Lambda$.

The chapters to come ask, one at a time, what this pair preserves: whether it respects the composition and addition of operators (Chapter 7, functoriality), whether it gets along with a change of layout (the same chapter, naturality), where it carries the communication an operator brings along (Chapter 4, the support $\sigma$). The proposition the whole book turns on is left to Chapter 7 for its proof, but we can put it plainly here: **lowering is natural in the layout.** To be natural is to say that changing the layout and applying the operator commute — reshard then compute, or compute then reshard, and you land in the same place. And a natural transformation is precisely the name mathematics gives to the thing that stays the same whatever coordinates you happened to pick. Here the two levels become one: the coordinate independence of the physical level effaces a field-aligned choice of coordinates; the representation independence of the computational level effaces a choice of execution layout; the two are one naturality at different levels. Not a figure of speech — one mathematical structure put to genuine use twice.

One thing must finally be said plainly: every equation that crosses $\pi_\Lambda$ is inexact, and the inexactness has two sources. First, the sampling $\pi_\Lambda$ has no true inverse — there is no reconstruction $\iota_\Lambda$ making $\pi_\Lambda\dashv\iota_\Lambda$ a strict adjunction, at most a section in the sense of truncation, $\pi_\Lambda\circ\iota_\Lambda=\mathrm{id}+O(h^k)$; so every equals sign in this book that crosses the discretization hides a $+O(h^k)$, and we do not erase it. Second, the communication requirement $\sigma$ an operator carries satisfies, when operators are chained, an inequality and not an equality — what Chapter 4 calls lax. Neither is a flaw to be hidden; they are the hardest and most valuable places in the design, and the book treats them throughout as proper propositions.

## How to read this book

Plain language carries you up to each definition and each theorem; the definitions and theorems then **crystallize** what you have just grasped into a shape that can bear weight. The two alternate, and neither suffices alone: prose without them is vague, formulas without prose are cold.

Two conventions run throughout. First, wherever it says "doing it this way and doing it that way give the same result" — for instance, "reshard then advance equals advance then reshard" — a test stands behind that sentence, and the statement, with its number and test, is recorded in [the registry of claims](claims.md). Second, wherever it says "up to a truncation error," that error is no vague excuse: its order and origin are accounted for, and it appears only where the sampling ($\mathrm{sample}_g$) is crossed, while a comparison that crosses only a rearrangement is exact. We will not use an equals sign that looks exact to paper over what numerical computation has always really been.
