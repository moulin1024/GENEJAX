# Chapter 1 · The Central Idea

> This chapter integrates the User and Theory manuals: plain language leads the way, and definitions and theorems crystallize where they should.

## 1.1 Two things in one program

When you write a large simulation program, you are really doing two different things at once; and keeping the two apart is exactly what this whole book, and the code it describes, is straining to do from beginning to end. It is worth slowing down at the very start and looking at the two carefully.

The first is **physics**. How the distribution function changes in time; how a charged particle whirls about a field line and then drifts slowly along the field and across it; how the electric field answers the shifting of charge, and how the charge it has shifted then rewrites the field. These things have their own language: derivatives, integrals, conserved quantities, eigenmodes, growth rates. Whether they hold has nothing to do with what machine you compute them on — give the same gyrokinetic equation to pen and paper, to a vector machine of the last century, to a heap of today's GPUs, and it says the same thing.

The second is **computation**. Numbers in one block of memory copied into another; this accelerator and that one trading, along the boundary of the slab each governs, a few thin layers; a loop that ought to run in one breath broken into thousands of threads, each on its little piece, then somehow re-aligned. This too has its own language: sharding, halos, reductions, broadcasts, device meshes, compilation. Whether it works has almost nothing to do with which physics you are solving — the same tricks of sharding and communication carry a plasma, or weather, or fluids, or anything else, just the same.

There is one more asymmetry worth keeping in mind. The language of physics is, over decades and centuries, broadly stable: the Vlasov equation today is the one it was thirty years ago. The language of computation is renewed every few years: today GPUs and JAX, yesterday vector machines and MPI, tomorrow something else again. To weld the stable to the volatile is to make that lifelong-unchanging physics be rewritten with every generation of hardware — the least economical coupling there is. Keep them apart, and the physics can live on, not one line changed, through hardware that turns over and over.

These are two **different** things. The trouble is that, in the code, they sit too close. To compute a parallel derivative you must write down both the physical intent — "differentiate along the field" — and the execution detail — "those neighbouring layers are on another card just now; fetch them first." They appear in the same function, near the same line. Let your guard down, and the two tangle into one and never come apart.

### When they tangle

It is worth making this failure concrete, because it is no thought experiment but the way the story keeps ending in this field.

Suppose you have one physical operator — call it the "static right-hand side" — that eats the distribution function and the fields and returns part of $\partial f/\partial t$. At first it is clean, a single function. Then the requests arrive. It must run on the CPU and also on the GPU; now there are two versions. Then parallelism: cutting along the toroidal angle is one way to slice, cutting along the magnetic moment another; under each slicing the neighbours to fetch and the reductions to do differ, so it forks again. Then performance fusion: merging several small kernels into one big kernel saves a memory round-trip, but where the fusion boundary falls depends on which operators are combined, so it forks once more. Finally diagnostics: sometimes you want to see each term's separate contribution, sometimes only the sum — another set of switches.

Multiply the dimensions together:

```text
operator × solver × sharding × fusion × diagnostics
```

Every cell can become a separately hand-written function.

Watch how one function's signature rots. At first it is clean: `rhs(state) -> dstate` — give me the state, I return its time derivative, the physical intent plain to see. Then "must shard" seeps in, and the signature grows `axis`, `n_shards`, `halo`; "must fuse" adds `fuse_with`, `window`; "must choose a backend" adds `backend`, `mesh`, `pspec`. When the dust settles it has become

```text
rhs(state, axis, n_shards, halo, fuse_with, window, backend, mesh, pspec, diag_level) -> dstate
```

— the physical intent buried under ten execution knobs, **nine of which have nothing to do with physics**. Worse, different combinations of those knobs each need different code paths, so one function splits into a family — back to the product above.

And so your codebase comes to hold a dozen, a few dozen, functions with frightening names — `static_rhs`, `static_rhs_phi_window`, `static_rhs_phi_shard`, `static_rhs_sharded_spmd`, `static_rhs_mu_chunk_sharded_spmd` — that are, in the physics, **the same thing**, differing only in how they execute. Yet nobody dares merge them into one: execution detail has soaked into the physical logic, and there is no clean seam left to split along. Change one piece of physics and you must change it in a dozen places; miss one, and you have a bug that shows itself only under some particular sharding, some particular fusion. Such a codebase becomes, in the end, one nobody can review in full and nobody dares touch.

This program decided, from the very start, not to let that happen. How? The way can be squeezed into a single sentence — unremarkable in itself, yet the whole book is its unfolding.

## 1.2 A single sentence

> Describe what is true separately from how it is represented; then guarantee that the two agree, up to a truncation error you cannot avoid.

Let us weigh the sentence, for every word in it is working.

"**What is true**" — the physics itself: the thing that simply sits there, not depending on how you compute it. The parallel derivative is true, the $E\times B$ drift is true, the charge density is true. They are said in the continuous language, with no grid, no card count.

"**How it is represented**" — every choice you are forced into in order actually to compute it: how fine the grid, how the axes are cut, how wide the halos, on which devices the data sit, which backend compiles it. None of these can be dispensed with — without them nothing runs — but none of them is **physics**. Change the choices, and the physics is unchanged.

"**Separately**" — this is the book's discipline. Not that execution detail is unimportant or unreal, but that, when describing the physics, one never welds execution detail in; it is gathered elsewhere and meets the physics at exactly one explicit moment. That moment we will later call *lowering*.

"**Guarantee that the two agree**" — here is the hard part, and the valuable one. To separate physics from its representation is only half the job; if, once separated, the two drift apart and say different things, the separation is worth nothing. So what the book proves, over and over, are agreements of every kind: reshard-then-compute equals compute-then-reshard; lower each term and add equals lower the whole sum at once; and so on. Behind every such "equals" stands a test (§1.10).

These agreements, looked at closely, come in two grades, to be kept strictly apart later. One is **exact**: only moving data and changing layout between representations, never touching sampling — reshard-then-compute and compute-then-reshard, say, use the same grid, and agree to the bit (at most the last few bits differ, from reordered floating-point). The other carries **truncation**: it crosses the step from continuous to discrete — the discrete scheme against the true solution, say, differs by a $+O(h^k)$. To confuse the two grades is the commonest self-deception in numerical code; this book keeps them clean throughout: the exact ones get an equals sign, the truncated ones honestly carry an $O(h^k)$.

"**Up to a truncation error you cannot avoid**" — this last half is honesty. Physics is continuous, the machine discrete; the moment you sample something continuous onto a finite grid you lose information, and that loss is not a bug but the nature of discretization. So every equals sign in this book that crosses sampling does not pretend to be exact, but honestly carries a $+O(h^k)$. We will not use a clean-looking equals sign to paper over what numerical computation has always really been.

Take one concrete instance and let it play out every word at once. The charge density $\rho(x)=\sum_s q_s\int f_s\,\mathrm{d}v$ — integrate each species' distribution out over velocity and sum, weighted by charge. This is "**what is true**": a continuous expression with no grid and no card count, just how charge is distributed in space. And "**how it is represented**" admits a thousand forms: how many quadrature points the velocity integral uses, whether the velocity axis is sharded (if so, a cross-shard reduction is needed), on which device the sum is done, whether intermediates are single or double precision. Change the representation, and $\rho$ the physical quantity does not change — that is what we must "guarantee agrees"; between representations that differ only by a rearrangement (moving data) the result is exact, and across the sampling of the quadrature it differs by a $+O(h^k)$. A humble charge density has acted out every word of the sentence.

It still sounds abstract. But the interesting thing is that this sentence turns up **twice** in this program, on two wholly different levels — and both times it is the same idea. Once for the physicist, once for the writer of parallel code. We take them one face at a time.

## 1.3 The first face: the physics commits to no coordinates

The physicist knows the first face, though perhaps not in these words. To see it, we must first glance at what the magnetic field of a tokamak looks like, and at how people have long dealt with it.

### The geometry of the field

A tokamak is a toroidal vessel. Its magnetic field has two strands: one along the toroidal direction (around the large ring), strong, falling off roughly with distance from the central axis; the other along the poloidal direction (around the small cross-section), much weaker, produced by the plasma's own current. The two together make the field lines run not straight but helically, wound on nested toroidal surfaces — the **flux surfaces** — on each of which the field lines wander around and around yet (ideally) never leave for another surface.

A word more on this winding, for it will be needed everywhere later. The number of times a field line goes around the small cross-section (poloidally) in the time it goes once around the large ring (toroidally) is called the **safety factor** $q$ — generally not an integer, so a field line winds round and round, usually never closing, but **densely filling** the flux surface it lives on. Different surfaces have different $q$, so the pitch of the field line changes from surface to surface. For just this reason, no one fixed coordinate system can follow the field lines on all surfaces without coming to grief — a fact Chapter 5 will repay.

This geometric fact is, for numerical simulation, an enormous temptation, because of the shape of the turbulence. The microturbulence that matters in a tokamak is **long** along the field and **short** across it — it stretches out along the field lines and varies finely perpendicular to them. That is, $k_\parallel\ll k_\perp$. Which means: along the field, very few grid points suffice; across it, you need fine resolution.

Why does the turbulence take just this shape? Because along the field, particles run fast and information travels fast, and any inhomogeneity along the field is rapidly smoothed, so structure stretches out and grows smooth in that direction; across the field, particles only inch along on those slow drifts ($E\times B$, gradient drift), structure has no time to smooth, and so it is fine and steep. In a word: the parallel direction is "soft," the perpendicular "hard." This unevenly soft-and-hard shape is the whole origin of the temptation that follows.

### Field-aligned coordinates, and their cost

Hence an idea almost irresistibly natural: **pick coordinates that follow the field lines**, so that the "parallel direction" lands exactly on one coordinate axis. Then the derivative along the field becomes a derivative along an axis, computable with coarse spacing and few points — extremely cheap. For decades a great many gyrokinetic codes did just this — flux-tube, ballooning, all manner of field-aligned coordinates.

Inside the closed flux surfaces this works nicely. But the moment you want to reach the **edge** of the device, trouble comes. At the edge are several places where the magnetic topology turns a corner:

- the **separatrix**: the last still-closed flux surface; past it the field lines no longer wind back but strike the wall;
- the **X-point**: the point where the poloidal field is exactly zero, where the separatrix crosses itself in an "X";
- the **scrape-off layer** (SOL): the region of open field lines beyond the separatrix.

Field-aligned coordinates **go singular** in these places. The reason is not hard to see: such coordinates number space by the field lines, but at the X-point the poloidal field is zero, the field lines have no well-defined direction there, and the numbering breaks — the coordinate Jacobian blows up, the grid crushes together or tears apart. And it is exactly here — the separatrix, the X-point, the SOL — that the liveliest stage of edge turbulence stands: the pedestal, SOL transport, blobs. What you want to compute is precisely what your coordinates cannot.

See the X-point singularity more concretely. Field-aligned coordinates want "distance along the field line" and "which field line" for their axes. On closed surfaces this is fine: field lines are evenly spaced, the coordinate cells of comparable size. But the nearer the X-point, the weaker the poloidal field, and the **slower and more crowded** the field lines crawl there; at the X-point itself the poloidal field is zero, the field lines halt and bifurcate. So a coordinate cell measured out by field lines is, near the X-point, stretched infinitely long and squashed infinitely flat — that is the geometric meaning of the diverging Jacobian. You want to refine resolution to resolve the turbulence there, and the coordinates self-destruct at the very same place; two demands collide in a deadlock. FCI's **decoupling** of grid from field is exactly what unties it: the R-Z grid is as regular near the X-point as in the core, and the only thing left singular is the one operation "differentiate along the field" — and that operation is lifted out and handled by field-line tracing (next subsection), no longer dragging the whole grid down with it.

### FCI: describe the coordinate-free thing, then represent it separately

This program simply **refuses to align**. Its way is called FCI (flux-coordinate-independent):

Nail the grid to the laboratory frame. Concretely, take a number of **poloidal planes** along the toroidal direction (R-Z planes at fixed toroidal angle $\varphi$); on each plane there is an ordinary R-Z grid, with nothing whatever to do with what the field looks like. This grid never goes singular, because it knows nothing of the field — the X-point, the separatrix, are to it just ordinary points on a plane. The whole device, from core to scrape-off layer, sits on one non-degenerate grid.

There is a price, of course: the parallel derivative is no longer the cheap "differentiate along an axis." To compute the derivative along the field on a fixed R-Z-$\varphi$ grid, you must **honestly trace the field line**: starting from a grid point on one plane, follow the line to a neighbouring plane and see where it lands — generally not on a grid node — and so **interpolate** the value there. Gather such interpolated values from a few neighbouring planes along the line, take a finite difference, and you have the parallel derivative. This needs a precomputed "field-line map" and an interpolation at each differentiation (that is, fetching neighbour data). Chapter 5 spells this out in full, including where its $+O(h^k)$ comes from.

Note the **structure** here, for it is exactly the sentence that titles this section: we have not welded any one set of coordinates into the physics. The parallel derivative $b\cdot\nabla$ is a coordinate-free thing — it is just "how fast it varies along the field," not depending on which coordinates you describe it in. What FCI does is first to admit this coordinate-free object, and then separately give it an explicit representation (R-Z-$\varphi$ grid + field-line map + interpolation). **Coordinate independence** does not mean there are no coordinates, but: do not make any privileged coordinate part of the physics; describe the thing that does not depend on coordinates, and say the representation as a separate matter.

### Walking through field-line tracing

"Honestly trace the field line" is too compressed; it is worth walking through, because it brings everything abstract said so far — coordinate independence, separate representation, where the $+O(h^k)$ comes from — down to a procedure you can carry out by hand.

Suppose you stand at a grid point $(R,Z)$ on the $k$-th poloidal plane, at toroidal angle $\varphi_k$. You want to know how fast $f$ varies along the field at this point. The field direction $b(x)=B(x)/|B(x)|$ is known at every point (given by the equilibrium field). So the field line satisfies an ODE $\mathrm{d}x/\mathrm{d}s=b(x)$: starting from $(R,Z,\varphi_k)$, integrate along $b$ to the next plane $\varphi_{k+1}=\varphi_k+\Delta\varphi$. You land on that plane at some point $(R',Z')$ — which **almost certainly does not** fall on a grid node, the pitch of the field line having no understanding with your grid.

Since it lands between nodes, the value of $f$ there must be **interpolated**: take the few nodes around $(R',Z')$ and weight-sum them by nearness to the landing point. Record those weights and node indices, and you have a sparse "fetch table" (in the code, a set of CSR-form indices and weights). Trace likewise one plane back, one or two forward, gather five sampling points along the field line, take a five-point finite difference — fourth order — and you have the parallel derivative $b\cdot\nabla f$.

Looking back, every abstract sentence has been redeemed. **Coordinate independence**: throughout, the grid stays that field-oblivious R-Z-$\varphi$ grid; X-point or separatrix, the tracing walks on undisturbed. **Separate representation**: the coordinate-free object that is the parallel operator has been represented by the concrete apparatus "field-line map + interpolation + five-point difference." **Where the $+O(h^k)$ comes from**: from that interpolation — you approximate the true value at the landing point with finitely many nodes, the error shrinking as $O(h^k)$ as the grid refines; this is exactly the ineradicable truncation, at the crossing of sampling, that Chapter 1 keeps invoking. **The communication requirement $\sigma$**: tracing fetches data on neighbouring $\varphi$ across planes (a halo in $\varphi$), interpolation fetches data on neighbouring nodes of this plane (a gather in mesh) — the first concrete instance of the communication requirements the parallel operator carries, detailed in Chapters 4 and 5.

### Aside: why five dimensions

We have spoken throughout of "the distribution function"; here is a word on why it lives in five dimensions, for this is the very spirit — describe the real thing, efface the needless detail — appearing once more inside the physics.

Unsimplified, the distribution function lives in six-dimensional phase space: three of position, three of velocity. Six is heavy. But the strong field grants one beautiful simplification. In a strong field a charged particle does not fly freely; it whirls rapidly about a field line, tracing a tight spiral. The whirling is fast; what is slow, and what matters, is how the centre of the spiral — the **guiding centre** — drifts along the field and across it. Gyrokinetics **averages the fast whirling away**, replacing the rapidly spinning point with a slowly drifting charged ring. Six dimensions collapse to five: the three of position remain, and of velocity only two — the speed along the field $v_\parallel$, and the magnetic moment $\mu$ (proportional to the perpendicular energy of the whirling and, in this approximation, a conserved adiabatic invariant). The gyrophase — where on the ring the particle is at this instant — is averaged out and appears among the arguments of $f$ no more.

The "fast" and "slow" here have orders of magnitude, and it is they that make the averaging legitimate. In a strong field (several Tesla) an ion's gyrofrequency $\Omega=qB/m$ runs to about $10^8$ turns per second; the turbulence we care about is no more than $10^4$–$10^5$ per second. Three or four orders apart — the gyration is fast like a blur, the turbulence evolving slowly on top of that blur. And in length: an ion's gyroradius is a mere millimetre, the device several metres; their ratio $\rho/L\sim10^{-3}$ is exactly the small parameter on which gyrokinetics is built. Average away gyromotion finer than one part in $10^3$, and the information lost is negligible, while what you gain is six dimensions down to five — a very good bargain.

What does the guiding centre do, once the gyration is averaged away? It has two kinds of motion, used over and over later. **Along the field**, it streams almost freely (parallel streaming $v_\parallel\,b\cdot\nabla$), accelerated only by the parallel electric field and slowed by the mirror force — exactly what that coordinate-free parallel operator must capture. **Across the field**, it inches along on a few slow drifts: the $E\times B$ drift (perpendicular electric field crossed with the magnetic field, all particles at one speed in one direction, the workhorse of turbulent transport), the gradient and curvature drifts (varying with particle energy and charge, the free energy of instabilities). The whole drama of gyrokinetics plays out between "fast parallel streaming" and "creeping perpendicular drift," fast against slow; and their ratio returns us to that same $\rho/L$. Chapter 2 lists these moving terms one by one, and Chapter 5 takes on the hardest — the $b\cdot\nabla$ inside the parallel streaming.

This reduction gives gyrokinetics its name and its means of going on. Chapter 2 makes the structure of these five dimensions precise.

## 1.4 The second face: the computation commits to no representation

Now change spectacles and look at the computational side. You will find the very same move.

### The reality of parallelism

A production-scale run carries data of frightening size: a five-dimensional distribution function, times several species, simply will not fit in one card's memory. So it must be **sharded** — some axes cut into segments, each device minding only its own.

Weigh how large. Take 32 toroidal planes, a poloidal mesh of about $10^5$ points, 64 parallel velocities, 16 magnetic moments, two species; one double-precision distribution function is $32\times10^5\times64\times16\times2\times8$ bytes, about 5 TB — while a top-end GPU has but tens of GB. Two orders apart, so "will not fit" is no exaggeration but a hard fact. There is only one way out: spread the 5 TB over hundreds or thousands of cards, each holding only its small block. These cards form, logically, a **device mesh**; which physical axis is cut onto which dimension of the device mesh is just what "layout" decides.

There is one more thing beginners are tripped by: these hundreds or thousands of processes run **the same program** (SPMD, single program multiple data). Not one master process commanding and many minions labouring, but every process executing the same code, differing only in "who am I" (rank) and which slice of data it holds. So the code cannot say "gather all the data to one place and compute" — no one place can hold it; it can only say "what I do to my slice, and which slices of others I go and fetch." This forces exactly the discipline from before: the operator states needs, the layout states topology. SPMD is no extra burden; it is the most natural running form of "layout independence."

Once you cut, new trouble arrives:

- computing a parallel derivative (or any finite difference) needs neighbour data; but at a shard boundary those few layers lie on **another device**. So you must **exchange halos**: neighbouring devices send each other the thin boundary layers.
- computing a **moment** like the charge density means summing the distribution out along velocity; but if the velocity axis is cut across several devices, the sum must be done across devices — a **reduction**.
- the field solver sometimes needs to see the whole global field, which is scattered across devices; so you must **gather**, assembling the pieces into one global array.

### A picture of halo exchange

"Exchange halos" sounds abstract; a small picture makes it plain. Take a periodic one-dimensional array, eight cells, numbered 0 to 7; the operator is a width-1 difference, computing cell $i$ from cells $i-1$ and $i+1$. On one machine, all eight are at hand, no trouble. Now cut it into two: rank 0 takes 0–3, rank 1 takes 4–7.

```text
        rank 0            rank 1
   [ 0  1  2  3 ]   [ 4  5  6  7 ]
```

Rank 0 must compute cell 3, which needs cell 4 — but cell 4 is in rank 1's hands. Rank 0 must compute cell 0, which, being periodic, needs cell 7 — also in rank 1's hands. So each piece keeps a "ghost" cell (halo) at each end, filled by the neighbour sending its boundary values:

```text
   [ ·7·  0  1  2  3  ·4· ]   [ ·3·  4  5  6  7  ·0· ]
       ↑___from rank1___↑          ↑___from rank0___↑
```

The `·7·`, `·4·` are the halos, their width set by the operator's difference width (here 1). Before each step, neighbouring ranks send each other their boundary cells and receive the other's — that is halo exchange. The operator need only declare "I want a width-1 halo on this axis" (part of its $\sigma$); **who is whose neighbour, and how values are sent**, is the layout's business, resolved at lowering. Note: the FCI parallel operator of the edge turbulence wants, along $\varphi$, just such a halo — only what is sent is a whole poloidal plane, not a single cell.

And moments? Computing the charge density means summing the distribution out along velocity. If the velocity axis is not cut, a local sum and you are done; if it is cut across several pieces, each first sums a partial sum, then the partial sums are added across pieces into the global value — a **reduction** (all-reduce). Gather and broadcast likewise: the operator declares the need, the layout furnishes the topology, lowering joins the two.

Gather the communication up, and there are really only four primitives, whose names recur later:

- **halo**: ask a neighbouring shard for the boundary layers (differences, parallel tracing want it);
- **reduction**: combine partial results scattered across shards into one (moments, norms want it);
- **gather**: assemble the shards' data into a global array (the field solver, when it must see the global field, wants it);
- **broadcast**: send a global quantity back to the shards (distributing the solved field back to each shard's particles wants it).

The support $\sigma$ an operator carries is no more than a list — "which halos, which reductions, which gathers I want"; it never names which device, which rank — that is the layout's. Chapter 4 makes the algebra of this list (how to combine, how to deduplicate) into a join-semilattice.

### The same trap, the same way out

The function-family explosion of §1.1 happens on this face. If you let a physical operator worry about "how many cards I run on, how the data are cut, where the neighbours are, which fusion to use," it will fork without end along sharding × fusion × backend.

The way out is exactly FCI's. A physical operator says only two things: **what it computes**, and **which neighbours' data it needs** (the latter Chapter 4 writes formally as the operator's *support* $\sigma$ — a set of communication requirements: which axis needs a halo, which a reduction, which a gather). It says **nothing** about how many cards it runs on, how the data are cut, which compilation. Those execution matters are gathered apart, into a thing called the *layout*; operator and layout meet only at the last moment — when the two are lowered together into runnable code.

So the physics need never be rewritten to suit a way of executing, just as it need never be rewritten to suit a coordinate system. The backend-specific things (JAX compilation, device mesh, partition spec) are confined to one dedicated corner (later, the `backend` lowering layer), and the physics side knows nothing of them.

## 1.5 One idea, used twice

Set the two faces side by side:

- In the physics, do not weld a field-aligned coordinate system into the physics; describe the coordinate-free parallel operator and give it, separately, an R-Z-$\varphi$ representation.
- In the computation, do not weld a sharding/backend into the operator; describe the execution-free physical intent and give it, separately, a layout representation.

Laid out in a table, the correspondence is plain at a glance:

| | The physical face (FCI) | The computational face (lowering) |
|---|---|---|
| The invariant thing | the parallel operator $b\cdot\nabla$ | the physical operator $[\![\mathsf{op}]\!]$ |
| The effaced choice | the coordinate system (field-aligned or not) | the layout (how cut, how many cards, which backend) |
| The separate representation | R-Z-$\varphi$ grid + field-line map | sharding + halo schedule + compilation |
| The moment they meet | tracing + interpolation when taking the parallel derivative | lowering $\Pi_\Lambda$ |
| The invariance owed | change coordinates, physics unchanged | change layout, physics unchanged |
| The honest error | the $+O(h^k)$ of interpolation | the $O(\varepsilon_{\text{machine}})$ of rearrangement |

One effaces a **choice of coordinates**, the other a **choice of execution layout**. Beneath them is one idea: **rather than weld in one privileged choice, describe the thing that does not change under the choice, and give it a representation you can spell out.** This is not a figure of speech that they "resemble" one another; we will see that they are **one mathematical structure** put to genuine use twice. To make that sentence into something that can bear weight, something provable, we need a language.

## 1.6 A language for the idea: three categories

We use category theory. Not to look deep, but because "independence from a choice" is something it captures very nearly alone — the word, shortly, will be *naturality*. Before using it, let us lay out its plainest tools, lest it intimidate.

A **category** is no more than a collection of **objects**, together with a collection of **morphisms** (arrows) between objects, which compose head to tail, and where every object has an identity arrow that does nothing. That is all. A "group" is a special case of a category; "all sets and functions" form one too. It is useful because it forces you to speak only of objects and the relations between them, and not to pry into what an object is made of inside — exactly the restraint we want.

Composition and identity, those dull-looking tools, are in fact the book's lever. **Composition** lets you take a big operator apart into a chaining of small ones: a whole step of advancement is "compute the right-hand side" composed with "update the state"; and the right-hand side itself is the **sum** of the static streaming, collisions, and induction (addition too is a way of making big from small). **Identity** gives "do nothing" a formal name, so that "do nothing, then do $f$, equals do $f$" can be stated precisely and held as a property to preserve. Chapter 7's proof that lowering is a functor turns, at its core, on showing it respects these two — respects composition (a chain of stages lowered = each stage lowered then chained) and respects addition (the whole right-hand side lowered = each term lowered then added). Functoriality is no abstract fancy; it is the mathematical shell of the practical promise of "assembly freedom."

A **functor** is a map from category to category that sends objects to objects and arrows to arrows and **respects composition** (first $f$ then $g$ is sent to first $F(f)$ then $F(g)$). A functor is a "structure-preserving translation."

Here is an example a physicist knows. Given a finite-dimensional vector space $V$, take its dual $V^*$ (all linear functionals on $V$) — "take the dual" is a functor, sending spaces to spaces and linear maps to dual maps. Take it again, and get the double dual $V^{**}$. These two functors, $V\mapsto V^*$ and $V\mapsto V^{**}$, will be summoned again in §1.8: they demonstrate exactly the difference between "natural" and "unnatural," and that is the word we want.

You may grumble: is category theory really needed for this much? A fair doubt. The answer: what we want is not some grand theorem of category theory, but one of its **words** — natural. In ordinary language, "this construction does not depend on your choice" is said vaguely, and slides easily into chatter like "looks symmetric," "feels natural"; category theory nails "independent of a choice" into a concept with a definition, provable and falsifiable. That nail is exactly what we want. As for the scaffolding of categories and functors, it is only the minimum needed to drive that nail in, and not a jot more.

We work between three categories. First name the place the state lives and the physics that acts upon it.

> **Definition 1.1 (Phys).** The objects of the category $\mathbf{Phys}$ are state spaces $\mathcal{S}$, taken as function spaces on which one may speak of smoothness and of differential operators. Its morphisms are the operators $[\![\mathsf{op}]\!]:\mathcal{S}\to\mathcal{S}$, with their composition and addition. In $\mathbf{Phys}$ there is no grid resolution, no process count, no shadow of any device.

Read the last sentence twice, for it is the book's foundation. In $\mathbf{Phys}$ there is **deliberately** no execution information at all. A $\mathbf{Phys}$ object is "the continuous space in which the distribution function and the fields live, on some magnetic configuration, some velocity grid, some species"; a $\mathbf{Phys}$ morphism is an operator — parallel streaming, collisions, induction — carrying one point of that space to another. It knows the physical structure; it does not know the device.

Once you settle how to discretize — how fine the grid, how it is sliced, how wide the halos, on which devices it sits — the continuous state is sampled into a finite collection of laid-out arrays. The place those arrays live, and the kernels that run upon them, make up the second category.

> **Definition 1.2 (Exec).** Given a discretization $\Lambda$, the objects of $\mathbf{Exec}$ are the finite-dimensional, laid-out array spaces $\mathcal{S}_\Lambda$, and its morphisms are kernels that run on a machine.

$\mathbf{Exec}$ is the side of "what actually happens on the machine": objects are arrays really sitting in memory, carrying their sharding information; morphisms are kernels that compile and run on devices. $\mathbf{Phys}$ speaks of "the parallel-derivative operator"; $\mathbf{Exec}$ speaks of "the JAX code that, on this grid cut into four pieces, with this halo exchange, realizes that parallel derivative."

The third category is a little unusual, and at first glance odd: its objects are exactly those choices of discretization $\Lambda$ **themselves**.

> **Definition 1.3 (Lay).** The objects of $\mathbf{Lay}$ are the discretizations $\Lambda$, each collecting the whole of the execution-level decisions: the grid, the sharding, the halo widths, the device topology. Its morphisms are the reshardings $\rho:\Lambda\to\Lambda'$.

Why raise "the choice" itself to an object? Because what we want to speak of is precisely **changing the choice**. Make $\Lambda$ an object, make "going from one layout to another" a morphism ($\rho:\Lambda\to\Lambda'$, say cutting some axis from 2 pieces to 4), and we have a stage on which to speak of "how layouts transform into one another." That stage is exactly where the central proposition of §1.8 — naturality — must stand. Without it, the sentence "change the layout, the physics is unchanged" has nowhere to live.

What does a morphism of $\mathbf{Lay}$ look like? Take the plainest: you have a layout $\Lambda$ that cuts the toroidal axis into 2 pieces, and a layout $\Lambda'$ that cuts it into 4; the reshard that "halves each piece again and redeals the data to 4 cards" is a morphism $\rho:\Lambda\to\Lambda'$. It computes no physics, only moves data; and it is **invertible** (4 pieces can be merged back to 2), so $\mathbf{Lay}$ is in fact a groupoid — a point Chapter 3 will use. A single machine is just one special case: the layout that cuts every axis into 1 piece. So "single machine" and "thousand cards" are not two architectures, but two objects of $\mathbf{Lay}$ joined by a $\rho$ — which is why this program, from day one, treats "serial" not as a separate setup but as the trivial case of a layout.

These three categories are no idle mathematical decoration; they correspond one to one with the layering of the code.

> **Remark (in code).** These three categories correspond to the code layering: the $\mathbf{Phys}$ side is the backend-neutral `model` / `operators` (physics data and operators, with no resolution, process count, or device), the $\mathbf{Exec}$ side is `backend` / `runtime` (executable arrays and kernels), and the $\mathbf{Lay}$ side is `sharding` (global axes, local shards, halo widths, device topology, reshardings). A guard rail holds this separation structurally: physics-operator modules must not import `cli`, `runtime` (observers), or `backend` execution details; backend-specific things (JAX compilation, device mesh, partition spec) may live only in the `backend` lowering layer. In other words, $\mathbf{Phys}$ and $\mathbf{Lay}$ genuinely do not know of each other in the code either, until lowering draws them together.

## 1.7 Joining the two ends: sampling and lowering

The three categories in place, we now join them. What joins $\mathbf{Phys}$ to $\mathbf{Exec}$ is a pair of maps: one carries objects, one carries morphisms.

> **Definition 1.4 (Discretization and lowering).** The discretization is the sampling map $\pi_\Lambda:\mathcal{S}\to\mathcal{S}_\Lambda$; the lowering is the functor
> $$\Pi_\Lambda:\mathbf{Phys}\longrightarrow\mathbf{Exec},\qquad \Pi_\Lambda\big([\![\mathsf{op}]\!]\big)=\mathrm{lower}(\mathsf{op},\Lambda,p).$$
> In the code, `backend.lower` realizes $\Pi_\Lambda$ on morphisms, and the allocation on the `state` side realizes $\pi_\Lambda$.

Two maps, with clear duties. $\pi_\Lambda$ minds the **objects**: it samples the continuous state $\mathcal{S}$, according to layout $\Lambda$, into laid-out finite arrays $\mathcal{S}_\Lambda$ — bringing continuous truth down onto a definite grid and sharding. $\Pi_\Lambda$ minds the **morphisms**: it lowers a physical operator, together with layout $\Lambda$ and a policy $p$ (which backend, what capabilities it has), into a kernel that runs on $\mathcal{S}_\Lambda$. In $p$ live exactly those backend-specific things from the end of §1.4.

Why two maps and not one? Because objects and morphisms are two kinds of thing, to be carried separately. Data (the state) is an object; you **sample** it onto the grid. An algorithm (the operator) is a morphism; you **lower** it into a kernel. For a program to run, both must cross the bridge: without $\pi_\Lambda$ you have no array to feed; without $\Pi_\Lambda$ you have no kernel to run. And the policy $p$ is listed separately because it is precisely the knob for "should this lowering be trusted" — which backend, whether it supports some collective, whether to fuse; making it explicit rather than hiding it inside the operator is just the discipline of §1.1 brought down onto this pair of maps.

This pair is the operator-form of §1.2's "describe separately, then agree": the $\mathbf{Phys}$ side says "what is true," the $\mathbf{Exec}$ side says "how it is represented," and $\pi_\Lambda$ and $\Pi_\Lambda$ are the bridge carrying the former to the latter.

In the code, this pair unrolls into a run pipeline:

```text
CaseSpec → StaticModel → State → Runtime → RuntimeEvent → Observer
```

From the input intent (`CaseSpec`) is built the time-invariant model (`StaticModel`, which fixes the $\mathbf{Phys}$ object the state inhabits); the state is allocated (`State`, where $\pi_\Lambda$ lands); the runtime (`Runtime`) resolves the layout, lowers the operators (where $\Pi_\Lambda$ lands), and advances the state, emitting a stream of runtime events (`RuntimeEvent`) to observers (`Observer`). Production, profiling, and memory measurement share **this one** path, differing only in which observer is attached — the subject of Chapter 9; here we only note its shape.

Why hold so fast to "one path"? Because every parallel execution flow you add is one more place that can quietly drift from the others. If profiling runs one piece of code and production another, the performance you measure need not be production's real performance; if memory measurement carries its own simplified advance, the memory it reports need not be the memory of a real run. Making them all just "the same `run_steps` with a different observer attached" is what guarantees **you measure what you run**. This is the discipline of §1.1 — "don't let one thing split into a family" — incarnated at the runtime layer; only this time the temptation to split comes from execution mode (production/profiling/memory), not from sharding or backend.

Look at this pipeline node by node: `CaseSpec` knows only input files and intent, touches no physics; `StaticModel` sets the inputs into a time-invariant model (it fixes the $\mathbf{Phys}$ object, yet solves no equation and chooses no backend); `State` is a point moving, one after another, on that object (where $\pi_\Lambda$ lands); `Runtime` resolves the layout, lowers the operators (where $\Pi_\Lambda$ lands), and drives the timestep; each step emits a `RuntimeEvent`, taken up by an `Observer`. Note how strictly the duties divide: the one knowing inputs touches no physics, the one fixing the model solves no equation, the one advancing writes no file, the one watching events does not turn back to change the computation. This chain of divisions is the layering of §1.6 (with its import guard rail) unrolled along the time axis — Chapters 8 and 9 detail it node by node.

The chapters to come ask, one at a time, **what this pair preserves**: whether it respects the composition and addition of operators (Chapter 7, functoriality); whether it gets along with a change of layout (the same chapter, naturality); where it carries the communication requirement $\sigma$ an operator brings along (Chapter 4). These "what it preserves" questions, taken together, are the whole content of §1.2's "agree."

## 1.8 The central proposition: lowering is natural in the layout

The proposition the whole book turns on is left to Chapter 7 for its proof. But here, while the three categories are still fresh, it is worth putting it plainly — and worth making clear *why* it has the flavour it has.

First say it in plain words. Take a **reshard** — a change from one layout to another, say cutting some axis across more processes (this is just a morphism $\rho$ in $\mathbf{Lay}$). Then:

> "reshard, then take a step" and "take a step, then reshard" land in the **same place**.

Drawn as a diagram, it is clearer. Going across is "compute a step" (the lowered operator acting); going down is "change the layout" ($\rho$ moving data):

$$
\begin{array}{ccc}
\mathcal{S}_\Lambda & \xrightarrow{\ \Pi_\Lambda(\mathsf{op})\ } & \mathcal{S}_\Lambda\\[2pt]
{\scriptstyle R_\rho}\big\downarrow & & \big\downarrow{\scriptstyle R_\rho}\\[2pt]
\mathcal{S}_{\Lambda'} & \xrightarrow{\ \Pi_{\Lambda'}(\mathsf{op})\ } & \mathcal{S}_{\Lambda'}
\end{array}
$$

First read the four edges of this diagram each on its own. The top left is the state space $\mathcal{S}_\Lambda$ under layout $\Lambda$; the top horizontal arrow $\Pi_\Lambda(\mathsf{op})$ is "take a step on $\Lambda$" (the lowered operator acting). The left vertical arrow $R_\rho$ is "change the layout" — redealing the data from $\Lambda$ into $\Lambda'$; the right vertical arrow is likewise a change of layout; and the bottom horizontal arrow is "take a step on the new layout $\Lambda'$."

The proposition says this diagram **commutes** — starting from the top left, across-then-down and down-then-across arrive at the same place. When a family of morphisms (here $\Pi_\Lambda(\mathsf{op})$, one on each layout) commutes like this with the "object-changing map" ($R_\rho$) everywhere, mathematics gives it a proper name: a **natural transformation**. So the proposition, in one line:

> $\Pi_{(-)}(\mathsf{op})$ is a natural transformation in the layout — **lowering is natural in $\mathbf{Lay}$**.

Why is this exactly what we want? Because "natural" is precisely the name mathematics gives to **the thing that does not change whatever representation you happened to pick**. A construction that involves a choice yet does not depend on it is called "canonical" or "natural"; and the commuting square of a natural transformation is the precise form of that sentence. So "lowering is natural in the layout," in plain words, is the redemption of §1.2's promise on the computational face: change the layout, the physics is unchanged. You may debug on **one** process and trust the answer on **a thousand**, because the two compute the same thing, only in different representations.

The practical value of this invariance can hardly be overstated. Parallel bugs are notoriously hard to catch: they often show themselves only under some process count, some sharding, some reduction order, while in the small configuration you most often develop in they sit harmlessly — so it passes on one machine and breaks on a thousand cards, and the scene of the break is one you can hardly single-step. Layout independence turns this whole thing around: since reshard-then-compute equals compute-then-reshard, what one machine computes is what a thousand cards ought to compute (at most a few last bits apart). So you may, on one card and a small problem, tune the physics to bit-for-bit correctness, then spread it with confidence onto a thousand cards for a large problem — and that confidence is no luck, but the theorem of §1.8 backed by the bit-for-bit comparison test of Chapter 10 (`test_sharding_*`).

> **Remark (natural = independent of a choice of basis).** The weight of the word is best taken with §1.6's pair of functors. A finite-dimensional space $V$ and its dual $V^*$ have the same dimension, so an isomorphism $V\cong V^*$ **exists**; but to write one down you **must first pick a basis** (or an inner product) — change the basis, and the isomorphism changes. Such an isomorphism, the kind you must pick something to have, mathematics calls **unnatural**. Conversely, the map from $V$ to its double dual $V^{**}$ ($v\mapsto$ "evaluate at $v$") **picks nothing**, holds for all $V$ at once, and is compatible with all linear maps — it is **natural**. So "natural," precisely, means "not depending on the choice one could otherwise make freely." Now replace "choice of basis" with "choice of layout": lowering is natural in the layout means the lowered operator does not depend on which axis you happened to cut into how many pieces — the same meaning, the same mathematics, as $V^{**}$ not depending on a basis.

And this is the precise version of §1.5's "one idea used twice." The coordinate independence of the physical face (FCI) is the same naturality used inside $\mathbf{Phys}$ — the parallel operator is natural in the choice of coordinates; the representation independence of the computational face is the same naturality used between $\mathbf{Phys}$ and $\mathbf{Lay}$ — lowering is natural in the choice of layout. Two coordinate-independences, one mathematical structure on two levels. Chapter 5 proves the first half, Chapter 7 the second.

It is worth pausing to feel the weight of this. We did not "invent" two independent independences and then happen to notice they resemble each other; rather, **one and the same** categorical fact — that some construction is natural in some choice — is put on two different stages and used twice. The physicist who insists on coordinate independence to handle the X-point, and the system designer who insists on layout independence to handle a thousand cards, are working the same piece of mathematics. This too explains why the book must use category theory: in another language you could at most say the two things "are both elegant"; only in category theory is "they are the same natural transformation" a precise statement that can be proved, and falsified, rather than an aesthetic sigh.

### A worked numeric example

Put numbers on that diagram, and the doubt disperses. Use again the eight-cell periodic array of §1.4, with initial value

```text
y = [2, 0, 0, 0, 0, 0, 0, 0]
```

Take the operator to be a simple shift-average: $(\mathsf{op}\,y)_i=\tfrac12(y_{i-1}+y_{i+1})$ (periodic boundary). Layout $\Lambda$ is single-machine (all eight in one place), layout $\Lambda'$ is two pieces (0–3 and 4–7), and $\rho:\Lambda\to\Lambda'$ is the reshard that cuts it apart.

**Compute then reshard** (across-then-down). One step on $\Lambda$:

```text
op(y) = [0, 1, 0, 0, 0, 0, 0, 1]
```

(cell 1 gets $\tfrac12(2+0)=1$; cell 7, being periodic, gets $\tfrac12(y_6+y_0)=\tfrac12(0+2)=1$.) Then cut into two:

```text
[0, 1, 0, 0]   [0, 0, 0, 1]
```

**Reshard then compute** (down-then-across). First cut $y$ into two: `[2,0,0,0]` and `[0,0,0,0]`. Before each piece takes a step, exchange halos: rank 0 receives at its right a ghost `0` (rank 1's cell 4) and at its left, being periodic, a ghost `0` (rank 1's cell 7); rank 1 receives at its left a ghost `0` (rank 0's cell 3) and at its right, being periodic, a ghost `2` (rank 0's cell 0). Then each takes a local step:

```text
rank0: [0, 1, 0, 0]   rank1: [0, 0, 0, 1]
```

The two paths are **cell-for-cell identical**. This is what that commuting square looks like in numbers: change the layout or not, the answer is unchanged to the letter.

So where does the $O(\varepsilon_{\text{machine}})$ come from? The operator above only moves and does not sum, so the two sides are **exactly** identical. But once the operator contains a cross-shard sum (say a normalization, which must first sum all cells), it grows subtle: on one machine it is $(((y_0+y_1)+y_2)+\cdots)$, one addition order; in two pieces it is each partial sum first, then the two partial sums added, another order. Floating-point addition is not associative, and the two orders may differ in the last bit or two. This is exactly why Chapter 7's theorem writes its error as "exact in exact arithmetic, in practice differing only by $O(\varepsilon_{\text{machine}})$" — what differs is not the physics but the reordering of a floating-point sum, independent of the grid, and so **not** $O(h^k)$.

## 1.9 Two honesties: truncation and laxness

Finally, the places in this fine structure that are **not** exact must be confessed plainly — for to hide them would destroy the credibility of the structure itself. The inexactness has two sources, of different character.

**First, sampling is lossy.** $\pi_\Lambda$ has no true inverse: there is no reconstruction $\iota_\Lambda$ that makes "sample then reconstruct" return exactly the original; at most a section in the sense of truncation, $\pi_\Lambda\circ\iota_\Lambda=\mathrm{id}+O(h^k)$. Plainly: sample a continuous function onto a finite grid and the high-frequency information you drop does not come back. So every equals sign in this book that **crosses sampling** hides a $+O(h^k)$, and we do not erase it. What matters is that it appears only where sampling is crossed: a comparison between two representations that crosses only a **rearrangement** (moving data, changing layout) and not sampling is **exact** — which is exactly why §1.8's naturality can hold exactly (reshard only moves, loses nothing).

That $k$ is no empty word; it is the scheme's **order of convergence**: halve the grid spacing and the error shrinks by roughly $2^k$. The five-point along-the-field difference of §1.3 is fourth order ($k=4$), so refining the grid once drops the parallel derivative's error to about $1/16$. Chapter 10 guards scheme quality with exactly this predictable rate of descent: not by comparing it against some reference output (that only checks regression), but by computing the true error with a manufactured solution (MMS) and seeing whether it really descends as $O(h^k)$. To converge, and to converge at the expected order, is what tells you the discrete scheme itself is right — this is the other half of "agree," which with the "unchanged under layout" half closes the book.

**Second, communication satisfies only an inequality.** The communication requirement $\sigma$ an operator carries satisfies, when operators are chained, an **inequality** and not an equality: the communication a chain of operators needs is no **more** than the union of what each operator separately needs — possibly less (duplicated or cancelling requirements are dropped). Chapter 4 calls this property **lax**. It is no bug, but the precise statement of "the communication account is conservatively over-estimated."

Take the smallest example. Suppose two operators each want a width-1 halo along $\varphi$. Chain them or add them; what is the combined communication requirement? A width-1 halo — **not** 2. Because two width-1 halos are the same requirement, deduplicated on merging, not accumulated. This is why it is an inequality ($\le$) and not an equality: the union absorbs duplicated and covered requirements, sometimes even cancels them, so the true requirement is **strictly less** than the sum of the parts. To over-estimate the account is safe (you always have the data to send ready), but to believe it strictly as an equality would have you send twice the halo for nothing. Chapter 4 makes the algebra of this join-semilattice clear.

Neither of these is a flaw to be hidden; on the contrary, they are the hardest and most valuable places in the design. Throughout, the book treats them as proper propositions, not as disclaimers in a footnote.

## 1.10 How to read this book

Plain language **carries** you up to each definition and each theorem; the definitions and theorems then **crystallize** what you have just grasped into a shape that can bear weight. The two alternate, and neither suffices alone: prose without them is vague, formulas without prose are cold. This is exactly the rhythm you have already lived through in this chapter — first the geometry of the field and the reality of parallelism told as pictures, then crystallized into $\mathbf{Phys}$, $\mathbf{Exec}$, $\mathbf{Lay}$ and that pair of maps.

As you read on, keep two conventions that run throughout.

First, wherever it says "doing it this way and doing it that way give the same result" — for instance "reshard then advance equals advance then reshard" — a **test** stands behind it. These claims, with their test numbers, are recorded in [the registry of claims](claims.md); each `Claim N.k` appears, under one number and from one source, in three places — theorem, plain promise, executable test — and changing one exposes the other two.

Second, wherever it says "up to a truncation error," that error is **no excuse**: its order and origin are accounted for, and it appears only where sampling ($\mathrm{sample}_g$) is crossed, while a comparison that crosses only a rearrangement is exact (§1.9). We will not use an equals sign that looks exact to paper over what numerical computation has always really been.

One more reading note: the book's definitions and theorems are **numbered**, and the numbering means something. A theorem keeps the Claim number it corresponds to (e.g. "Theorem 7.2 (Claim 7.2)"), and definitions are numbered independently in chapter order. See a Claim number, and you can look up in the registry its plain one-sentence form, which test it lands in, whether its error is exact or carries $O(h^k)$. So when a theorem will not yield, there are two ways out: turn back to the prose that led you there, or look forward to the test it corresponds to — prose gives intuition, the test gives proof, and both run to the same claim.

The road ahead is to raise, one by one, the seeds this chapter has planted: Chapter 2 makes state and model, and the five-dimensional phase space, precise; Chapter 3 makes discretization and layout ($\pi_\Lambda$ and $\mathbf{Lay}$) precise; Chapter 4 gives operators their support $\sigma$; Chapter 5 redeems the coordinate-independence half that is FCI; Chapter 6 solves for the fields; Chapter 7 proves the central theorem; Chapters 8 and 9 drive it into motion; and Chapter 10 turns back and, with tests, locks down every promise the book has made.

## 1.11 Why this book proves things

A word, finally, on method, for it decides why the book looks the way it does.

Physical intuition deceives, especially in numerical computation. "Surely reshard-then-compute and compute-then-reshard are the same" — this **sounds** obvious; but "sounds obvious" is exactly where bugs love to hide: under some sharding a boundary layer goes unsent, under some reduction order the result drifts by $10^{-6}$, and in the configuration you most often run it happens not to show. On intuition alone, you would believe a wrong thing for months.

So the book lays down a rule: wherever it writes "this way and that way are the same," there **must** be a test running behind it, computing both paths and comparing them bit-for-bit (or tolerance-for-tolerance). These claims, with their test numbers, are recorded in the registry; each `Claim N.k` appears under one number and from one source in three places — theorem, plain promise, executable test — and if you change any one, the other two no longer match, forcing you back to see clearly. The theorem gives the reason "why it is right," the test gives the evidence "that it is right," and neither suffices alone: proof without test wagers that you wrote the code correctly; test without proof wagers that you happened to test the very configuration that would fail.

Likewise, every equals sign that crosses sampling honestly carries a $+O(h^k)$. Writing it as an exact equals would make the formula prettier, but that is self-deception: it would leave you, when something should converge and does not, unable to tell whether you erred in the physics, in the discretization, or in the parallelism. Laying the error out in the open lets each kind of fault fall into its own place and be tracked down separately. This "honesty" is not modesty; it is engineering debuggability.

This is the contract of reading this book: behind every beautiful structure there is either a theorem that can be proved or a test that can be run, usually both. The nine chapters below redeem it, one at a time.
