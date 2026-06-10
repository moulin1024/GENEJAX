# Chapter 4 · Operators

> Mirror: [Theory §4](../theory/04-operators.en.md)

## 4.1 What an Operator Is: Intent and Support

Chapter 1 said that a physical operator "states what it computes and which neighbouring data it needs." This chapter takes that little word "and" apart in earnest. An operator is really two things bundled together: a **recipe** — what numbers come out; and a **reach** — which neighbours' data it had to look at in order to compute them.

The recipe half is plain in the code. A term takes a `KineticTermInputs` — the distribution function, the few fields it needs, some static arrays — and returns a `KineticTermResult`: one contribution to $\partial f/\partial t$, plus a little diagnostics. That is the "what it computes."

The reach half is easy to overlook and just as important. The same term knows, of itself, that to take a fourth-order derivative on some axis it must reach two cells to the left and two to the right. That "how far it reaches" is what we shall formally name the **support**, $\sigma$. The point is that it is *declared*, not discovered while computing — and that is exactly why the halo of Chapter 3 could be set up before the term ran: the term told the layout its reach in advance.

> **Definition 4.1 (Operator).** An operator is the bundle of two things: a recipe (a map carrying an input state to one RHS contribution) and a support $\sigma$ (how far it reaches on each axis, and hence which communication it needs). In the code the recipe is a `KineticTermInputs → KineticTermResult` builder, and the support is a `CommunicationPlan` attached to the term's contract.

Why bundle the two? Because the reach is a property of the operator itself, every bit as much as the recipe, not something pinned on from outside. The lowering of Chapter 7 needs both: the recipe to know what to compute, the support to know what to communicate. Lacking either half, lowering has nothing to stand on.

And one thing runs through the whole chapter. An operator's name says only which piece of physics it is, never how it is executed. You will not find `static_rhs_phi_shard` in this code, nor `static_rhs_spmd`. The matter of "how it runs" lives in the layout (Chapter 3) and the lowering (Chapter 7); it never creeps into the operator's name.

> **Promise (Claim 4.1):** an operator's name encodes physical intent only, not an execution variant (no `sharded`, `spmd`, `window`, `chunk`, or backend name).

This promise has a plain origin: an operator is an arrow of $\mathbf{Phys}$, and $\mathbf{Phys}$ holds no layout and no device (Definition 1.1). Since those distinctions do not exist in $\mathbf{Phys}$, to name them would be to name distinctions that are not there. $P$ pieces of physics give $P$ names — not $P\times S\times K$.

## 4.2 The Three RHS Terms

The total right-hand side of $\partial f/\partial t$ is the sum of three contributions. Each is an operator; we take them one at a time.

**Static Vlasov** is the collisionless, non-inductive part — how particles move in given electromagnetic fields. It holds three things: the streaming of particles along the field (the parallel part, which Chapter 5 reconstructs by FCI), the various drifts across the field (the $E\times B$ drift from $\phi$, and those that come from the bending of the magnetic field), and the acceleration along the field. It uses three fields: $\phi$, $A_\parallel$, $B_\parallel$. It is called "static" because it holds no term in which a field varies with time — that term belongs to induction.

**Collision** is the scattering of particles off one another. It relaxes the distribution toward a local Maxwellian while conserving particle number, momentum, and energy. It acts in velocity space, and it fastens the species together; what it uses are a few moments of the distribution function itself, not the dynamic fields.

**Induction** is the electromagnetic term, the one that truly moves with time: the parallel electric field $E_\parallel$ accelerates particles along the field, and the right-hand side gains a contribution proportional to $E_\parallel\,\partial f/\partial v_\parallel$. It uses a single field: $E_\parallel$.

In the code each term first declares its interface — `KineticTermRequest(name, required_fields, math_ops)`. The `required_fields` are just the fields named above: static Vlasov requires `phi/apar/bpar`, induction requires `epar`, and collision requires none of the dynamic fields.

How the three are grouped is not arbitrary but causal. First add **static and collision** together, and call the sum pre-dynamic. Why these two first? Because $E_\parallel$ does not fall from the sky — it must be solved from an Ohm's law (Chapter 6), and the source of that law is precisely this pre-dynamic right-hand side. Once $E_\parallel$ is solved, the induction term can be computed and added, and only then is the total right-hand side complete. So the order is: static + collision → solve $E_\parallel$ → add induction. The pre-dynamic group goes first because the dynamic term waits on the $E_\parallel$ it feeds out.

## 4.3 The Support $\sigma$ and Lax Composition

So far we have met $\sigma$ in one guise only: how far a stencil reaches, that is, the halo (Chapter 3). That is one kind of need. But once you begin cutting axes, an operator can want data from far-off processes in two other ways as well, and $\sigma$ accounts for all three.

A **halo** is the stencil's fringe (Chapter 3). The phi advection of static Vlasov, for instance, wants a halo of width 2 on $\varphi$.

A **reduction** is when an operator wants not a neighbour but a **total over a whole cut axis** — a sum, or a max or min. Take a moment of $f$ — an integral over velocity — or check a conserved quantity. If that axis has been cut across processes, you need an all-reduce: each process adds up its own piece and shares the total. Collisions and moments live here.

A **gather** is when an operator wants a **whole axis collected in one place** — for instance, the field solver wants the gathered field (§2.3, §3.4). That is a gather.

So $\sigma$ is a small handful of such needs: a `CommunicationPlan`, a list of `requires_halo` / `requires_reduction` / `requires_gather`. Each names an axis and what is wanted there.

Now the lax law — the one foretold in Chapter 1 and not yet paid off. Chain two operators, or add them: what does the combination need? **At most the union of what the parts need.** To combine two operators is to pool their requirements and drop the exact duplicates (this is `combine_requirements` in the code). Both want a $\varphi$-halo of width 2? You need it once. One wants width 2 and the other width 3? You need width 3 — the stronger of them. You will never need less than the parts; you may need a touch less than the naive sum, because duplicates collapse. That "at most the union" is the laxness — an inequality, not an equality.

Why $\le$ and not $=$? Because the union is a safe over-estimate. The combined operator truly needs no more than the union, and the runtime provisions the union — over-provisioning communication merely wastes a little, under-provisioning is wrong. When Chapter 1 said that this is the one place the bookkeeping is lax, this is what it meant.

> **Promise (Claim 4.2):** when operators are chained or added, their communication requirement is at most the union of the parts' requirements — $\sigma$ accumulates, never less than the parts, perhaps a touch less than their naive sum.

## 4.4 Composing the Terms: Addition of the RHS

We have kept saying the total RHS is "the sum of three." Now look at the plus sign itself, for it carries more weight than it seems.

The terms of the RHS are **added**. Each term hands back one array — its share of $\partial f/\partial t$ — and you add the shares; that is all. "Composing the terms" is just this. In the code, `combine_pre_dynamic` adds static and collision, and `finish_rhs_with_dynamic` adds induction on top. The records keep every share (static, collision, pre_dynamic, dynamic, total), so that diagnostics can see how much each term contributed, not only the total.

Operators go together in two ways. Here we are **adding** them — running them side by side and summing the results. There is a second way, **composing** — running one after another, which is what the timestepper does (Chapter 8). This chapter is about the plus.

The support adds too, by the join of §4.3: combine the terms, and you combine — take the union of — their communication.

Why dwell on a plus sign? Because the whole "assemble anywhere" promise (Chapter 7) hangs on it. Lowering will respect addition: lower each term and add, or lower the whole sum at once, and the answer is the same. Since the plus does not care about order or grouping, and lowering goes along with it, you may regroup the terms however is convenient — for diagnostics, for fusion — and the physics does not change. A plus you can move about freely is exactly what lets one runtime path serve production, profiling, and fusion alike (Chapters 7 and 9).

With that, the operator is fully described: the recipe (§4.2), the support (§4.3), and the additive assembly (§4.4). What remains is to look closely at two of its pieces — the streaming along the field in static Vlasov, which is the FCI of Chapter 5, and the field solve that produces $E_\parallel$, which is Chapter 6 — and then to lower the whole, which is Chapter 7.
