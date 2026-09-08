# Chapter 4 · Operators

> This chapter integrates the User and Theory manuals: plain language leads the way, and definitions and theorems crystallize where they should.

## 4.1 An Operator: Intent plus Support

Chapter 1 said a physical operator "states what it computes and which neighbouring data it needs." This chapter takes that little "and" apart in earnest. An operator is really two things bundled: a **recipe** — what numbers come out; and a **reach** — which neighbours' data it had to look at.

The recipe half is plain in the code: a term takes a `KineticTermInputs` (the distribution, the few fields it needs, some static arrays) and returns a `KineticTermResult` — one contribution to $\partial f/\partial t$, plus a little diagnostics. The reach half is easy to overlook and just as important: the term knows, of itself, that to take a fourth-order derivative on some axis it must reach two cells each way. That "how far it reaches" is what we name the **support** $\sigma$ — and it is *declared*, not discovered while computing; that is exactly why the halo of Chapter 3 could be set up before the term ran.

> **Definition 4.1 (Operator).** An operator is the pair $\mathsf{op}=([\![\mathsf{op}]\!],\sigma(\mathsf{op}))$, where the denotation $[\![\mathsf{op}]\!]:\mathcal{S}\to\mathcal{S}$ is the morphism of $\mathbf{Phys}$ — "what it computes" — and the support $\sigma(\mathsf{op})$ is the locality datum: how far it reaches on each axis, and hence which communication it needs. In the code the recipe is a `KineticTermInputs → KineticTermResult` builder, the support a `CommunicationPlan` on the term's contract.

Why bundle the two? Because the reach is as much a property of the operator as the recipe. Lowering (Chapter 7) needs both — the recipe to know what to compute, the support to know what to communicate. From this pair a structural proposition follows at once: an operator's name says only which physics it is, never how it executes — you will not find `static_rhs_phi_shard` or `static_rhs_spmd` here.

> **Theorem 4.1 (Claim 4.1: names carry physics only).** An operator's name encodes physical intent only, with no `sharded`, `spmd`, `window`, `chunk`, or backend name. Error: exact (structural).

> **Proof.** Consider two "operators" differing only in manner of execution — a sharded and an unsharded version of one physical term. Their denotations are the same morphism of $\mathbf{Phys}$ (sharding is a datum of $\mathbf{Lay}$, of which $\mathbf{Phys}$ has none); their supports are the same (the support is a stencil reach, indifferent to whether an axis is cut). So in $\mathbf{Phys}$ they are one operator. Execution variants are not distinct arrows in $\mathbf{Phys}$; to name them differently is to name a distinction that does not exist. Hence $P$ pieces of physics give $P$ operators, not $P\times S\times K$. $\qquad\blacksquare$

The force of this is that it rests not on a naming discipline but on the category itself: $\mathbf{Phys}$ holds no execution variant to name.

## 4.2 The Three RHS Terms

The total RHS of $\partial f/\partial t$ is the sum of three contributions, each an operator. **Static Vlasov** is the collisionless, non-inductive part — how particles move in given fields: streaming along the field (the parallel part, reconstructed by FCI in Chapter 5), drifts across it (the $E\times B$ drift from $\phi$, and those from the field's bending), and acceleration along it; it uses $\phi$, $A_\parallel$, $B_\parallel$, and is "static" because it holds no term in which a field varies with time. **Collision** is the scattering of particles off one another, relaxing the distribution toward a local Maxwellian while conserving particle number, momentum, energy; it acts in velocity space, fastens the species together, and uses moments of the distribution itself. **Induction** is the electromagnetic, genuinely time-dependent term: the parallel field $E_\parallel$ accelerates particles along the field, contributing in proportion to $E_\parallel\,\partial f/\partial v_\parallel$.

> **Definition 4.2 (The three kinetic terms).** The total RHS is the sum of three morphisms of $\mathbf{Phys}$, $[\![\mathcal{L}]\!]=[\![\mathcal{L}_{\mathrm{sv}}]\!]+[\![\mathcal{C}]\!]+[\![\mathcal{L}_{\mathrm{ind}}]\!]$, each respecting the factor structure of §2.2 in its own way: $\mathcal{L}_{\mathrm{sv}}$ local in mesh and $\varphi$, differential in $v_\parallel$, reading $\phi,A_\parallel,B_\parallel$; $\mathcal{C}$ acting on the velocity factors, block-coupling in species, built from the moments of $f$; $\mathcal{L}_{\mathrm{ind}}$ differential in $v_\parallel$, reading $E_\parallel$. In the code each declares its interface as `KineticTermRequest(name, required_fields, math_ops)`.

The grouping of the three is causal, not a mere labelling.

> **Remark (the causal grouping).** Write $[\![\mathcal{L}_{\mathrm{pre}}]\!]=[\![\mathcal{L}_{\mathrm{sv}}]\!]+[\![\mathcal{C}]\!]$ and $[\![\mathcal{L}]\!]=[\![\mathcal{L}_{\mathrm{pre}}]\!]+[\![\mathcal{L}_{\mathrm{ind}}]\!]$. The pre-dynamic part must come first, because $E_\parallel$ is not an independent field but is solved from a generalized Ohm's law (Chapter 6) whose source is exactly the pre-dynamic RHS. So the chain is $\mathcal{L}_{\mathrm{pre}}\to E_\parallel\to\mathcal{L}_{\mathrm{ind}}$ — not a composition of morphisms within $\mathbf{Phys}$, but a coupling across the field solve, which Chapter 6 writes as the adapter between the kinetic terms and the fields.

## 4.3 The Support $\sigma$ and Lax Composition

So far $\sigma$ has appeared in one guise: how far a stencil reaches, the halo (Chapter 3). But once axes are cut, an operator can want far-off data in two other ways, and $\sigma$ covers all three: a **halo** is the stencil's fringe; a **reduction** is a total (sum, max, min) over a whole cut axis — a moment of $f$, a conserved-quantity check; a **gather** collects a whole axis in one place — the field solver wants the gathered field.

> **Definition 4.3 (Support).** The support $\sigma(\mathsf{op})$ is a finite set of communication requirements, each of one of three kinds: halo$(\text{axis},\text{width},\text{boundary})$, reduction$(\text{axis},\text{op})$, gather$(\text{axis},\text{target})$. In the code this is the `CommunicationPlan`. On the set of plans put the refinement order $P\le Q$ ($Q$ meets every requirement of $P$); the join $\vee$ takes the union and deduplicates (`combine_requirements`), the empty plan $\bot$ the least element. $(\,\text{CommPlans},\vee,\bot\,)$ is a **join-semilattice** — $\vee$ idempotent, commutative, associative.

Now the lax law foretold in Chapter 1. Chain or add two operators, and what does the combination need? At most the union of what the parts need.

> **Theorem 4.2 (Claim 4.2: lax composition).** For operators $f,g$, $\sigma(g\circ f)\le\sigma(g)\vee\sigma(f)$ and $\sigma(f+g)\le\sigma(f)\vee\sigma(g)$. Error: a lax inequality (not an equality).

> **Proof.** The data read by the composite (or sum) is no more than the union of what $f$ and $g$ read. So each requirement of it is met by $\sigma(f)$ or $\sigma(g)$, hence by the join. The inequality may be strict: the join over-estimates, for duplicate, subsumed, or cancelling requirements make the truth smaller. The idempotence, commutativity, associativity of $\vee$ come from the union-with-dedup of `combine_requirements`. $\qquad\blacksquare$

Why $\le$ and not $=$? Because the union is a safe over-estimate: the combined operator truly needs no more, and the runtime provisions the union — over-provisioning wastes a little, under-provisioning is wrong. When Chapter 1 said this is the one place the bookkeeping is lax, this is what it meant.

## 4.4 Composing the Terms: Addition of the RHS

We keep saying the total RHS is "the sum of three." Now look at the plus sign, which carries more weight than it seems. The terms are **added**: each hands back one array — its share of $\partial f/\partial t$ — and you add the shares. In the code `combine_pre_dynamic` adds static and collision, `finish_rhs_with_dynamic` adds induction on top, and the records keep every share so diagnostics can read each term's contribution.

> **Definition 4.4 (Additive assembly).** The RHS contributions form a commutative monoid (indeed a real vector space) under $+$, with the zero contribution as identity. The total is $[\![\mathcal{L}]\!]=[\![\mathcal{L}_{\mathrm{sv}}]\!]+[\![\mathcal{C}]\!]+[\![\mathcal{L}_{\mathrm{ind}}]\!]$; the partial sums are realized by `combine_pre_dynamic_terms` and `finish_rhs_with_dynamic`, retaining the summands in `KineticRHSComponents`. The support is lax-additive: $\sigma(\sum_i\mathcal{L}_i)\le\bigvee_i\sigma(\mathcal{L}_i)$.

Operators go together in two ways: here we **add** them (run side by side, sum the results); the other is **composition** (run one after another, the timestepper's business, Chapter 8). This chapter is about the plus.

> **Remark (assemble anywhere, to Chapter 7).** Chapter 7's Claim 7.1 will require lowering to respect this addition, $\Pi_\Lambda(f+g)=\Pi_\Lambda(f)+\Pi_\Lambda(g)$. Since $+$ is associative and commutative and $\Pi_\Lambda$ goes along with it, the summands may be regrouped without changing the result — "assemble anywhere." A plus you can move about freely is exactly what lets one runtime path serve production, profiling, and fusion (Chapters 7 and 9).

With this the operator is fully described: recipe, support, additive structure. Chapter 5 looks closely at the parallel streaming of $\mathcal{L}_{\mathrm{sv}}$, the FCI; Chapter 6 gives the field solve that produces $E_\parallel$; Chapter 7 carries both $[\![\mathsf{op}]\!]$ and $\sigma$ across to $\mathbf{Exec}$.
