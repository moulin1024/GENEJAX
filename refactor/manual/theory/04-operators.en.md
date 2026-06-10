# Chapter 4 · Operators: The Morphisms of $\mathbf{Phys}$ and the Support $\sigma$

> Mirror: [User §4](../user/04-operators.en.md)

## 4.1 Operators: Intent and Support

Chapter 1 recorded an operator as a morphism $[\![\mathsf{op}]\!]:\mathcal{S}\to\mathcal{S}$ of $\mathbf{Phys}$, and twice remarked that an operator also carries a support $\sigma$. This section sets that down formally. An operator is not a single map but a pair — its denotation, together with its support.

> **Definition 4.1 (Operator).** An operator is the pair
> $$\mathsf{op}=\big([\![\mathsf{op}]\!],\ \sigma(\mathsf{op})\big),$$
> in which the denotation $[\![\mathsf{op}]\!]:\mathcal{S}\to\mathcal{S}$ is the morphism of $\mathbf{Phys}$ — the "what it computes" — and the support $\sigma(\mathsf{op})$ is the locality datum: its stencil reach on each axis, and hence the communication it requires. In the code the denotation is a `KineticTermInputs → KineticTermResult` builder, and the support is the `CommunicationPlan` on the term's contract.

Why the pair must be bundled was answered in §3.3: the width of a halo is fixed by $\sigma$, not by the layout, which only provides for it. Lowering (Chapter 7) takes both — $[\![\mathsf{op}]\!]$ to settle what is computed, $\sigma$ to settle what is communicated. The formal structure of $\sigma$ is left to §4.3; here we only establish that it is part of an operator's identity, not something attached from without.

From this a structural proposition follows at once: an operator's name encodes no execution variant.

> **Theorem 4.1 (Claim 4.1).** An operator's name encodes physical intent only, with no `sharded`, `spmd`, `window`, `chunk`, or backend name. Formally: an operator is an arrow of $\mathbf{Phys}$, which by Definition 1.1 holds no $\mathbf{Lay}$ or $\mathbf{Exec}$ datum. Error: exact (structural).

> **Proof.** Consider two "operators" that differ only in their manner of execution — say a sharded and an unsharded version of one physical term. Their denotations $[\![\mathsf{op}]\!]$ are the same morphism of $\mathbf{Phys}$, since sharding is a datum of $\mathbf{Lay}$ and $\mathbf{Phys}$ has none of it; their supports $\sigma$ are the same, since the support is a stencil reach, indifferent to whether an axis is cut. So in $\mathbf{Phys}$ they are one and the same operator. Execution variants are not distinct arrows in $\mathbf{Phys}$; to give them different names is to name a distinction that does not exist. Hence $P$ pieces of physics correspond to $P$ operators, not $P\times S\times K$. $\qquad\blacksquare$

## 4.2 The Three RHS Terms

The total RHS is the sum of three morphisms of $\mathbf{Phys}$,

$$
[\![\mathcal{L}]\!]=[\![\mathcal{L}_{\mathrm{sv}}]\!]+[\![\mathcal{C}]\!]+[\![\mathcal{L}_{\mathrm{ind}}]\!],
$$

the meaning of the addition being given in §4.4. Each term respects, in its own way, the factor structure of §2.2.

> **Definition 4.2 (The three kinetic terms).** Let
> - $\mathcal{L}_{\mathrm{sv}}$ (static Vlasov): the collisionless, non-inductive Vlasov operator — streaming along the field, drifts across it, acceleration along it. Local in mesh and $\varphi$ (the parallel gradient, Chapter 5), differential in $v_\parallel$; reads the fields $\phi,A_\parallel,B_\parallel$.
> - $\mathcal{C}$ (collision): the Fokker–Planck–Landau operator, relaxing the distribution toward a local Maxwellian and conserving particle number, momentum, and energy. Acting on the velocity factors $v_\parallel,\mu$, block-coupling in species; built from the moments of $f$ itself (partial traces along the velocity factors).
> - $\mathcal{L}_{\mathrm{ind}}$ (induction): the dynamic electromagnetic term, proportional to $E_\parallel\,\partial_{v_\parallel}f$. Differential in $v_\parallel$; reads the field $E_\parallel$.
>
> In the code each term declares its interface as `KineticTermRequest(name, required_fields, math_ops)`; the `required_fields` are the fields its denotation reads.

The grouping of the three is causal, not merely a labelling. Write

$$
[\![\mathcal{L}_{\mathrm{pre}}]\!]=[\![\mathcal{L}_{\mathrm{sv}}]\!]+[\![\mathcal{C}]\!],
\qquad
[\![\mathcal{L}]\!]=[\![\mathcal{L}_{\mathrm{pre}}]\!]+[\![\mathcal{L}_{\mathrm{ind}}]\!].
$$

The pre-dynamic part $\mathcal{L}_{\mathrm{pre}}$ must come first, because $E_\parallel$ is not an independent field but is solved from a generalized Ohm's law (Chapter 6) whose source is exactly the RHS of $\mathcal{L}_{\mathrm{pre}}$. The dependency chain is therefore $\mathcal{L}_{\mathrm{pre}}\to E_\parallel\to\mathcal{L}_{\mathrm{ind}}$: the induction term depends on a field solved from the pre-dynamic RHS. This dependency is not a composition of morphisms within $\mathbf{Phys}$, but a coupling across the field solve, which Chapter 6 writes as the adapter between the kinetic terms and the fields. This section only marks the causal link, so that the addition-grouping of §4.4 has something to rest on.

## 4.3 The Support $\sigma$ and Lax Composition

Section 4.1 set $\sigma$ up as half of an operator's identity, but we have seen it only in the guise of a halo. This section gives the general form of $\sigma$ and proves that it is lax under composition — the very laxness foretold in Chapter 1 and first met, on halos, in Chapter 3.

> **Definition 4.3 (Support).** The support $\sigma(\mathsf{op})$ of an operator is a finite set of communication requirements, each of one of three kinds: halo$(\text{axis},\text{width},\text{boundary})$, reduction$(\text{axis},\text{op})$, gather$(\text{axis},\text{target})$. In the code this is the `CommunicationPlan`, built from `requires_halo` / `requires_reduction` / `requires_gather`. Each kind answers a need of one term of §4.2: halo from the parallel stencil of static Vlasov; reduction from moments and collisions over a cut axis; gather from the field-solve coupling (Chapter 6).

On the set of communication plans put the refinement order: $P\le Q$ iff $Q$ meets every requirement of $P$ (that is, $Q$ is no weaker than $P$). The join $\vee$ takes the union and deduplicates (the code's `combine_requirements`), and the empty plan $\bot$ is the least element. $(\,\text{CommPlans},\vee,\bot\,)$ is a join-semilattice — $\vee$ is idempotent, commutative, associative.

> **Theorem 4.2 (Claim 4.2: lax composition).** For operators $f,g$,
> $$\sigma(g\circ f)\ \le\ \sigma(g)\vee\sigma(f),\qquad \sigma(f+g)\ \le\ \sigma(f)\vee\sigma(g).$$
> Error: a lax inequality (not an equality).

> **Proof.** The data read by the composite $g\circ f$ (or the sum $f+g$) is no more than the union of the data read by $f$ and by $g$. Hence each of its communication requirements is met by $\sigma(f)$ or by $\sigma(g)$, and so by the join $\sigma(f)\vee\sigma(g)$. Therefore $\sigma(g\circ f)\le\sigma(f)\vee\sigma(g)$. The inequality may be strict: the join is an over-estimate, for duplicate, subsumed, or even cancelling requirements make the true requirement smaller. The idempotence, commutativity, and associativity of $\vee$ come from the union-with-dedup of `combine_requirements`. $\qquad\blacksquare$

> **Remark.** This laxness is no defect but the price of carrying the communication requirement as part of the operator and over-estimating it safely. The runtime provisions the join $\bigvee$: over-estimation wastes redundant communication at worst, and never costs correctness. Chapter 7's Claim 7.3 will show that lowering carries $\sigma$ across unchanged — that $\Pi_\Lambda$ is compatible with this join-semilattice structure. This is "operator $\times$ layout is a sum" on the communication side: the physics declares the requirement, the layout resolves it into collectives, and the two meet at lowering without seeping into each other.

## 4.4 Composing the Terms: Additivity and Chapter 7

The total RHS is assembled by addition. This section makes plain the algebra of that addition, for it is one of the structures Chapter 7 will require lowering to preserve.

> **Definition 4.4 (Additive assembly).** The RHS contributions form a commutative monoid (indeed a real vector space) under $+$, with the zero contribution as identity. The total operator is
> $$[\![\mathcal{L}]\!]=[\![\mathcal{L}_{\mathrm{sv}}]\!]+[\![\mathcal{C}]\!]+[\![\mathcal{L}_{\mathrm{ind}}]\!];$$
> the partial sums $[\![\mathcal{L}_{\mathrm{pre}}]\!]=[\![\mathcal{L}_{\mathrm{sv}}]\!]+[\![\mathcal{C}]\!]$ and $[\![\mathcal{L}]\!]=[\![\mathcal{L}_{\mathrm{pre}}]\!]+[\![\mathcal{L}_{\mathrm{ind}}]\!]$ are realized by `combine_pre_dynamic_terms` and `finish_rhs_with_dynamic`, which retain the summands in `KineticRHSComponents`.

The support is lax-additive (§4.3): $\sigma\big(\sum_i\mathcal{L}_i\big)\le\bigvee_i\sigma(\mathcal{L}_i)$. So assembling the RHS also assembles, by the join, the communication.

> **Remark (what Chapter 7 will require).** Chapter 7's Claim 7.1 requires lowering to respect this addition, $\Pi_\Lambda(f+g)=\Pi_\Lambda(f)+\Pi_\Lambda(g)$. Since $+$ is associative and commutative and $\Pi_\Lambda$ goes along with it, the summands may be regrouped without changing the result — this is the "assemble anywhere" of Claim 7.1. Production, profiling, and fusion (Chapter 9) regroup the terms for just this reason, yet share one code path.

> **Remark (two structures).** An operator carries two compositions: addition $+$ (the parallel assembly of the RHS, this chapter) and composition $\circ$ (the sequencing of stages, Chapter 8). Lowering must respect both, and Chapter 7 proves it for each.

With this the operator is fully described: denotation, support, and additive structure all in place. Chapter 5 looks closely at the local-in-$(\text{mesh},\varphi)$ structure of $\mathcal{L}_{\mathrm{sv}}$, the FCI parallel gradient; Chapter 6 gives the gather-coupling that solves for $E_\parallel$; Chapter 7 is the lowering that carries both $[\![\mathsf{op}]\!]$ and $\sigma$ across to $\mathbf{Exec}$.
