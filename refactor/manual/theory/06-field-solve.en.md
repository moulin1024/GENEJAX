# Chapter 6 · Field Solve: as a Fixed-Point Morphism

> Mirror: [User §6](../user/06-field-solve.en.md)

## 6.1 Fields Are Made by the Particles: the Coupling

Section 2.3 noted that the fields are produced by the particles, and that $\mathcal{V}_{\text{fields}}$ is what remains of $\mathcal{V}_{\text{dist}}$ after the velocity and species factors are removed; §4.2 noted that $E_\parallel$ is obtained from a field solve. This section writes the coupling as two maps, with the field solve between them.

**Downward: the moment map.** From $f$ to the field source is a quadrature over the velocity factors and a sum over the species factor.

> **Definition 6.1 (Moment map).** $M:\mathcal{V}_{\text{dist}}\to\mathcal{V}_{\text{fields}}$ takes the (weighted) partial trace along the velocity factors $\mathbb{R}^{N_{v_\parallel}}\otimes\mathbb{R}^{N_\mu}$ and the species factor $\mathbb{R}^{N_{\mathrm{sp}}}$, yielding a configuration-space source such as the charge density $\sum_s q_s\int f_s\,\mathrm{d}v$. In the code this is `reduce_species_velocity` with `velocity_area_weights`.

This is precisely the "partial trace along the velocity factors" of §2.3. It drops five dimensions to three, landing in $\mathcal{V}_{\text{fields}}$.

**Upward: the lift map.** The solved field must act back on the five-dimensional $f$. A field is a function on configuration space; through the gyroaverage (what the ring of §2.2 feels) and a broadcast over velocity and species, it is lifted to act on $\mathcal{V}_{\text{dist}}$.

> **Definition 6.2 (Lift map).** $\Gamma:\mathcal{V}_{\text{fields}}\to\mathrm{End}(\mathcal{V}_{\text{dist}})$ carries a field to a coefficient acting on the distribution (gyroaverage and broadcast). In the code this is the gyroaverage/interpolation adapter by which the kinetic terms read the fields.

The coupling is thus $M$, the field solve, and $\Gamma$ in succession: $f\xrightarrow{M}\text{source}\to\text{solve}\to\text{field}\xrightarrow{\Gamma}$ acting back on $f$. This coupling is not a morphism $\mathcal{S}\to\mathcal{S}$ within $\mathbf{Phys}$, but a **factoring through the lower-dimensional $\mathcal{V}_{\text{fields}}$ and a solve**; in the code, `field_solver/ohm/kinetic_adapter` and `inputs/builders` realize $M$ and the assembly of the source.

The causal chain of §4.2, $\mathcal{L}_{\mathrm{pre}}\to E_\parallel\to\mathcal{L}_{\mathrm{ind}}$, is one arc of this loop: $E_\parallel$ is made in this chapter. §6.2 gives the fixed-point structure of "given a source, find the field," §6.3 its geometric-multigrid solution, and §6.4 the Ohm's law that solves for $E_\parallel$.

## 6.2 The Field Equation as a Fixed Point

Section 6.1 carried the source $b$ through the moment map $M$ into $\mathcal{V}_{\text{fields}}$. This section gives the operator structure of "from source, find field."

> **Definition 6.3 (Field equation, matrix-free).** A field equation is a linear operator $A$ on $\mathcal{V}_{\text{fields}}$ of conservative variable-coefficient elliptic (Helmholtz) form,
> $$A=-\nabla\!\cdot\!(c\,\nabla\,\cdot\,)+\lambda,$$
> realized on the poloidal mesh as a five-point stencil with coefficients $(\text{co},\text{xi},\lambda)$. It is matrix-free: only the action $u\mapsto A\,u$ is computed (`field_matvec_batched`), never the matrix. The field is the solution $u=A^{-1}b$ of $A\,u=b$, with $b$ assembled from $M(f)$ (§6.1).

The code realizes this form in three instances: `quasineutrality` ($\to\phi$), `ampere` ($\to A_\parallel,B_\parallel$), and `ohm` ($\to E_\parallel$); the three share the form and differ only in $(\text{co},\text{xi},\lambda,b)$ (`FieldEquationKind`).

> **Theorem 6.1 (Claim 6.1: solver orthogonal to equation).** The equation fixes the pair $(A,b)$, and hence the solution $u$; the inversion $A^{-1}$ is realized by a solver policy (§6.3) parameterized by tolerances, sweep counts, and precision, none of which belong to $(A,b)$. Changing the policy changes neither $(A,b)$ nor $u$ — beyond a solve tolerance. Error: the solve tolerance.

> **Remark.** This is the "solver" axis of variation in the design: $A$ is the operator, GMG/BiCGSTAB the solver policy. Their product is not enumerated point by point; the solver policy applies uniformly to any $A$. It is exactly isomorphic to Chapter 1's avoidance of an operator $\times$ solver $\times\dots$ product — only here the objects are elliptic operators, not kinetic operators.

## 6.3 Geometric Multigrid

GMG is the concrete instance of the solver axis of §6.2: it realizes $A^{-1}$ as a BiCGSTAB preconditioned by a geometric-multigrid V-cycle.

> **Definition 6.4 (GMG solver policy).** Over a rediscretized hierarchy $\{A_\ell\}_{\ell=0}^{L}$, the V-cycle operator $M^{-1}$ runs as follows: at a level $\ell<L$, presmooth with a weighted-Jacobi smoother $S_\ell$, form the residual $r=b_\ell-A_\ell x$, restrict $R\,r$ to level $\ell+1$, recurse for a correction, prolongate $P$ and add it back, then postsmooth; at the coarsest level $\ell=L$, do many Jacobi sweeps. The full solve is $\mathrm{BiCGSTAB}(A,\,M^{-1})$. In the code: `solve_field_operator_gmg_batched`, `_gmg_vcycle_preconditioner_batched`.

That it is $O(N)$ rests on a division of the spectrum: the smoother $S_\ell$ contracts the high-frequency error subspace rapidly, while the restriction and prolongation between rediscretized levels map the low-frequency subspace onto the high-frequency subspace of the next coarser level. The V-cycle therefore contracts the whole error spectrum per cycle, at a rate independent of $N$.

The V-cycle $M^{-1}$ is only an approximation of $A^{-1}$, and so is wrapped in a Krylov method: $\mathrm{BiCGSTAB}(A,M^{-1})$ converges the residual to the requested tolerance, robust to the inexactness of $M^{-1}$.

> **Remark (all policy).** The sweep counts, the cycle shape, the tolerance, and the float32/float64 precision split are all parameters of the policy, none of them in $(A,b)$. Hence Claim 6.1: the solution $u$ is fixed by $(A,b)$ up to the tolerance, independent of the policy. Moreover each $A_\ell$ is matrix-free (`level_field_matvec_batched`) and geometrically rediscretized, so the solver never assembles a matrix at any level.

## 6.4 Ohm's Law and $E_\parallel$

Of the three field equations, the Ohm instance lies at the hinge of the causal chain of Chapter 4. It closes $\mathcal{L}_{\mathrm{pre}}\to E_\parallel\to\mathcal{L}_{\mathrm{ind}}$.

> **Definition 6.5 (Ohm equation).** Ohm is the instance of Definition 6.3 with `FieldEquationKind = "ohm"`: $A_{\mathrm{ohm}}\,u=b_{\mathrm{ohm}}$, where $u=E_\parallel$. Its coefficient $\lambda_{\mathrm{ohm}}$ and source $b_{\mathrm{ohm}}$ are assembled from the pre-dynamic RHS $\mathcal{L}_{\mathrm{pre}}(f)$ and $\partial_{v_\parallel}f$ (`build_ohm_inputs_from_distribution`), and solved by the GMG of §6.3.

The causal chain of §4.2 is thereby realized concretely:

$$
\mathcal{L}_{\mathrm{pre}}(f)\ \xrightarrow{\ \text{assemble }b_{\mathrm{ohm}}\ }\ \text{source}\ \xrightarrow{\ A_{\mathrm{ohm}}^{-1}\ }\ E_\parallel\ \xrightarrow{\ \Gamma\ }\ \mathcal{L}_{\mathrm{ind}}.
$$

> **Remark (the §2.3 correction restated).** $E_\parallel$ is the solution of this generalized Ohm's law, not the algebraic $-\partial_\parallel\phi-\partial_t A_\parallel$. The latter is the physical origin, the former the actual determination. Physically the law expresses the parallel force/current balance that fixes $E_\parallel$ — the inductive closure of the electromagnetic problem.

> **Remark (communication).** The assembly of the source carries reductions (the moment map $M$, a partial trace along the velocity and species factors, a cross-axis reduction if they are sharded); the solve acts on the configuration mesh and consumes the gathered field through the `RuntimeShardContext`. This is the gather and reduction of §4.3 and §5.3 in the field-solve guise.

Once $E_\parallel$ is solved, $\mathcal{L}_{\mathrm{ind}}$ is available and the total RHS $[\![\mathcal{L}]\!]$ is complete. Over the chapter as a whole: the field solve is the one arc of the loop that **steps outside $\mathbf{Phys}$** — not a kinetic morphism $\mathcal{S}\to\mathcal{S}$ of Chapter 4, but, through the $M$–solve–$\Gamma$ factoring of §6.1, another kind of operator lying on the solver axis (§6.2–6.3). The right-hand side is now complete; Chapter 7 lowers $[\![\mathcal{L}]\!]$, together with its support $\sigma$, to $\mathbf{Exec}$.
