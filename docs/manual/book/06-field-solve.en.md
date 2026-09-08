# Chapter 6 · Field Solve

> This chapter integrates the User and Theory manuals: plain language leads the way, and definitions and theorems crystallize where they should.

## 6.1 Fields Are Made by the Particles: the Coupling

Chapter 2 said the fields are made by the particles; Chapter 4 said $E_\parallel$ does not fall from the sky but is solved for. This chapter puts that loop on the table. The fields are not independent inputs: they are determined self-consistently by $f$. At each timestep the fields are computed from the current $f$, then enter the kinetic terms that advance $f$. To see it clearly, take it in two directions — which are exactly the two maps fixed by the loss of dimensions of §2.3.

> **Definition 6.1 (Moment map, downward).** $M:\mathcal{V}_{\text{dist}}\to\mathcal{V}_{\text{fields}}$ takes the (weighted) partial trace along the velocity factors and the species factor, yielding a configuration-space source such as the charge density $\sum_s q_s\int f_s\,\mathrm{d}v$. In the code, `reduce_species_velocity` with `velocity_area_weights`. It drops five dimensions to three, landing in $\mathcal{V}_{\text{fields}}$.

> **Definition 6.2 (Lift map, upward).** $\Gamma:\mathcal{V}_{\text{fields}}\to\mathrm{End}(\mathcal{V}_{\text{dist}})$ carries a field to a coefficient acting on the distribution — by the gyroaverage (the ring of §2.2 feels not the field at a point but the average around its ring) and a broadcast over velocity and species, lifting it back to five dimensions.

So the coupling is $M$, the field solve, and $\Gamma$ in succession: $f\xrightarrow{M}\text{source}\to\text{solve}\to\text{field}\xrightarrow{\Gamma}$ acting back on $f$.

> **Remark (stepping outside $\mathbf{Phys}$).** This coupling is not a morphism $\mathcal{S}\to\mathcal{S}$ within $\mathbf{Phys}$, but a **factoring through the lower-dimensional $\mathcal{V}_{\text{fields}}$ and a solve**. This is why the field solve is a chapter and an operator of its own, not a $\mathcal{S}\to\mathcal{S}$ RHS term of Chapter 4. In the code, `field_solver/ohm/kinetic_adapter` and `inputs/builders` realize $M$ and the source assembly.

The causal chain $\mathcal{L}_{\mathrm{pre}}\to E_\parallel\to\mathcal{L}_{\mathrm{ind}}$ of Chapter 4 is one arc of this loop: $E_\parallel$ is made in this chapter. §6.2 gives what the solve solves, §6.3 its geometric multigrid, §6.4 the Ohm's law that closes the loop.

## 6.2 The Field Equation as a Fixed Point

Section 6.1 said: source down, solve, field up. Now the solve. What equation? At bottom, an **elliptic equation** on the poloidal plane — close kin to Poisson's. Given a source $b$, find the field $u$ with $A\,u=b$.

> **Definition 6.3 (Field equation, matrix-free).** A field equation is a linear operator $A$ on $\mathcal{V}_{\text{fields}}$ of conservative variable-coefficient elliptic (Helmholtz) form, $A=-\nabla\!\cdot\!(c\,\nabla\,\cdot\,)+\lambda$, realized on the poloidal mesh as a five-point stencil with coefficients $(\text{co},\text{xi},\lambda)$. It is **matrix-free**: only the action $u\mapsto A\,u$ is computed (`field_matvec_batched`), never the matrix. The field is the solution $u=A^{-1}b$ of $A\,u=b$, with $b$ assembled from $M(f)$.

Matrix-free is worth dwelling on: $A$ is a vast matrix — one row per mesh node, nodes in the thousands — and you never build it; all you need is to apply it, and to apply a five-point stencil is just a weighted sum of each node with its neighbours, cheap and local. "The operator lives as an action $u\mapsto A\,u$, not a heap of stored numbers." The code realizes this form in three instances — `quasineutrality` ($\to\phi$), `ampere` ($\to A_\parallel,B_\parallel$), `ohm` ($\to E_\parallel$) — of one shape, differing only in $(\text{co},\text{xi},\lambda,b)$. The solution is a **fixed point**: the $u$ for which $A\,u=b$.

> **Theorem 6.1 (Claim 6.1: solver orthogonal to equation).** The equation fixes $(A,b)$, and hence $u$; the inversion $A^{-1}$ is realized by a solver policy (§6.3) parameterized by tolerances, sweep counts, precision, none of which belong to $(A,b)$. Changing the policy changes neither $(A,b)$ nor $u$, beyond a solve tolerance. Error: the solve tolerance.

This is the "solver" axis of the design: $A$ the operator, GMG/BiCGSTAB the policy, the product not enumerated, the policy applied uniformly to any $A$ — exactly isomorphic to Chapter 1's avoidance of an operator $\times$ solver product, the objects here elliptic rather than kinetic.

## 6.3 Geometric Multigrid

How is $A\,u=b$ solved? With geometric multigrid — one of the genuinely beautiful ideas in numerical computing. Start with the simplest solver, relaxation (Jacobi): guess a $u$, repeatedly nudge each node toward satisfying its own stencil equation. Its weak spot: it kills jagged, short-wavelength error fast, but long-wavelength error — a gentle, broad tilt — barely moves. The multigrid trick is a change of perspective: a long-wavelength error that looks gentle on a fine grid looks sharp on a **coarse** one (fewer points, the same tilt spanning fewer cells). So smooth a few times on the fine grid (kill the jaggies), take what remains — now dominated by smooth error — down to a coarser grid where it is jagged again, smooth there, recurse to a tiny grid solved almost for free, then carry the corrections back up. Down, then up — the V-cycle.

> **Definition 6.4 (GMG solver policy).** Over a rediscretized hierarchy $\{A_\ell\}_{\ell=0}^{L}$, the V-cycle $M^{-1}$: at $\ell<L$, presmooth (weighted Jacobi), form the residual $r=b_\ell-A_\ell x$, restrict $R\,r$ to $\ell+1$, recurse for a correction, prolongate $P$ and add, postsmooth; at the coarsest level, many Jacobi sweeps. The full solve is $\mathrm{BiCGSTAB}(A,\,M^{-1})$. In the code, `solve_field_operator_gmg_batched`.

That it is $O(N)$ rests on a division of the spectrum: the smoother contracts the high-frequency error fast, while the restriction/prolongation between rediscretized levels map the low-frequency subspace onto the high-frequency one of the next coarser level; the V-cycle thus contracts the whole spectrum per cycle, at a rate independent of $N$. The V-cycle is only an approximate inverse, so it is wrapped in a Krylov method: $\mathrm{BiCGSTAB}(A,M^{-1})$ drives the residual to tolerance, robust to the inexactness.

> **Remark (all policy).** The sweep counts, the cycle shape, the tolerance, the float32/float64 split are all parameters of the policy, none in $(A,b)$. Hence Claim 6.1: $u$ is fixed by $(A,b)$ to the tolerance, independent of the policy. And each $A_\ell$ is matrix-free and geometrically rediscretized, so the solver never assembles a matrix. This whole elaborate machine is one point on the solver axis, and the $u$ it produces is the same any correct solver would.

## 6.4 Ohm's Law and $E_\parallel$

Of the three field equations, Ohm's is the special one, for it sits at the hinge of the causal chain of Chapter 4. Recall §4.2: total RHS = pre-dynamic (static + collision) + induction; induction needs $E_\parallel$; $E_\parallel$ is solved from Ohm's law, whose source is the pre-dynamic RHS. So Ohm's solve comes after the pre-dynamic part and before induction.

> **Definition 6.5 (Ohm equation).** Ohm is the instance of Definition 6.3 with `FieldEquationKind = "ohm"`: $A_{\mathrm{ohm}}\,u=b_{\mathrm{ohm}}$, $u=E_\parallel$. Its coefficient $\lambda_{\mathrm{ohm}}$ and source $b_{\mathrm{ohm}}$ are assembled from the pre-dynamic RHS $\mathcal{L}_{\mathrm{pre}}(f)$ and $\partial_{v_\parallel}f$ (`build_ohm_inputs_from_distribution`), and solved by the GMG of §6.3. The causal chain is thereby realized:
> $$\mathcal{L}_{\mathrm{pre}}(f)\ \xrightarrow{\ \text{assemble }b_{\mathrm{ohm}}\ }\ \text{source}\ \xrightarrow{\ A_{\mathrm{ohm}}^{-1}\ }\ E_\parallel\ \xrightarrow{\ \Gamma\ }\ \mathcal{L}_{\mathrm{ind}}.$$

The **shape** of the Ohm equation is just that of §6.2; what is distinctive is the **source**.

> **Remark (the §2.3 correction restated).** $E_\parallel$ is the solution of this generalized Ohm's law, not the algebraic $-\partial_\parallel\phi-\partial_t A_\parallel$. The latter is the physical origin, the former the actual determination. Physically the law expresses the parallel force/current balance that fixes $E_\parallel$ — the inductive closure of the electromagnetic problem.

> **Remark (communication).** Assembling the source carries reductions ($M$, a partial trace along velocity and species, a cross-axis reduction if sharded); the solve acts on the configuration mesh and consumes the gathered field through the `RuntimeShardContext`. These are the gather and reduction of §4.3 and §5.3 in their field-solve guise.

Once $E_\parallel$ is solved, the induction term is ready and the total RHS complete. Over the chapter as a whole: the field solve is the one arc of the loop that **steps outside $\mathbf{Phys}$** — not a kinetic morphism of Chapter 4, but, through the $M$–solve–$\Gamma$ factoring of §6.1, another kind of operator on the solver axis. The right-hand side is now complete; to lower it is the work of Chapter 7.
