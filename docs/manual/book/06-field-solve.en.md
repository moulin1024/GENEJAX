# Chapter 6 · Field Solve

> This chapter integrates the User and Theory manuals: plain language leads the way, and definitions and theorems crystallize where they should.

## 6.1 Fields Are Made by the Particles: the Coupling

Chapter 2 said the fields are made by the particles; Chapter 4 said $E_\parallel$ does not fall from the sky but is solved for. This chapter puts that loop on the table. The fields are not independent inputs: they are determined self-consistently by $f$. At each timestep the fields are computed from the current $f$, then enter the kinetic terms that advance $f$. To see it clearly, take it in two directions — which are exactly the two maps fixed by the loss of dimensions of §2.3.

> **Definition 6.1 (Moment map, downward).** $M:\mathcal{V}_{\text{dist}}\to\mathcal{V}_{\text{fields}}$ takes the (weighted) partial trace along the velocity factors and the species factor, yielding a configuration-space source such as the charge density $\sum_s q_s\int f_s\,\mathrm{d}v$. In the code, `reduce_species_velocity` with `velocity_area_weights`. It drops five dimensions to three, landing in $\mathcal{V}_{\text{fields}}$.

> **Definition 6.2 (Lift map, upward).** $\Gamma:\mathcal{V}_{\text{fields}}\to\mathrm{End}(\mathcal{V}_{\text{dist}})$ carries a field to a coefficient acting on the distribution — by the gyroaverage (the ring of §2.2 feels not the field at a point but the average around its ring) and a broadcast over velocity and species, lifting it back to five dimensions.

So the coupling is $M$, the field solve, and $\Gamma$ in succession: $f\xrightarrow{M}\text{source}\to\text{solve}\to\text{field}\xrightarrow{\Gamma}$ acting back on $f$.

> **Remark (stepping outside $\mathbf{Phys}$).** This coupling is not a morphism $\mathcal{S}\to\mathcal{S}$ within $\mathbf{Phys}$, but a **factoring through the lower-dimensional $\mathcal{V}_{\text{fields}}$ and a solve**. This is why the field solve is a chapter and an operator of its own, not a $\mathcal{S}\to\mathcal{S}$ RHS term of Chapter 4. In the code, `field_solver/ohm/kinetic_adapter` and `inputs/builders` realize $M$ and the source assembly.

The causal chain $\mathcal{L}_{\mathrm{pre}}\to E_\parallel\to\mathcal{L}_{\mathrm{ind}}$ of Chapter 4 is one arc of this loop: $E_\parallel$ is made in this chapter. §6.2 gives what the solve solves, §6.3 its algebraic multigrid policy (HYPRE BoomerAMG on a single-layer mesh), §6.4 the Ohm's law that closes the loop.

## 6.2 The Field Equation as a Fixed Point

Section 6.1 said: source down, solve, field up. Now the solve. What equation? At bottom, an **elliptic equation** on the poloidal plane — close kin to Poisson's. Given a source $b$, find the field $u$ with $A\,u=b$.

> **Definition 6.3 (Field equation, matrix-free).** A field equation is a linear operator $A$ on $\mathcal{V}_{\text{fields}}$ of conservative variable-coefficient elliptic (Helmholtz) form, $A=-\nabla\!\cdot\!(c\,\nabla\,\cdot\,)+\lambda$, realized on the poloidal mesh as a five-point stencil with coefficients $(\text{co},\text{xi},\lambda)$. It is **matrix-free**: only the action $u\mapsto A\,u$ is computed (`field_matvec_batched`), never the matrix. The field is the solution $u=A^{-1}b$ of $A\,u=b$, with $b$ assembled from $M(f)$.

Matrix-free is worth dwelling on: $A$ is a vast matrix — one row per mesh node, nodes in the thousands — and you never build it; all you need is to apply it, and to apply a five-point stencil is just a weighted sum of each node with its neighbours, cheap and local. "The operator lives as an action $u\mapsto A\,u$, not a heap of stored numbers." The code realizes this form in three instances — `quasineutrality` ($\to\phi$), `ampere` ($\to A_\parallel,B_\parallel$), `ohm` ($\to E_\parallel$) — of one shape, differing only in $(\text{co},\text{xi},\lambda,b)$. The solution is a **fixed point**: the $u$ for which $A\,u=b$.

> **Theorem 6.1 (Claim 6.1: solver orthogonal to equation).** The equation fixes $(A,b)$, and hence $u$; the inversion $A^{-1}$ is realized by a solver policy (§6.3) parameterized by tolerances, sweep counts, precision, none of which belong to $(A,b)$. Changing the policy changes neither $(A,b)$ nor $u$, beyond a solve tolerance. Error: the solve tolerance.

This is the "solver" axis of the design: $A$ the operator, HYPRE PCG/BoomerAMG (or the banded direct oracle) the policy, the product not enumerated, the policy applied uniformly to any $A$ — exactly isomorphic to Chapter 1's avoidance of an operator $\times$ solver product, the objects here elliptic rather than kinetic.

## 6.3 Algebraic Multigrid on a Single-Layer Mesh (HYPRE BoomerAMG)

How is $A\,u=b$ solved? On a complex diverted tokamak poloidal mesh (with X-points, divertor legs, and target masks), building and maintaining a geometric hierarchy of coarse grids and restriction/prolongation operators couples mesh generation tightly to the linear solver. Instead, GeneJAX keeps a **single-layer mesh** (`mesh_lvl_001`) and delegates multigrid coarsening to **algebraic multigrid** — HYPRE's PCG + BoomerAMG bound via XLA FFI (with a SciPy/JAX banded direct solver retained as an exact small-mesh verification oracle).

> **Definition 6.4 (HYPRE solver policy).** From the single-layer discrete operator $A$ (`field_solver/equations`), assemble the compressed CSR stencil once per geometry/coefficient update and solve $A\,u=b$ via $\mathrm{PCG}(A,\,M_{\mathrm{BoomerAMG}}^{-1})$ through the XLA FFI backend (`genejax.backend.jax.hypre`), supporting both GPU-direct (CUDA + cuSPARSE/HYPRE) and CPU execution, with multi-rank IJ assembly when RZ-partitioned.

Because BoomerAMG constructs its coarse-grid hierarchy algebraically from the operator entries of $A$, the mesh artifact carries only the fine poloidal layer (`mesh_lvl_001`) with zero multi-level coarsening metadata, while preserving $O(N)$ multigrid convergence across complex diverted geometries.

> **Remark (all policy).** Tolerances, iteration limits, BoomerAMG coarsening/smoother settings, warm starts, and GPU-direct vs CPU worker placement (`HyprePolicy`) are all parameters of the solver policy, none in $(A,b)$. Hence Claim 6.1: $u$ is fixed by $(A,b)$ to the solve tolerance, independent of whether HYPRE or the direct oracle computes $A^{-1}b$. Guarded by `test_hypre_field_solver.py`.

## 6.4 Ohm's Law and $E_\parallel$

Of the three field equations, Ohm's is the special one, for it sits at the hinge of the causal chain of Chapter 4. Recall §4.2: total RHS = pre-dynamic (static + collision) + induction; induction needs $E_\parallel$; $E_\parallel$ is solved from Ohm's law, whose source is the pre-dynamic RHS. So Ohm's solve comes after the pre-dynamic part and before induction.

> **Definition 6.5 (Ohm equation).** Ohm is the instance of Definition 6.3 with `FieldEquationKind = "ohm"`: $A_{\mathrm{ohm}}\,u=b_{\mathrm{ohm}}$, $u=E_\parallel$. Its coefficient $\lambda_{\mathrm{ohm}}$ and source $b_{\mathrm{ohm}}$ are assembled from the pre-dynamic RHS $\mathcal{L}_{\mathrm{pre}}(f)$ and $\partial_{v_\parallel}f$ (`build_ohm_inputs_from_distribution` / fused Pallas-Triton Ohm pass), and solved by the HYPRE policy of §6.3 (or the direct oracle). The causal chain is thereby realized:
> $$\mathcal{L}_{\mathrm{pre}}(f)\ \xrightarrow{\ \text{assemble }b_{\mathrm{ohm}}\ }\ \text{source}\ \xrightarrow{\ A_{\mathrm{ohm}}^{-1}\ }\ E_\parallel\ \xrightarrow{\ \Gamma\ }\ \mathcal{L}_{\mathrm{ind}}.$$

The **shape** of the Ohm equation is just that of §6.2; what is distinctive is the **source**.

> **Remark (the §2.3 correction restated).** $E_\parallel$ is the solution of this generalized Ohm's law, not the algebraic $-\partial_\parallel\phi-\partial_t A_\parallel$. The latter is the physical origin, the former the actual determination. Physically the law expresses the parallel force/current balance that fixes $E_\parallel$ — the inductive closure of the electromagnetic problem.

> **Remark (communication).** Assembling the source carries reductions ($M$, a partial trace along velocity and species, a cross-axis reduction if sharded); the solve acts on the configuration mesh and consumes the gathered field through the `RuntimeShardContext`. These are the gather and reduction of §4.3 and §5.3 in their field-solve guise.

Once $E_\parallel$ is solved, the induction term is ready and the total RHS complete. Over the chapter as a whole: the field solve is the one arc of the loop that **steps outside $\mathbf{Phys}$** — not a kinetic morphism of Chapter 4, but, through the $M$–solve–$\Gamma$ factoring of §6.1, another kind of operator on the solver axis. The right-hand side is now complete; to lower it is the work of Chapter 7.
