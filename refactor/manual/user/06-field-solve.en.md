# Chapter 6 · Field Solve

> Mirror: [Theory §6](../theory/06-field-solve.en.md)

## 6.1 Fields Are Made by the Particles: the Coupling

Chapter 2 said the fields are made by the particles; Chapter 4 said $E_\parallel$ does not fall from the sky but is solved for. This chapter puts that loop on the table.

The fields are not independent inputs. They are determined self-consistently by the distribution function $f$: at each timestep, the fields are first computed from the current $f$, and the fields then enter the kinetic terms that advance $f$. A closed loop. To see it clearly, take it in two directions.

**Downward: moments.** From $f$ to the fields runs by taking moments. A moment is an integral over velocity and a sum over species — the charge density, say, $\sum_s q_s\int f_s\,\mathrm{d}v$. That quantity is the **source** of the field equation. In the code this is `reduce_species_velocity` together with `velocity_area_weights` (the quadrature weights of velocity space). It is exactly the "partial trace along the velocity factors" of §2.3: it sums away the velocity and species axes, dropping from the five-dimensional $\mathcal{V}_{\text{dist}}$ to the three-dimensional $\mathcal{V}_{\text{fields}}$.

**Upward: gyroaverage and broadcast.** Conversely, the solved field must be fed back to the kinetic terms (static Vlasov reads $\phi/A_\parallel/B_\parallel$, induction reads $E_\parallel$). But a field is a three-dimensional function on configuration space, and it must act on the five-dimensional $f$. How do they meet? Recall the charged ring of §2.2: a particle feels not the field at one point but the average around its ring — that is the gyroaverage; broadcast this configuration-space quantity over velocity and species, and it is lifted back to five dimensions.

So the adapter has two halves: downward, the moments ($\mathcal{V}_{\text{dist}}\to\mathcal{V}_{\text{fields}}$); upward, gyroaverage and broadcast ($\mathcal{V}_{\text{fields}}$ lifted to act on $\mathcal{V}_{\text{dist}}$). The field solve sits between them: source (down) → solve → field (up).

The causal chain of Chapter 4 is one arc of this loop: pre-dynamic RHS → assemble the Ohm source → solve for $E_\parallel$ → induction term. $E_\parallel$ is made, here, in this chapter.

The chapter goes on: §6.2 makes plain what the field solve actually solves (a fixed point: given a source, find the field), §6.3 is the geometric multigrid that solves it, and §6.4 is the Ohm's law that closes the dynamic loop by solving for $E_\parallel$.

## 6.2 The Field Equation as a Fixed Point

Section 6.1 said: source down, solve, field up. Now look at the solve in the middle. What equation is being solved?

The field equation is, at bottom, an **elliptic equation** on the poloidal plane — close kin to Poisson's equation. Given a source $b$ (the charge density, say, from the moments), find the field $u$ such that $A\,u=b$. Here $A$ is a differential operator, roughly "minus the divergence of (a coefficient times the gradient), plus a possible mass term," that is $A=-\nabla\!\cdot\!(c\,\nabla)+\lambda$. In the code $A$ is a five-point stencil on the R-Z mesh: the value of $A\,u$ at each node is a weighted sum of $u$ at that node and its four neighbours, with coefficients (`co`, `xi`, `lambda`) set by the geometry and the particular equation.

Here is a thing worth dwelling on: **matrix-free**. $A$ is a vast matrix — one row per mesh node, nodes in the thousands upon thousands. You never build it. All you ever need is to **apply** it: given $u$, produce $A\,u$. And to apply a five-point stencil is just a weighted sum of each node with its neighbours — cheap, local, with no giant matrix in memory. `field_matvec_batched` does exactly this. "Matrix-free" means the operator lives as an action, $u\mapsto A\,u$, not as a heap of stored numbers.

The solution is a **fixed point**: the $u$ for which $A\,u$ equals $b$. To solve is to find it.

And here is the design point (Claim 6.1). The equation — $A$ and $b$ — is the physics. How you find the $u$ that solves $A\,u=b$ is a wholly separate question. Use any solver you like; the answer $u$ is the same. So "which equation" and "how to solve it" are two independent axes. The next section, §6.3, gives the solver this program uses (multigrid); but swap it for another and not one thing about $A$, $b$, or $u$ would change — beyond the tolerance you solve to.

The code has three such equations, of one elliptic shape and differing only in coefficients and source: `quasineutrality` (giving $\phi$), `ampere` (giving $A_\parallel$, $B_\parallel$), and `ohm` (giving $E_\parallel$).

> **Promise (Claim 6.1):** the solver is an independent axis of variation; it does not change the equation being solved — change the solver, and $A$, $b$, and the solution $u$ are all unchanged (up to a solve tolerance).

## 6.3 Geometric Multigrid

Section 6.2 left a question: how, in fact, do you solve $A\,u=b$? This program uses geometric multigrid, and it is worth understanding why, for multigrid is one of the genuinely beautiful ideas in numerical computing.

Begin with the simplest solver: relaxation (Jacobi). You guess a $u$ and repeatedly nudge each node toward satisfying its own stencil equation given its neighbours. It works, but slowly — and here is the weak spot. Relaxation is excellent at killing jagged, short-wavelength error: a sharp wrong bump is smoothed away in a few sweeps. But long-wavelength error — a gentle, broad tilt across the whole domain — barely moves. Sweep a thousand times and the smooth part of the error is still sitting there.

The multigrid idea is a trick of perspective. A long-wavelength error that looks gentle on a fine grid looks sharp on a **coarse** grid — for the coarse grid has fewer points, the same broad tilt spans fewer cells, and so appears jagged. So: smooth a few times on the fine grid (kill the jaggies), take what remains — now dominated by smooth error — down to a coarser grid where that smooth error is jagged again, and smooth it there. Recurse all the way down to a tiny grid you can solve almost for free, then carry the corrections back up, smoothing as you go. Down, then up — that is the V-cycle.

The parts, named: the smoother is weighted Jacobi (a few sweeps each way — the code's presweeps/postsweeps default to 2; the coarsest grid gets many, default 10). Restriction carries the fine-grid residual down; prolongation carries the coarse correction back up. The stack of grids is **rediscretized** — $A$ is re-formed on each coarse grid from the geometry, which is just what "geometric" multigrid means.

One last wrapper. The V-cycle is a superb approximate inverse, but not an exact one. So the program runs it as the **preconditioner** inside a Krylov method (BiCGSTAB): BiCGSTAB drives the residual down to the tolerance you asked for, with the V-cycle doing the heavy lifting at each step. (A pragmatic touch: the V-cycle, being an approximation anyway, runs in single precision for speed, while the Krylov iteration keeps double precision for the final accuracy.)

The point that closes the section is this: every dial here — how many sweeps, the shape of the V-cycle, the tolerance, the precision split — belongs to the **solver**, not to the field equation. Not one of them touches $A$ or $b$. This is Claim 6.1 made concrete: this whole elaborate machine is one point on the solver axis, and the field $u$ it produces is the same $u$ any correct solver would produce.

## 6.4 Ohm's Law and $E_\parallel$

Of the three field equations, Ohm's is the special one, for it sits at the hinge of the causal chain of Chapter 4.

Recall §4.2: the total RHS is pre-dynamic (static + collision) plus induction; induction needs $E_\parallel$; and $E_\parallel$ is solved from Ohm's law, whose source is exactly the pre-dynamic RHS. So Ohm's solve is not a solitary one — it comes after the pre-dynamic part and before induction.

The **shape** of the Ohm equation is just that of the two in §6.2 — the same elliptic/Helmholtz $A\,u=b$, solved by the same GMG of §6.3, with $u$ now $E_\parallel$. What is distinctive lies in the **source**: the coefficient `lambda_ohm` and the right-hand side `b_ohm` are assembled from the pre-dynamic RHS and $\partial f/\partial v_\parallel$ (`build_ohm_inputs_from_distribution`). This makes good on the correction of §2.3: $E_\parallel$ is not assembled algebraically from $-\partial_\parallel\phi-\partial_t A_\parallel$; that is its physical origin, while its actual **determination** is the solving of this generalized Ohm's law. Physically the law expresses the parallel force/current balance that fixes $E_\parallel$ — the inductive closure of the electromagnetic problem.

The communication side closes here too. Assembling the source takes moments — sums over velocity and species, which are reductions if those axes are cut; and the solve itself runs on the configuration mesh and consumes the gathered field. These are exactly the gather and reduction of §4.3 and §5.3, in their field-solve guise, carried with the layout through the `RuntimeShardContext`.

Once $E_\parallel$ is solved, the induction term is ready and the total RHS is complete. Looking back over the chapter: the field solve is the one arc of this loop that **steps outside $\mathbf{Phys}$** — it is not a kinetic operator $\mathcal{S}\to\mathcal{S}$ of Chapter 4, but, through the moment–solve–lift factoring of §6.1, another kind of operator lying on a different axis (the solver). The right-hand side is now whole; to lower it is the work of Chapter 7.
