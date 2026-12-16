# Chapter 8 · Time Stepping

> This chapter integrates the User and Theory manuals: plain language leads the way, and definitions and theorems crystallize where they should.

## 8.1 What One Step Does

The lowered operator (Chapter 7) gives us one thing: for any state, the right-hand side — the time derivative $\partial f/\partial t$. One step integrates that derivative forward by a $\mathrm{d}t$, carrying $\text{state}_n$ to $\text{state}_{n+1}$. The simplest integrator is forward Euler, $\text{state}_{n+1}=\text{state}_n+\mathrm{d}t\cdot\text{RHS}(\text{state}_n)$; but it is only first-order accurate, and the program uses Runge–Kutta (§8.2) for higher accuracy. What does a single **stage** do? Two things joined: it **builds the inputs** at some intermediate state (and this includes solving the fields for that state — Chapter 6, $E_\parallel$ from Ohm's law), then **evaluates the complete RHS** (assembling the three terms of Chapter 4).

> **Definition 8.1 (Stage).** $\mathrm{stage}=\mathrm{eval}\circ\mathrm{build}$, where $\mathrm{build}$ (`stage_input_builder`) assembles the stage inputs at $(t,y)$ — including the Chapter 6 field solve — and $\mathrm{eval}$ (`stage_evaluator`) assembles the total RHS by the additivity of Chapter 4. In the code, `build_stage_term` wraps the two into $\mathrm{term}(t,y,\text{args};\text{stage\_index})$.

> **Remark (purity and linear buffer ownership).** Semantically, each step produces a **new** state (`state = step_result.state`) without observable aliasing. To fit full-tokamak 5D distributions inside GPU HBM, the low-storage integrators (`BoundedRkRunner`, 2N `FeLsrk54Runner`, and optional pinned-host residual offloading) realize this with **linear / affine buffer ownership**: JAX `donate_argnums` transfers ownership of the consumed input buffer to the next state, and `run_steps` enforces `consumes_distribution=True` (rejecting history retention so no caller can read a donated handle). Because the consumed handle is never aliased, functoriality (§7.2) and naturality (§7.3) hold identically to strict immutability.

## 8.2 Runge–Kutta: Stages and Affine Combination

Runge–Kutta in a sentence: instead of one derivative evaluation, take several at cleverly chosen points and combine them with cleverly chosen weights so the errors cancel to higher order. The recipe is a **Butcher tableau** — two lists of numbers: the nodes (where to sample) and the weights (how much each stage counts). These two lists are the whole identity of the stepper — pure numbers, not a trace of physics.

> **Definition 8.2 (RK step).** Given nodes $(c_i)$ and weights $(b_i)$, one step is
> $$k_i=A_\Lambda(y^{(i)}),\quad y^{(1)}=y_0,\quad y^{(i)}=y_0+c_i\,\mathrm{d}t\,k_{i-1}\ (i\ge 2),\qquad y_{n+1}=y_0+\sum_i b_i\,\mathrm{d}t\,k_i.$$
> The affine algebra $(y,k,\text{coeff})\mapsto y+\text{coeff}\cdot k$ is owned by `state_update` and injected, so the integrator is ignorant of the structure of the state. Classical RK4: $(c_i)=(0,\tfrac12,\tfrac12,1)$, $(b_i)=(\tfrac16,\tfrac13,\tfrac13,\tfrac16)$.

The march: $k_1$ is the RHS at the start; $k_2$ the RHS at the midpoint, reached by a half-step of $k_1$; $k_3$ again the midpoint, by a half-step of $k_2$; $k_4$ the end, by a full step of $k_3$. Every state here is an affine combination — $y_0$ plus a scaled derivative. Who owns that plus sign? `state_update`: the integrator does not know what a state is (distribution + fields + scalars), only "add this much of this derivative to this state." So the tableau is the numbers, `state_update` the state algebra, `term` the physics — three clean pieces.

> **Remark (affine $\Rightarrow$ commutes with lowering).** Every state and accumulation in a step is an affine combination of states and derivatives. Lowering is linear (§7.2, additivity), so it commutes with affine combination: the $\Phi_{\mathrm{d}t}^\Lambda$ built from the lowered $A_\Lambda$ equals the lowering of $\Phi_{\mathrm{d}t}$ as a whole. The stepper therefore **inherits, for free**, the functoriality (§7.2) and naturality (§7.3) of lowering. The Butcher numbers carry neither physics nor layout and pass straight through. This is why the stepper lies within the spine rather than standing apart from it.

## 8.3 Decoupling: Stepper and Term

The last piece: the stepper and the operator come cleanly apart. Look at how a step is called: `step(term, y0, t0, dt, args, state_update, tableau)`. The stepper takes `term` as an **argument**; it never looks inside, at each stage only **calling** it. The operator side hands in the `term`, the stepper side the `tableau` — two independent injections.

> **Theorem 8.1 (Claim 8.1: stepper–term decoupling).** The stepper is a higher-order map $S$, defined **parametrically** in the lowered stage bundle: `RK4Integrator`, `FERK4Integrator`, and `FeLsrk54Integrator` (`timestep/integrators.py`) depend only on the `LoweredStageBundle` protocol (`backend/stage_bundle.py`), inspecting no internal backend or operator structure. Hence stepper and term are orthogonal — changing the integrator (RK4, FERK4, FE-LSRK54) leaves the operator fixed, and changing the operator leaves the integrators fixed. Error: exact (structural). Guarded by `test_timestep_rk_stage_integration`, `test_integrators_and_observers`, and `formal/Formal/TimeIntegration.lean`.

> **Remark (parametricity, i.e. "a functor on terms").** The stepper's ignorance of the term's internals is parametricity — a construction uniform in the term; this is the precise content of the informal "functor on terms." The functoriality that matters operationally — that lowering passes through the stepper — was established in §8.2. Together: the stepper is the design's "stepper" axis; adding a stepper (a tableau, or an implicit scheme through a different step) touches no operator, and adding an operator touches no stepper.

So you may swap one without the other: a different integrator, and the operator code does not change a line; different physics, and the stepper does not change a line.

Chapter 8 closes here. With a stepper, the lowered operator can be advanced in time — $\text{state}_n\to\text{state}_{n+1}$, purely, the stepper inheriting the guarantees of the spine (§8.2). What remains is to run this step in a loop and to watch it run — the runtime and its observers, Chapter 9.
