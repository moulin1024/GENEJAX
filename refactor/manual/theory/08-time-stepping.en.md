# Chapter 8 · Time Stepping: a Functor on Terms

> Mirror: [User §8](../user/08-time-stepping.en.md)

## 8.1 What One Step Does

The lowered operator $\Pi_\Lambda(\mathcal{L})$ gives the discrete vector field $A_\Lambda:\mathcal{S}_\Lambda\to\mathcal{S}_\Lambda$ on $\mathcal{S}_\Lambda$ — the right-hand side. One step is the time-discrete flow built from $A_\Lambda$ by an integrator:

$$
\text{state}_{n+1}=\Phi_{\mathrm{d}t}(\text{state}_n).
$$

A stage evaluates $A_\Lambda$ at an intermediate state, and is itself a composite of two steps:

> **Definition 8.1 (Stage).** $\mathrm{stage}=\mathrm{eval}\circ\mathrm{build}$, where $\mathrm{build}$ (`stage_input_builder`) assembles the stage inputs at $(t,y)$ — including the field solve of Chapter 6 that produces $E_\parallel$ — and $\mathrm{eval}$ (`stage_evaluator`) assembles the total RHS by the additivity of Chapter 4. In the code, `build_stage_term` wraps the two into $\mathrm{term}(t,y,\text{args};\text{stage\_index})$.

> **Remark (purity).** $\Phi_{\mathrm{d}t}$ is a pure map $\mathcal{S}_\Lambda\to\mathcal{S}_\Lambda$: the state is rebound, not overwritten in place (`state = step_result.state`). This purity is the precondition for the functoriality of §7.2 and the naturality of §7.3 at the stepping level — a step that overwrote the state in place would render "reshard then advance equals advance then reshard" meaningless.

Section 8.2 gives $\Phi_{\mathrm{d}t}$ as an affine combination of the stages, and §8.3 proves the decoupling of stepper and term (Claim 8.1).

## 8.2 Runge–Kutta: Stages and Affine Combination

An RK step is fixed by a Butcher tableau, whose entire content is two lists of pure numbers — no physics, no layout.

> **Definition 8.2 (RK step).** Given nodes $(c_i)$ and weights $(b_i)$, one step is
> $$k_i=A_\Lambda(y^{(i)}),\quad y^{(1)}=y_0,\quad y^{(i)}=y_0+c_i\,\mathrm{d}t\,k_{i-1}\ (i\ge 2),\qquad y_{n+1}=y_0+\sum_i b_i\,\mathrm{d}t\,k_i.$$
> The affine algebra $(y,k,\text{coeff})\mapsto y+\text{coeff}\cdot k$ is owned by `state_update` and injected, so that the integrator is ignorant of the structure of the state. Classical RK4: $(c_i)=(0,\tfrac12,\tfrac12,1)$, $(b_i)=(\tfrac16,\tfrac13,\tfrac13,\tfrac16)$.

> **Remark (affine $\Rightarrow$ commutes with lowering).** Every state and every accumulation in a step is an affine combination of states and derivatives. Lowering is linear (§7.2, additivity), and so commutes with affine combination: the $\Phi_{\mathrm{d}t}^\Lambda$ built from the lowered $A_\Lambda$ equals the lowering of $\Phi_{\mathrm{d}t}$ as a whole. The stepper therefore **inherits, for free**, the functoriality (§7.2) and naturality (§7.3) of lowering — advancing the lowered stages equals lowering the advanced result. The Butcher numbers $(b_i,c_i)$ carry neither physics nor layout and pass straight through. This is why the stepper lies within the spine rather than standing apart from it.

## 8.3 Decoupling: the Stepper as a Functor on Terms

> **Theorem 8.1 (Claim 8.1: stepper–term decoupling).** The stepper is a higher-order map $S$, defined **parametrically** in the term: $S(\mathrm{term},\text{tableau},\texttt{state\_update})=\Phi_{\mathrm{d}t}$, and $S$ inspects no internal structure of the term. Hence stepper and term are orthogonal — changing the tableau leaves the term fixed, and changing the term leaves the tableau fixed. Error: exact (structural). Guarded by `test_timestep_rk_contract`.

> **Remark (parametricity, i.e. "a functor on terms").** The stepper's ignorance of the term's internals is parametricity — a construction uniform in the term; this is the precise content of the chapter's informal "functor on terms." The functoriality that matters operationally — that lowering passes through the stepper — was established in §8.2 ("affine $\Rightarrow$ commutes with lowering"). Together: the stepper is the design's "stepper" axis; adding a stepper (a tableau, or an implicit scheme realized through a different step) touches no operator, and adding an operator touches no stepper.

The signature `step(term, y0, …, state_update, tableau)` is itself the proof of the decoupling: term and tableau are two independent injections, and the stepper merely calls the term at each stage, never examining it. The operator side hands in the term (`stage_input_builder` + `stage_evaluator`), the stepper side the tableau; the two meet only through the calling convention.

Chapter 8 closes here. With a stepper, $\Phi_{\mathrm{d}t}$ advances the lowered operator purely (§8.1) and inherits the spine (§8.2). Chapter 9 places $\Phi_{\mathrm{d}t}$ within a loop (the run) and attaches observers (the event stream).
