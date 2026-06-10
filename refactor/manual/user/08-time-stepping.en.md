# Chapter 8 · Time Stepping

> Mirror: [Theory §8](../theory/08-time-stepping.en.md)

## 8.1 What One Step Does

The lowered operator (Chapter 7) gives us one thing: for any state, the right-hand side — the time derivative $\partial f/\partial t$. One step integrates that derivative forward by a $\mathrm{d}t$, carrying $\text{state}_n$ to $\text{state}_{n+1}$.

The simplest integrator is forward Euler: $\text{state}_{n+1}=\text{state}_n+\mathrm{d}t\cdot\text{RHS}(\text{state}_n)$ — evaluate the derivative once, take a step. But it is only first-order accurate; the program uses Runge–Kutta (§8.2) for higher accuracy.

So what does a single **stage** do? Two things, joined. First it **builds the inputs for that stage** at some intermediate state (`stage_input_builder`) — and this step includes solving the fields for that state: the apparatus of Chapter 6, with $E_\parallel$ obtained from Ohm's law. Then it **evaluates the complete right-hand side** (`stage_evaluator`) — assembling the three terms of Chapter 4 into their total. So a stage is (build inputs, field solve included) → (evaluate total RHS). In the code, `build_stage_term` wraps these two into a single `term(t, state, args, stage_index)`.

One thing to make plain: **pure, no mutation in place.** Each step produces a **new** state; $\text{state}_n$ is not touched, not by a hair. The line `state = step_result.state` in the code rebinds the name to the new state; it does not scribble over the old one in place. This is the purity spoken of before — and it is exactly what lets the functoriality (§7.2) and naturality (§7.3) of Chapter 7 hold at the stepping level: a step that overwrote the state in place would render "reshard then advance equals advance then reshard" meaningless.

Onward: §8.2 is how the RK stages combine, and §8.3 is why the stepper (how you integrate) and the operator (what you integrate) can be cleanly pulled apart.

## 8.2 Runge–Kutta: Stages and Affine Combination

Runge–Kutta in a sentence: instead of evaluating the derivative once, as Euler does, evaluate it at a few cleverly chosen points within the interval, and combine the results with cleverly chosen weights so that the errors cancel to higher order. Classical RK4 uses four stages and reaches fourth-order accuracy.

This recipe is a **Butcher tableau** — no more than two lists of numbers: the **nodes** (where in the interval to sample: $0,\tfrac12,\tfrac12,1$) and the **weights** (how much each stage counts: $\tfrac16,\tfrac13,\tfrac13,\tfrac16$). These two lists are the whole identity of the stepper — pure numbers, not a trace of physics.

The march goes like this: $k_1$ is the RHS at the start; $k_2$ is the RHS at the midpoint, reached by a half-step of $k_1$; $k_3$ is again the RHS at the midpoint, by a half-step of $k_2$; $k_4$ is the RHS at the end, by a full step of $k_3$. Then

$$
y_{n+1}=y_0+\mathrm{d}t\left(\tfrac16 k_1+\tfrac13 k_2+\tfrac13 k_3+\tfrac16 k_4\right).
$$

Every state here is an **affine combination** — $y_0$ plus some scaled derivative.

Who owns that plus sign? `state_update`. The integrator does **not** know what a state is (distribution + fields + scalars); it knows only "add this much of this derivative to this state." That "how to add" is injected as `state_update`. So the tableau is the numbers, `state_update` is the state algebra, and `term` is the physics — three clean pieces.

This is what ties back to Chapter 7. The whole step, start to finish, is affine combinations — scale a derivative, add it to a state. And lowering is linear (§7.2, additivity). So lowering passes through these combinations untouched: advance the lowered stages, or lower the advanced result — the same. It is precisely because the entire stepper is built only from the operations lowering respects that it inherits, for free, the functoriality (§7.2) and naturality (§7.3) of Chapter 7. The Butcher numbers, carrying neither physics nor layout, pass straight through.

## 8.3 Decoupling: Stepper and Term

The last piece: the stepper and the operator come cleanly apart. Section 8.3 says why.

Look at how a step is called: `step(term, y0, t0, dt, args, state_update, tableau)`. The stepper takes `term` as an **argument**. It never looks inside `term` — at each stage, it only **calls** it. And the operator side hands in the `term` (built from `stage_input_builder` and `stage_evaluator`); the stepper side hands in the `tableau` (the numbers). Two independent injections.

So you may swap one without the other. Want a different time integrator — a different tableau, or an implicit method? Hand in a different stepper, and the operator code does not change a line. Want different physics — a new term, a different field equation? Hand in a different `term`, and the stepper does not change a line. This is the "stepper" axis of the design (operator × solver × sharding × stepper × diagnostics): you add a point on the stepper axis without touching the others.

And it is the cleanest kind of separation: the stepper is generic in the `term` (it works for any term, because it never inspects one), and the `term` is generic in the stepper (it neither knows nor cares which tableau will drive it). Neither knows the other's internals; they meet only through the calling convention.

> **Promise (Claim 8.1):** the time integrator and the RHS term it integrates are decoupled — change the stepper and the operator is unchanged, change the operator and the stepper is unchanged. Error: exact (structural). It is guarded by `test_timestep_rk_contract`.

Chapter 8 closes here. With a stepper in hand, the lowered operator can be advanced in time: $\text{state}_n\to\text{state}_{n+1}$, purely, and with the stepper inheriting, for free, the guarantees of the spine (§8.2). What remains is to run this step in a loop, and to watch it run — the runtime and its observers, Chapter 9.
