# Chapter 2 · State and Model

> This chapter integrates the User and Theory manuals: plain language leads the way, and definitions and theorems crystallize where they should.

## 2.1 Model versus State

To get clear about the state, you first have to separate it from something else: the model.

Split the system you mean to simulate into two halves. One half does not move in time: what the device looks like, which species make up the plasma, how large the velocity space is and how finely it is divided, the order of the finite differences. Once settled, these do not change for the rest of a run — they set the stage but never step onto it. The other half changes at every instant: the distribution function right now, the fields right now, and the few numbers tracking which step we are on and where the physical time has reached. What the timestep pushes forward is this second half. A fitting image: the model is the stage with its fixed scenery, the state the actors' positions at one passing instant; change the play and the scenery is rebuilt, but once the play begins the scenery holds still and only the actors move.

Yet "the model sits beside the state" is not the sharpest way to put the distinction. The model is not merely placed alongside the state — it **determines the very space the state inhabits**. To see this, think what an operator is: a map $\mathcal{S}\to\mathcal{S}$, carrying one point of the space to another. But to carry "a point" to "another point," the space $\mathcal{S}$ must first be fixed, before any operator can be spoken of. What fixes it is the model.

> **Definition 2.1 (Model and state).** The half that does not change in time is the **model** $M$; it is the datum that fixes the state space — geometry, the range and resolution of the velocity grid, species, the order of the finite differences. It furnishes the object,
> $$M\;\longmapsto\;\mathcal{S}(M),$$
> while the dynamics live among its endomorphisms, $[\![\mathsf{op}]\!]\in\mathrm{End}(\mathcal{S}(M))$. The half that changes is the **state**, an element of $\mathcal{S}(M)$.

This reads off the different standing of the two: the state is a point of $\mathcal{S}(M)$ moving along a trajectory; the model is the datum that parametrizes the object of the category — not acted upon by the dynamics, but the precondition for them to be defined at all.

> **Remark (the constant of the trajectory).** Along any trajectory in time the state changes and the model does not — the model is the constant of that trajectory. This is the precise version of the stage image: the scenery (the model) defines the space of the performance, and itself takes no part in it.

In the code these two halves each have a name, and the order "first fix the space, then let a point move in it" is plain. The unchanging half is `StaticModel`: the step from `CaseSpec` to `StaticModel` does just this — "given the inputs, fix the object $\mathcal{S}(M)$"; it solves no equation itself and chooses no backend. The changing half is `DynamicState`: a point moving, one after another, upon that object, holding the distribution function, the fields, and the scalars of time and step. So a run, said plainly, comes to this: first build the one and only `StaticModel` from the inputs, then advance one `DynamicState` after another upon the stage it has set. Of the model there is one; of the state, an unbroken stream.

This unremarkable-looking distinction is the gateway to Claim 2.1. Since an operator is only an endomorphism of $\mathcal{S}(M)$, it knows by birth nothing but the physical structure $M$ gives it, and no execution-level datum — those belong to $\mathbf{Lay}$ and $\mathbf{Exec}$, which we meet later, and have nothing to do with how $\mathcal{S}(M)$ is defined. §2.5 makes this a theorem; here we only lay the root: the model fixes the physical object, not how it is represented.

## 2.2 The Distribution Function and Its Phase Space

The heaviest thing in the state is the distribution function. The question it answers is plain: how many particles of a given kind are there, at a given place, moving with a given velocity. Without simplification this is a function on six-dimensional phase space — three for position, three for velocity. A six-dimensional function is heavy to carry. But a plasma in a strong magnetic field permits one rather beautiful simplification, and it is exactly this that gives gyrokinetics its name and its means of going on.

The physical picture is worth a look. In the strong field of a tokamak a charged particle does not fly freely; it whirls rapidly about a field line, tracing a tight spiral. The whirling is fast; what is slow, and what matters, is how the centre of the spiral — the guiding centre — drifts along the field and across it. Gyrokinetics averages the fast whirling away, replacing the rapidly spinning point with a slowly drifting charged ring. Six dimensions collapse to five: the three of position remain, and of velocity only two — the speed along the field $v_\parallel$, and the magnetic moment $\mu$, which is proportional to the perpendicular energy of the whirling and is, in this approximation, a conserved adiabatic invariant. The gyrophase — where on the ring the particle is at this instant — has been averaged out, and appears among the arguments of $f$ no more.

After the reduction, $f$ is a function of five arguments, which become the five axes of the `distribution` array. And once it is an array, a structure surfaces: the five axes are independent directions, and the array is their tensor product.

> **Definition 2.2 (Distribution space).** Once discretized, the space holding the distribution function is a tensor product of five single-axis spaces,
> $$\mathcal{V}_{\text{dist}}\;\cong\;\mathbb{R}^{N_\varphi}\otimes\mathbb{R}^{N_{\mathrm{sp}}}\otimes\mathbb{R}^{N_{\mathrm{mesh}}}\otimes\mathbb{R}^{N_{v_\parallel}}\otimes\mathbb{R}^{N_\mu},$$
> the five factors being the axes of `distribution`: `phi` (toroidal angle, periodic), `species`, `mesh` (the computational nodes of the poloidal cross-section), `v_parallel`, `mu`.

These five axes are best understood in three groups. The configuration space takes three dimensions: `mesh` — the R–Z grid of the previous chapter, running from core to scrape-off layer, flattened into an unstructured string of points, hence one axis and not two — and `phi`, the toroidal angle, joined end to end and periodic; together they fill the real three-dimensional space. The velocity space takes two, $v_\parallel$ and $\mu$. The last group is the single axis `species`, a label separating electrons, ions, and the rest.

This tensor product is the most important structure of the chapter — indeed of the whole second half of the book — and it carries two meanings, neither of them mere tidiness.

The first: the five factors are not of one temper. The notation puts them on an equal footing, but the structure they bear differs widely. `mesh` and `phi` carry a differential structure (the parallel gradient is built on them, Chapter 5); $v_\parallel$ too (the parallel acceleration); $\mu$ carries no derivative at all, indexing a family of decoupled fibres; `species` is a finite label, on which operators are block-structured, the blocks coupled only by collisions and the fields. So the morphisms of $\mathbf{Phys}$ are not just any linear maps on the tensor product, but those that **respect** this factor structure: local in mesh and $\varphi$, differential in $v_\parallel$, diagonal in $\mu$, block in species. Chapter 4 will write "respecting the factor structure" as the support $\sigma$.

> **Remark (independence of the factors).** The second, deeper meaning: this tensor product is the very handle that $\pi_\Lambda$ and $\mathbf{Lay}$ take hold of in the next chapter. A layout decides, factor by factor, whether an axis is cut, into how many pieces, and where placed. Because the five factors are independent, the decision on one does not disturb the others. This independence is the seed of the theorem of Chapter 7, "operator $\times$ layout is a sum, not a product" — the physical structure separates along these factors, the execution choices along the same factors, and the two meet only at lowering. This section plants the seed; Chapter 3 lets it take root, and Chapter 7 brings it to fruit.

## 2.3 The Fields

The distribution function is the heaviest part of the state, but the particles do not drift through a vacuum — they drift through electromagnetic fields, which are in turn produced by the particles themselves. So the state must carry fields as well.

One naming trap, removed before it bites. In the code a field called `phi` means the electrostatic potential, while the toroidal-angle axis of the last section is also called `phi`. These are unrelated. In the mathematical notation the toroidal angle is $\varphi$ and the electrostatic potential is $\phi$; in code, read it from context.

There are four fields, each with its part. $\phi$ is the lead: its perpendicular gradient gives the $E\times B$ drift that pushes the charged rings across the field — the main turbulent drive. $A_\parallel$ lets the magnetic field itself flutter: a change of the parallel vector potential bends the field lines, the electromagnetic half of the problem. $B_\parallel$ is the compressional magnetic perturbation, important when the plasma pressure ($\beta$) is high, and often dropped at low $\beta$.

$E_\parallel$ accelerates particles along the field, and it is unlike the other three. Physically the parallel electric field can be written $E_\parallel=-\partial_\parallel\phi-\partial_t A_\parallel$, and that time-varying piece $\partial_t A_\parallel$ is where the name "induction" comes from. But this program does not assemble $E_\parallel$ algebraically from that formula — it **solves** for $E_\parallel$ from a generalized Ohm's law (Chapter 6), the law that closes the electromagnetic problem. The $E_\parallel$ so obtained enters the induction term of Chapter 4, accelerating particles along the field.

Where the fields live is very unlike the distribution, and that difference is the point.

> **Definition 2.3 (Field space).** The fields live only on configuration space — no velocity axes, no species axis (a field is a collective quantity shared by all species). Each field component is a function on the configuration grid (toroidal angle × poloidal mesh), and $\mathcal{V}_{\text{fields}}$ is the direct sum of the four components,
> $$\mathcal{V}_{\text{fields}}\;\cong\;\bigoplus_{c\,\in\,\{\phi,\,A_\parallel,\,B_\parallel,\,E_\parallel\}}\big(\mathbb{R}^{N_\varphi}\otimes\mathbb{R}^{N_{\mathrm{mesh}}}\big).$$
> In the code this is `FieldState`, with `phi`, `apar`, `bpar`, `epar`.

Set against $\mathcal{V}_{\text{dist}}$, the difference is immediate: the field space is what remains after dropping the velocity factors and the species factor. Recall the ring of §2.2 — a particle feels not the field at one point but the average around its ring — so a field is far "thinner" than the distribution: five dimensions there, three here.

> **Remark (the loss of dimensions is the coupling).** This loss of dimensions is not bookkeeping; it is the whole essence of the coupling between $f$ and the fields, and it fixes two maps. From $f$ to the fields, integrate out velocity — take moments, a partial trace along the velocity factors. From the fields back to $f$, gyroaverage and broadcast — lift a configuration-space function back over velocity and species. This pair is the seed of Chapter 6's field solve and of the adapter between the kinetic terms and the fields; here we only mark its existence.

The four fields' division of labour also foretells the operators: $\phi$, $A_\parallel$, $B_\parallel$ feed the static Vlasov operator, $E_\parallel$ the dynamic induction term (Chapter 4). And the fields themselves are made by the particles — how they are solved from the distribution is the business of Chapter 6.

## 2.4 Logical Axes and Physical Storage

The previous sections wrote the state space as tensor products and direct sums — already much like array shapes. But here we must stop and separate two layers, because if they are conflated, everything later collapses.

The five axes of `distribution`, and the way the array is stored on a machine, are not the same thing. The five axes are **physical names**: the first is $\varphi$, the second species, then mesh, $v_\parallel$, $\mu$. These names say what each dimension *means*. They do **not** say whether a dimension has been cut in half, which half is on rank 0, or whether the array has already been handed to JAX. Those are matters of storage and layout.

> **Definition 2.4 (Logical axes).** The logical axes of a state array are the names identifying array dimensions with physical factors:
> $$\mathrm{axes}_{f}=(\varphi,\mathrm{species},\mathrm{mesh},v_\parallel,\mu),\qquad \mathrm{axes}_{\mathrm{field}}=(\varphi,\mathrm{mesh}).$$
> A logical axis says what a dimension means, not where it is stored. In the code `StateAxes` records the logical axes, `storage` records whether the array is local / global / backend-owned, and `sharding_layout` records which slice it belongs to. Only the first belongs to the physical interpretation.

An example makes it plain. Suppose a distribution has 16 toroidal planes. On one card a state holds all 16; on two cards, rank 0 holds the first 8 and rank 1 the last 8. In both, the physical distribution is unchanged, and so are the logical axes of `distribution`; only the representation has changed. Fields likewise: a field always lives on `phi × mesh`, but it may be globally visible, or gathered from the ranks for the field solver.

> **Remark (forgetting the representational decoration).** Hence a small but decisive projection, $(\text{array},\text{axes},\text{storage},\Lambda)\mapsto(\text{array},\text{axes})$, which forgets storage and layout and keeps only the physically interpretable axes. Chapter 3 organizes the forgotten part as $\mathbf{Lay}$; here we record only that local arrays, global arrays, and backend arrays are different representations of the same state, not three different physical state spaces. This forgetting shows its full weight in Chapter 7 — it is the ground on which "change the layout, the physics is unchanged" stands.

So read a state in this order: first ask what physical quantity it is, then what logical axes it has, and only then how it is currently stored. The reward is direct: one physical state can be shared by single-process runs, multi-rank runs, the local numpy harness, and a future JAX backend, without inventing a different state definition for each.

## 2.5 Independence from Backend and Coordinate

The root laid throughout the chapter can now be made a theorem. First, plainly, lest it intimidate: it does not mean "a run needs no backend," nor "geometry has no coordinates." It is narrower, and stronger — **the definition of the state and the model does not write backend or coordinate choices into itself.**

The model answers only what is fixed in time: geometry, velocity grid, species, numerical configuration. It does not answer "JAX or another backend," nor "how many cards." The state answers the current distribution, fields, time, step; it may carry layout information so the runtime knows which slice it owns, but that layout is not its identity — forget the layout, and it is the same state. Coordinates likewise: geometry may be input and computed through some coordinate description, but the state space is not bound to a field-aligned system; the true parallel derivative is reconstructed later by operators, field-line maps, and interpolation (Chapter 5). Coordinate choice is about representing geometry and lowering operators, not about the state object.

Take "forget the layout and it is the same state" seriously, and you get this theorem.

> **Theorem 2.1 (Claim 2.1: independence from backend and coordinate).** There is a forgetful functor $U:\mathbf{Exec}\to\mathbf{Phys}$ that forgets, from a laid-out object, its executable kernels, storage, process topology, and device placement, keeping only the identity of *which* $\mathcal{S}(M)$ it represents. Under $U$, the single-process state and the multi-rank state land on the same object of $\mathbf{Phys}$. Error: exact (structural).

> **Proof.** First the backend. The data needed for $M$ to determine $\mathcal{S}(M)$ (§2.1) contain no device, no process index, no collective, no backend array type. A state, as a point of $\mathcal{S}(M)$, consists of the distribution, fields, time scalars, and logical axes; after the §2.4 projection forgets storage and layout, it still has its complete physical interpretation. So backend information is not part of the object of $\mathbf{Phys}$, only execution data attached after lowering. Now coordinates: the model may carry geometry, but does not define the physical state in a field-aligned system — how the parallel derivative is reconstructed from the R-Z-$\varphi$ grid and the field-line maps is the work of operators (Chapter 5), and changing coordinates changes the representation, not $\mathcal{S}(M)$. Both together: under $U$, every execution and coordinate choice is forgotten, leaving the object $\mathcal{S}(M)$ and its logical axes. No numerical approximation is crossed; the equality is exact and structural. $\qquad\blacksquare$

There is one thing to keep distinct from Chapter 1, or a sharp reader will see a contradiction.

> **Remark (how this differs from the missing adjoint of Chapter 1).** What $U$ forgets is representational decoration and object identity, **not** the reconstruction of a continuous state from a discrete array. The bridge carrying discrete values back to the continuous $\mathcal{S}(M)$ is the lossy sampling $\pi_\Lambda$ of Chapter 3, whose inverse does not exist (Chapter 1). The equality here lives at the level of objects, crosses no $\pi_\Lambda$, and so carries no $+O(h^k)$; truncation appears only once Chapter 3 lets $\pi_\Lambda$ act on values. The two do not conflict: one says *which physical object* this is can be told exactly; the other says the *continuous state* cannot be recovered exactly from its samples.

This theorem has a plain guardrail in the code: the `model` and `state` layers may name `sharding` layout descriptions (layout is the external representation imposed in Chapter 3), but they must not import `backend`, `runtime`, `kinetic`, `field_solver`, `timestep`, or `cli` — the layers that perform concrete computation. `test_case_state_model_contract_boundaries` in `test_architecture_layers.py` keeps that line. The test is not a substitute for the theorem but its code-level guardrail: the moment the model layer learns how the backend executes, Claim 2.1 is broken. As long as the line holds, we can change backend, sharding, or field-solver placement without rewriting the definitions of state and model.
