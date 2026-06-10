# Chapter 2 · State and Model

> Mirror: [Theory §2](../theory/02-state-and-model.en.md)

## 2.1 Model versus State

To get clear about the state, you first have to separate it from something else: the model.

Split the system you mean to simulate into two halves. One half does not move in time: what the device looks like, which species make up the plasma, how large the velocity space is and how finely it is divided, the order of the finite differences. Once these are settled, they do not change for the rest of a run — they set the stage but never step onto it. The other half changes at every instant: the distribution function right now, the fields right now, and the few numbers that keep track of which step we are on and where the physical time has reached. What the timestep pushes forward is this second half.

> **Definition 2.1 (Model and state).** The half that does not change in time is called the model; the half that does is called the state. The model is fixed throughout a run; the state is what the timestep pushes along.

In the code these two halves each have a name. The unchanging half is `StaticModel`, holding the geometry, the velocity grid, the species, the numerical configuration — the records settled once and for all; it solves no equation itself and picks no backend. The changing half is `DynamicState`, holding the distribution function, the fields, and the scalars of time and step. A run, said plainly, comes down to this: first build the one and only `StaticModel` from the inputs, then, on the stage it has set, let one `DynamicState` after another be handed forward by the timestep. Of the model there is exactly one; of the state, an unbroken stream.

Why insist on splitting them this way? Because it is the precondition for everything that follows. Only when the description of the physics carries no execution detail that changes with the manner of the run — nothing of "spread over how many cards," "grid cut into how many pieces" — can it be moved, untouched, onto another representation; and that is the business of the next chapter. The model holds on to this cleanliness for exactly one reason: whatever moves is sent to the state, and only what is pure description stays in the model.

## 2.2 The Distribution Function and Its Phase Space

The heaviest single thing in the state is the distribution function. The question it answers is a plain one: how many particles of a given kind are there, at a given place, moving with a given velocity. If you simplify nothing, this is a function living in six-dimensional phase space — three for position, three for velocity. A six-dimensional function is a heavy thing to carry. But a plasma in a strong magnetic field lets us make one rather beautiful simplification, and it is exactly this simplification that gives gyrokinetics its name and its means of going on.

The physical picture behind it is worth a look. In the strong field of a tokamak a charged particle does not fly freely; it whirls rapidly about a field line, tracing a tight little spiral. That whirling is very fast — but what is slow, and what matters, is how the centre of the spiral, the guiding centre, drifts along the field and across it. Gyrokinetics simply averages the fast whirling away, replacing the rapidly spinning point with a slowly drifting charged ring. The six dimensions collapse to five: the three of position remain, and of velocity only two are left — the speed along the field $v_\parallel$, and the magnetic moment $\mu$. The moment $\mu$ is proportional to the perpendicular energy of the whirling, and in this approximation it is a conserved adiabatic invariant; where on the ring the particle happens to be at this instant — the gyrophase — has been averaged out, and appears among the arguments of $f$ no more.

> **Definition 2.2 (The axes of the distribution).** After the reduction, the five arguments of the distribution function correspond to the five axes of the `distribution` array: `phi` (the toroidal angle, periodic), `species` (the particle species), `mesh` (the computational nodes of the poloidal cross-section), `v_parallel` (the parallel velocity), and `mu` (the magnetic moment).

These five axes are best understood in three groups. The first is the three dimensions of configuration space. Among them, `mesh` is that sheet of computational nodes on the poloidal cross-section — the R–Z grid of the previous chapter, running from the core all the way out to the scrape-off layer and covering the whole cross-section of the device; it is flattened into an unstructured string of points, and so it is one axis, not two axes R and Z. `phi` is the toroidal angle, joined end to end, and periodic. It is `mesh` together with `phi` that fills out the real three-dimensional space. The second group is the two dimensions of velocity space, the $v_\parallel$ and $\mu$ just described. The last group is the single axis `species`, purely a label, separating electrons, ions, and the rest.

These three groups of axes are not of one temper, and that difference is the root of a good deal of what comes later. On some axes there are derivatives to take: those along `mesh` and `phi` will, in Chapter 5, be assembled into the coordinate-independent parallel gradient; those along $v_\parallel$ correspond to the acceleration along the field. On other axes there is no derivative at all: $\mu$, being conserved, serves merely as a parameter and is never differentiated. And `species`, being a label, evolves each kind of particle on its own, fastened to the others only by collisions and the fields. Why the operators take the form they do in Chapter 4, and why each axis can be cut independently of the others in Chapter 3 — both have their root in this difference.

## 2.3 The Fields

The distribution function is the heaviest part of the state, but the particles do not drift through a vacuum. They drift through electromagnetic fields, and those fields are in turn produced by the particles themselves. So the state must carry fields as well as the distribution.

There is one naming trap worth removing before it causes trouble. In the code a field called `phi` means the electrostatic potential. In the previous section the toroidal-angle axis was also called `phi`. These are unrelated. In the mathematical notation below the toroidal angle is $\varphi$, and the electrostatic potential is $\phi$; in code the distinction has to be read from context.

There are four fields: the electrostatic potential $\phi$, the parallel vector potential $A_\parallel$, the parallel magnetic perturbation $B_\parallel$, and the parallel electric field $E_\parallel$. The potential $\phi$ drives the $E\times B$ drift, the main cross-field motion of the charged rings. $A_\parallel$ lets the magnetic field itself flutter. $B_\parallel$ is the compressional magnetic perturbation, important when plasma pressure is high enough. $E_\parallel$ accelerates particles along the field, and it is unlike the other three. Physically the parallel electric field can be written $E_\parallel=-\partial_\parallel\phi-\partial_t A_\parallel$, and that time-varying piece $\partial_t A_\parallel$ is where the name "induction" comes from. But this program does not assemble $E_\parallel$ algebraically from that formula — it **solves** for $E_\parallel$ from a generalized Ohm's law (Chapter 6), the law that closes the electromagnetic problem. The $E_\parallel$ so obtained then enters the induction term of Chapter 4, accelerating particles along the field.

Fields live in a thinner space than the distribution. They are functions only of configuration space: toroidal angle times the poloidal mesh. They have no velocity axes and no species axis, because the fields are collective quantities shared by all particles.

> **Definition 2.3 (Fields).** `FieldState` carries four fields — `phi` ($\phi$), `apar` ($A_\parallel$), `bpar` ($B_\parallel$), and `epar` ($E_\parallel$). Each one is a function on configuration space, `phi × mesh`.

## 2.4 Logical Axes and Physical Storage

We can now state a point that is easy to confuse: the five axes of `distribution`, and the way the array is stored on a machine, are not the same thing.

The five axes are physical names. The first is `phi`, the toroidal angle; the second is `species`; then come `mesh`, `v_parallel`, and `mu`. These names say what each dimension means. They do not say whether the dimension has been cut in half, which half belongs to rank 0, or whether the array has already been handed to JAX. Those are questions of storage and layout.

This boundary matters. Suppose a distribution has 16 toroidal planes. In a single-card run, one state may hold all 16 planes. In a two-card run, rank 0 may hold the first 8 and rank 1 the last 8. The physical distribution has not changed, and neither have the logical axes of `distribution`; only its representation has changed. Fields follow the same rule: a field always lives on `phi × mesh`, but it may be globally visible, or gathered from ranks before being sent to the field solver.

In code this distinction appears in a few names. `StateAxes` records logical axes: what each array dimension means physically. `storage` records whether the array is currently local, global, or backend-owned. `sharding_layout` records which slice the array belongs to in a parallel layout. Only the first belongs to the physical interpretation of the state. The latter two belong to execution.

So read a state in this order: first ask what physical quantity it is, then what logical axes it has, and only then how it is currently stored. This lets the same physical state be shared by single-process runs, multi-rank runs, the local numpy harness, and a future JAX backend, without inventing a different state definition for each.

## 2.5 Independence from Backend and Coordinate

> **Promise (Claim 2.1):** the state and the model depend neither on the backend nor on any choice of coordinates.

This does not mean that a run needs no backend, and it does not mean that geometry is described without coordinates. The statement is narrower and stronger: backend and coordinate choices are not written into the definition of the state or the model.

The model answers what is fixed in time: geometry, velocity grid, species, numerical configuration. It does not answer "JAX or another backend," nor "how many devices." The state answers what the current distribution, fields, time, and step are. It may carry layout information so that the runtime knows which slice it owns; but that layout is not the identity of the physical state. Forget the layout, and it is still the same state.

Coordinates are the same kind of issue. Geometry may be input and computed through some coordinate description, but the state space is not tied to a field-aligned coordinate system. The parallel derivative is reconstructed later by operators, field-line maps, and interpolation. The state only says: the distribution lives on these axes, and the fields live on those axes. Coordinate choice belongs to representing geometry and lowering operators, not to the state object itself.

There is a plain code check for this promise: the model and state layers must not import backend, runtime, field-solver, or kinetic layers that perform concrete computation. `test_architecture_layers.py` guards that boundary. As long as it holds, we can change backend, sharding, or field-solver placement without rewriting the definitions of state and model.
