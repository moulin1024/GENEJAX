# Chapter 2 · State and Model: The Objects of $\mathbf{Phys}$

> Mirror: [User §2](../user/02-state-and-model.en.md)

## 2.1 The Object and the Points Upon It

Chapter 1 called $\mathcal{S}$ the object of $\mathbf{Phys}$ and the operators $[\![\mathsf{op}]\!]:\mathcal{S}\to\mathcal{S}$ its morphisms. Hidden in this is a distinction not yet made plain: the object, and the points upon it, are not the same thing. An operator is an endomorphism of $\mathcal{S}$, carrying one point of the space to another; so before we can speak of any operator at all, $\mathcal{S}$ itself must first be fixed. What fixes it is the model.

> **Definition 2.1 (Model and state space).** A model $M$ is the datum that fixes the state space: the geometry, the range and resolution of the velocity grid, the species, the order of the finite differences. It furnishes the object,
> $$M\;\longmapsto\;\mathcal{S}(M),$$
> while the dynamics of the system live among its endomorphisms,
> $$[\![\mathsf{op}]\!]\;\in\;\mathrm{End}\big(\mathcal{S}(M)\big).$$
> A state is an element of $\mathcal{S}(M)$.

This shows the different standing of model and state: the state is a point of $\mathcal{S}(M)$ travelling along a trajectory; the model is the datum that parametrizes the object of the category — not acted upon by the dynamics, but the precondition for the dynamics to be defined at all. In other words, along any trajectory in time the state changes and the model does not: the model is the constant of that trajectory. The step from `CaseSpec` to `StaticModel` in the code does just this — "given the inputs, fix the object $\mathcal{S}(M)$" — and the `DynamicState` that flows afterwards is a point moving, one after another, upon that object.

This unremarkable-looking distinction is the gateway to Claim 2.1. Since an operator is only an endomorphism of $\mathcal{S}(M)$, it knows by birth nothing but the physical structure $M$ gives it, and knows no execution-level datum — those things belong to $\mathbf{Lay}$ and $\mathbf{Exec}$, and have nothing to do with how $\mathcal{S}(M)$ is defined. Section 2.5 will write this independence as a theorem; here we only lay its root: the model fixes the physical object alone, and not how it is represented.

## 2.2 The Distribution Function and Its Phase Space: the Tensor Structure of $\mathcal{V}_{\text{dist}}$

Section 2.1 split $\mathcal{S}$ into distribution and fields, $\mathcal{S}=\mathcal{V}_{\text{dist}}\times\mathcal{V}_{\text{fields}}$. This section cuts open the first half. After gyrokinetics reduces the six-dimensional phase space to five (for the physics, see the mirror section in the User Manual), the distribution function becomes a function of five arguments — toroidal angle, species, poloidal mesh, parallel velocity, magnetic moment. Once discretized, the space that holds it is a tensor product of five single-axis spaces.

> **Definition 2.2 (Distribution space).**
> $$\mathcal{V}_{\text{dist}}\;\cong\;\mathbb{R}^{N_\varphi}\otimes\mathbb{R}^{N_{\mathrm{sp}}}\otimes\mathbb{R}^{N_{\mathrm{mesh}}}\otimes\mathbb{R}^{N_{v_\parallel}}\otimes\mathbb{R}^{N_\mu}.$$

This tensor product is the most important structure in the chapter — in fact in the whole second half of the book — and it carries two meanings, worth setting out one at a time.

The first: the five factors are not of one temper. The notation puts them on an equal footing, but the mathematical structure they bear differs widely. $\mathbb{R}^{N_\varphi}$ and $\mathbb{R}^{N_{\mathrm{mesh}}}$ carry a differential structure, and it is on them that the parallel gradient is built, by stencils and field-line maps (Chapter 5); $\mathbb{R}^{N_{v_\parallel}}$ carries a differential structure too, for the parallel acceleration; $\mathbb{R}^{N_\mu}$ carries no derivative at all, $\mu$ being an adiabatic invariant that merely indexes a family of decoupled fibres; $\mathbb{R}^{N_{\mathrm{sp}}}$ is a finite label, on which operators are block-structured, the blocks coupled only by collisions and the fields. The morphisms of $\mathbf{Phys}$, then, are not just any linear maps on the tensor product, but those that respect this factor structure: local in mesh and $\varphi$, differential in $v_\parallel$, diagonal in $\mu$, block in species. Chapter 4 will write "respecting the factor structure" formally, as the support $\sigma$ of an operator.

The second, and deeper: this tensor product is the very handle that $\pi_\Lambda$ and $\mathbf{Lay}$ take hold of in the next chapter. What a layout $\Lambda$ does is decide, factor by factor: whether this axis is cut, into how many pieces, and where it is placed. Because the five factors are independent, how you decide on one factor does not disturb the others. This independence among the factors is the seed of the theorem of Chapter 7, "operator $\times$ layout is a sum, not a product": the physical structure separates along these factors, the execution choices separate along the same factors, each goes its own way, and the two meet only at the moment of lowering. This section only plants the seed; Chapter 3 lets it take root, and Chapter 7 brings it to fruit.

## 2.3 The Fields: $\mathcal{V}_{\text{fields}}$

Section 2.1 split $\mathcal{S}$ into two halves; this section describes the second, $\mathcal{V}_{\text{fields}}$. It holds the electromagnetic fields through which the particles move, and which the particles themselves generate: the electrostatic potential $\phi$, the parallel vector potential $A_\parallel$, the parallel magnetic perturbation $B_\parallel$, and the parallel electric field $E_\parallel$. Their physical roles are described in the mirror section of the User Manual; here we only ask what space they inhabit.

> **Notation.** We write the toroidal angle as $\varphi$ and the electrostatic potential as $\phi$. In code both often appear as `phi`; the meaning must be read from context.

Unlike the distribution function, the fields live only on configuration space. They have no velocity axes and no species axis; the fields are collective quantities shared by all species. Each field component is therefore a function on the configuration grid, toroidal angle times poloidal mesh, and $\mathcal{V}_{\text{fields}}$ is the direct sum of the four components.

> **Definition 2.3 (Field space).**
> $$\mathcal{V}_{\text{fields}}\;\cong\;\bigoplus_{c\,\in\,\{\phi,\,A_\parallel,\,B_\parallel,\,E_\parallel\}}\big(\mathbb{R}^{N_\varphi}\otimes\mathbb{R}^{N_{\mathrm{mesh}}}\big).$$

Placed next to $\mathcal{V}_{\text{dist}}$, the difference is immediate: the field space is what remains after removing the velocity factors $\mathbb{R}^{N_{v_\parallel}}\otimes\mathbb{R}^{N_\mu}$ and the species factor $\mathbb{R}^{N_{\mathrm{sp}}}$ from the distribution space. This loss of dimensions is not bookkeeping; it is the essence of the coupling between $f$ and the fields. From $f$ to the fields one integrates out velocity, i.e. takes moments, a partial trace along the velocity factors. From the fields back to $f$ one gyroaverages and broadcasts a configuration-space function back over species and velocity. This pair of maps is the seed of Chapter 6, where the field solve and its adapters are written as operators.

## 2.4 Logical Axes and Physical Storage

The previous sections wrote the state space as tensor products and direct sums, notation that already resembles array shapes. Here we must separate two layers. The tensor factors give logical axes: which dimension is $\varphi$, which is species, which is mesh, which is $v_\parallel$ or $\mu$. Logical axes belong to the description of the object in $\mathbf{Phys}$. How the array is laid out in memory, whether an axis is sharded, and which rank owns which interval belong instead to $\mathbf{Lay}$ and $\mathbf{Exec}$.

> **Definition 2.4 (Logical axes).** The logical axes of a state array are the names that identify array dimensions with physical factors:
> $$
> \mathrm{axes}_{f}=(\varphi,\mathrm{species},\mathrm{mesh},v_\parallel,\mu),
> \qquad
> \mathrm{axes}_{\mathrm{field}}=(\varphi,\mathrm{mesh}).
> $$
> A logical axis says what a dimension means; it does not say where that dimension is stored.

This explains the role of `StateAxes` in the code. It is not a backend layout and not a device layout; it only ties array dimensions to physical factors. `DynamicState.distribution` may be a host array, a local shard, or later a backend-owned array. As long as it declares the same logical axes, it remains a representation of the same $\mathcal{V}_{\text{dist}}$. `StateAxes.storage` and `sharding_layout` record the kind of representation, not the definition of the state space itself.

Thus there is a small but decisive projection,
$$
U_{\mathrm{state}}:
(\text{array},\mathrm{axes},\mathrm{storage},\Lambda)
\longmapsto
(\text{array},\mathrm{axes}).
$$
It forgets storage and layout, leaving only the physically interpretable axes. Chapter 3 will organize the forgotten part as $\mathbf{Lay}$; here we only record that it is not part of the identity of the object in $\mathbf{Phys}$. Local arrays, global arrays, and backend arrays are therefore different representations of the same state, not different physical state spaces.

> **Remark.** This does not make storage unimportant. Once execution begins, storage determines whether a derivative can be taken locally, whether a halo is needed, and whether the field solver must receive a gathered input. But these are facts after lowering. If they are inserted into the physical definition of the model or state, the naturality statement of Chapter 7 is already lost at the starting line.

## 2.5 Independence from Backend and Coordinate

> **Theorem 2.1 (Claim 2.1).** The state and the static model depend neither on the backend nor on any choice of coordinates. Formally: there is a forgetful structure under which the objects of $\mathbf{Phys}$ carry no $\mathbf{Lay}$ or $\mathbf{Exec}$ datum. Error: exact (structural).

**Proof.** First consider the backend. The data needed for a model $M$ to determine $\mathcal{S}(M)$ were listed in Section 2.1: geometry, velocity grid, species, discretization order, and numerical policies. None of these is a device, a process index, a collective primitive, or a backend array type. A state, as a point of $\mathcal{S}(M)$, consists of the distribution function, fields, time scalars, and logical axes. After the projection $U_{\mathrm{state}}$ of Section 2.4 forgets storage and layout, the state still has its complete physical interpretation. Backend information is therefore not part of the object of $\mathbf{Phys}$; it is execution data attached only after lowering.

The dependency direction in the code mirrors this argument. `state` and `model` may name `sharding` layout descriptions, since layout is the external representation choice to be studied in Chapter 3. But they must not import `backend`, `runtime`, `kinetic`, `field_solver`, `timestep`, or `cli`. This boundary is checked by `test_case_state_model_contract_boundaries` in `test_architecture_layers.py`. The test is not a substitute for the theorem; it is the code-level guardrail for it. If the model layer starts knowing how the backend executes, Claim 2.1 is broken.

Now consider coordinates. There are two senses. First, geometric coordinates: the model may carry geometry, but it does not define the physical state in a field-aligned coordinate system. The state space only says that fields and distributions live over configuration and velocity space. How the parallel derivative is reconstructed from an R-Z-$\varphi$ grid, field-line maps, and interpolation is the work of operators, not of the state object. Second, execution coordinates: the same logical axis may be stored globally, sharded along $\varphi$, or later placed on JAX devices. Such choices change $\Lambda$, not $\mathcal{S}(M)$.

Formally, there is a forgetful functor
$$
U:\mathbf{Exec}\longrightarrow\mathbf{Phys},
$$
which forgets, from a laid-out object $\mathcal{S}_\Lambda$, its executable kernels, storage, process topology, and device placement, retaining only the identity of *which* $\mathcal{S}(M)$ it represents. Changing the layout $\Lambda$ is merely changing an object of $\mathbf{Exec}$; seen through $U$, the single-process state and the multi-rank state land on the same object of $\mathbf{Phys}$. No numerical approximation is involved here, so the equality is exact and structural.

> **Remark (how this differs from the missing adjoint of Chapter 1).** What $U$ forgets is representational decoration and object identity, not the reconstruction of a continuous state from a discrete array. The bridge that carries discrete values back to the continuous $\mathcal{S}(M)$ is the lossy sampling map $\pi_\Lambda$ of Chapter 3, whose inverse does not exist (Chapter 1). The equality here is structural, lives at the level of objects, and crosses no $\pi_\Lambda$; hence it carries no $+O(h^k)$. Truncation error appears only once Chapter 3 lets $\pi_\Lambda$ act on actual values. The two statements do not conflict: one says that *which physical object* this is can be told exactly; the other says that the *continuous state* cannot be recovered exactly from its samples.

This proves the claim.
