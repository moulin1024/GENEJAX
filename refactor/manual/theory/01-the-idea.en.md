# Chapter 1 · The Central Idea: Three Categories and the Spine

> Mirror: [User §1](../user/01-the-idea.en.md)

That sentence from the User Manual — describe the truth apart from its representation, and guarantee the two agree up to a truncation error — sounds like a maxim. What this chapter does is turn it into mathematics that can bear weight, so that every later chapter has something to hang on. The tool we use is category theory. This is not for the sake of looking deep; it is because "independence from a choice" is something that category theory is very nearly the only language able to state precisely — and that independence is exactly where the whole program stands.

We will be moving among three categories. The first two are joined by a pair of maps, and that pair is the spine of the book; the third is there to turn "the choice of execution representation" itself into something we can talk about. Let us first give names to the place the state lives and to the physics that acts upon it.

> **Definition 1.1 (Phys).** The objects of the category $\mathbf{Phys}$ are the state spaces $\mathcal{S}$, taken here as function spaces on which one may speak of smoothness and of differential operators. Its morphisms are the operators $[\![\mathsf{op}]\!]:\mathcal{S}\to\mathcal{S}$, together with their composition and their addition. In $\mathbf{Phys}$ there is no grid resolution, no process count, no shadow of any device.

Once you have settled how to discretize — how fine the grid, how it is sliced, how wide the halos, on which devices it sits — the continuous state is sampled into a finite collection of laid-out arrays. The place those arrays live, and the kernels that run upon them, make up the second category.

> **Definition 1.2 (Exec).** Given a discretization $\Lambda$, the objects of $\mathbf{Exec}$ are the finite-dimensional, laid-out array spaces $\mathcal{S}_\Lambda$, and its morphisms are kernels that run on a machine.

The third category is a little unusual: its objects are exactly those "choices of discretization" $\Lambda$ themselves. We make the choice itself an object so that we can speak of changing it — which is just what naturality, later on, will need.

> **Definition 1.3 (Lay).** The objects of $\mathbf{Lay}$ are the discretizations $\Lambda$; a single $\Lambda$ collects the whole of the execution-level decisions: the grid, how it is sharded, the halo widths, the device topology. Its morphisms are the reshardings $\rho:\Lambda\to\Lambda'$.

What joins the first two categories is a pair of maps.

> **Definition 1.4 (Discretization and lowering).** The discretization is the sampling map $\pi_\Lambda:\mathcal{S}\to\mathcal{S}_\Lambda$; the lowering is the functor
> $$\Pi_\Lambda:\mathbf{Phys}\longrightarrow\mathbf{Exec},\qquad \Pi_\Lambda\big([\![\mathsf{op}]\!]\big)=\mathrm{lower}(\mathsf{op},\Lambda,p).$$
> In the code, `backend.lower` realizes the action of $\Pi_\Lambda$ on morphisms, and the allocation on the `state` side realizes $\pi_\Lambda$.

From here on, the chapters go through, one at a time, asking what this pair of maps keeps intact. Does it respect the composition and addition of operators? That is the functoriality of Chapter 7. Does it get along with a change of layout? That is the naturality of the same chapter. Where does it carry the communication requirement an operator brings along with it? That is the support $\sigma$ of Chapter 4. The proposition the whole book really turns on is left to Chapter 7 for its proof, but we can put it plainly right here: lowering is natural in the layout. To say it is natural is to say that changing the layout and applying the operator can be done in either order with the same result — reshard then compute, or compute then reshard, and you land in the same place. And a natural transformation is precisely the name mathematics gives to the thing that stays the same no matter which coordinates you happened to pick. At this point the two levels the User Manual spoke of become one and the same: the coordinate independence of the physical level wipes out a field-aligned choice of coordinates; the representation independence of the computational level wipes out a choice of execution layout; the two are one naturality, only at different levels. This is not a figure of speech, but one mathematical structure put to genuine use twice.

One thing must be said plainly at the close: every equation that crosses $\pi_\Lambda$ is inexact, and the inexactness has two sources. First, the sampling $\pi_\Lambda$ has no true inverse — there is no reconstruction $\iota_\Lambda$ making $\pi_\Lambda\dashv\iota_\Lambda$ a strict adjunction, at most a section in the sense of truncation, $\pi_\Lambda\circ\iota_\Lambda=\mathrm{id}+O(h^k)$; so every equals sign in this book that crosses the discretization hides a $+O(h^k)$, and we do not erase it. Second, the communication requirement $\sigma$ that an operator carries satisfies, when operators are chained, an inequality and not an equality — what Chapter 4 calls lax. Neither of these is a flaw to be hidden; on the contrary, they are the hardest and most valuable places in the design, and the book treats them throughout as proper propositions.
