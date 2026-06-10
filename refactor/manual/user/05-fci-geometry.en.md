# Chapter 5 · FCI Geometry

> Mirror: [Theory §5](../theory/05-fci-geometry.en.md)

## 5.1 Why Not Field-Aligned Coordinates

Chapter 1 opened by saying that this program nails its grid to the laboratory frame and will not follow the magnetic field. Now we look closely: why, and at what cost, and for what gain.

First, where the temptation lies. Along a magnetic field line the plasma is almost uniform — gradients along the field are far smaller than those across it. So one would dearly like coordinates in which one axis runs exactly along the field: then the parallel derivative is cheap (a single axis), and along that axis one may take very few points. This is what field-aligned codes do, and inside the closed flux surfaces they do it beautifully.

But there is a catch. A field-aligned coordinate requires the field lines to lie obediently on nicely nested surfaces — the flux surfaces. At the separatrix — the surface dividing closed field lines from open ones — at the X-point where it crosses itself, and out in the scrape-off layer where field lines strike the wall, there are no such nested surfaces. The coordinate stretches, shears, and at last breaks outright. And that broken region — the edge, the divertor — is exactly where much of the interesting physics takes place.

So this program's choice is: do not align. Nail the grid to the laboratory frame — a stack of toroidal planes ($\varphi$), each carrying a fixed R-Z mesh (the districts of Chapters 2 and 3, covering core out to scrape-off layer). The grid knows nothing of where the field goes. Since no coordinate follows the field, no coordinate can break.

The cost is real: the parallel derivative is no longer one cheap axis. $b\cdot\nabla$ now mixes R, Z, and $\varphi$ together, and you must **build** it back up. That building-up is FCI, the business of the rest of this chapter (§5.2–5.3). The bargain is this: pay more for the parallel derivative, and get the whole device on one grid that never degenerates.

## 5.2 The Parallel Gradient: an Invariant Operator

What is $b\cdot\nabla$, really? $b$ is the unit vector pointing along the magnetic field, and $b\cdot\nabla f$ is the rate at which $f$ changes as you walk along a field line. That is all it is — a directional derivative, taken in the one direction that parallel dynamics cares about.

It does not care about coordinates: walking along the field is walking along the field, whatever you name the axes. But write it out in our laboratory axes and you get $b\cdot\nabla = b_R\,\partial_R + b_Z\,\partial_Z + (b_\varphi/R)\,\partial_\varphi$ — all three pieces, because as you move along a field line, R, Z, and $\varphi$ all change together.

Here is a trap to avoid. You might think, "the parallel direction is mostly toroidal, so just take $\partial/\partial\varphi$ — difference $f$ between neighbouring planes at the same $(R,Z)$." Wrong. As $\varphi$ advances, the field line does not stay at the same $(R,Z)$; it drifts away. To difference at fixed $(R,Z)$ is to measure the wrong thing.

So the right way is to actually **follow the field line**. Stand at a grid point. Step a little way along the field — a small toroidal step lands you on the next plane, but at a slightly shifted $(R',Z')$. Compare $f$ here with $f$ there, divide by the distance travelled along the line, and you have $b\cdot\nabla f$ — a perfectly ordinary one-dimensional derivative, only taken along the wandering field line and not along a grid axis.

This is the whole trick of FCI: turn a derivative that couples three axes into a one-dimensional derivative along the traced line. It buys simplicity, but it leaves one bill to pay: the place the field line lands, $(R',Z')$, is almost never a grid point. Paying that bill — interpolating $f$ at the landing — is §5.3.

## 5.3 The Field-Line Map: Tracing and Interpolation

Section 5.2 left two jobs: interpolate $f$ where the field line lands, and difference along the line. Section 5.3 finishes both.

**Tracing.** For each grid point $(i,k)$ — $i$ a mesh point, $k$ a toroidal plane — trace along the field, forward and backward, to the neighbouring planes $k\pm 1$ and $k\pm 2$. Why $\pm 2$? Because we want a five-point stencil, for fourth-order accuracy along the field. The tracing is done once, ahead of time, using the equilibrium field (§5.4); where the field line pierces each neighbouring plane is its **footprint** there.

**Interpolating.** The footprint is not a grid point. So look at the few mesh points around it and take a weighted average — that is the interpolated value of $f$ at the footprint. Which points to use, and the weights, are fixed once and for all (the field line does not move during a run), and stored as a sparse map. In the code: genex stores them as `map_m`, `map_p`, `map_mm`, `map_pp` (one per neighbouring plane); the refactor computes `f_p = weighted_gather_sum(f, field_interp_indices, field_interp_weights)` — the same thing: grab a handful of neighbours, multiply by precomputed weights, sum.

So $f_{mm}, f_m, f_p, f_{pp}$ are the values of $f$ at the four footprints, interpolated; together with $f$ itself at the local point, that is five values strung along the field line.

**Differencing.** Now take the derivative along the line. But the footprints are not evenly spaced — the arc length to each (the field-line length) differs from point to point. So one uses a non-uniform five-point derivative, with weights chosen for the actual arc-length spacings. In the code, `prefac_cd_y_{mm,m,o,p,pp}` are these weights, computed once from the field-line lengths through a Lagrange-derivative formula. Then $b\cdot\nabla f = \sum(\text{prefac}\times\text{the five values})$.

Finally, back to the communication bill of §4.3. Reaching $k\pm 2$ means a **halo** of width 2 on $\varphi$. And each footprint interpolation reaches a few mesh points — if the mesh has been cut across processes, those points may live on another process, so a **gather** on mesh. The support of this parallel operator is therefore $\text{halo}(\varphi,2) + \text{gather}(\text{mesh})$ — two of the three kinds of §4.3, now made concrete.

## 5.4 Reconstructing the Equilibrium: $\psi$ and B-Splines

The tracing of §5.3 needs to know, at any $(R,Z)$, which way the field points — that is, it needs $b$ at arbitrary points. And $b$ comes from the equilibrium field: in a tokamak the poloidal field is given by the poloidal flux function $\psi(R,Z)$ and its gradient ($B_{\text{pol}}\propto(\partial_Z\psi,-\partial_R\psi)/R$), together with the toroidal field, and these fix $b$. But the equilibrium gives $\psi$ only on a **source grid**. To trace a field line, you need $\psi$ **between** the grid points too.

The way to do it: fit a cubic B-spline to $\psi$ once, and thereafter evaluate, at any point, $\psi$ together with its $R$- and $Z$-derivatives. In the code this is `ParallaxBSpline2D` (aligned with PARALLAX's `bspline-fortran`): give it a point, and it returns `psi`, `psi_r` ($\partial\psi/\partial R$), and `psi_z` ($\partial\psi/\partial Z$), which assemble $b$. The field line can then be traced by integration, and the footprint weights $w^{(\alpha)}$ and field-line lengths $\ell_\alpha$ of §5.3 are computed from this.

It is worth pausing here, for this touches a thing that holds nowhere else in the program. Chapters 1 through 3 insisted that the sampling $\pi_\Lambda$ has **no** inverse — sample a continuous state onto a grid, and it can never be recovered exactly. Yet this spline reconstruction is a **genuine** reconstruction: it carries the $\psi$ values on the source grid into a function defined everywhere, and that function passes exactly through the original values at the data points (which is what interpolation means). In other words, within the spline subspace, "sample then reconstruct" returns exactly to where it began. This is the one place in the whole program where $\pi^{-1}$ truly stands.

It does not contradict Chapter 1, for two reasons, both of which must be said plainly. First, what is reconstructed here is the **static geometry** $\psi$ — it belongs to the model (Chapter 2), computed once and for all, not the dynamic state the timestep drives; on the dynamic side there is no "true continuous $f$" to recover at all. Second, "exact" means exact **onto the spline subspace**, not exact recovery of the true equilibrium: the subspace itself approximates the true $\psi$ to $O(h^k)$. The two statements stand side by side — reconstruction is exact within the subspace; the subspace approximates the truth to $O(h^k)$.

With this, Chapter 5 closes. The whole geometry of the FCI representation — the choice that §5.1 placed at the level of $\mathrm{sample}_g$ — is built here, once, at mesh-generation time (the grid $g$ of Chapter 3), out of $\psi$: the spline gives $b$, $b$ integrates into field lines, and the field lines give the footprint maps and the field-line lengths — exactly the $w^{(\alpha)}$ and $\ell_\alpha$ of the boxed formula of §5.3. The physical operator $[\![b\cdot\nabla]\!]$ never changed; what changed is only its discrete matrix under this FCI chart — and that is the full discharge, on the geometric side, of Chapter 1's coordinate independence.
