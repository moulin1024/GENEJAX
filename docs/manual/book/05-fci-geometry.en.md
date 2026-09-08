# Chapter 5 · FCI Geometry

> This chapter integrates the User and Theory manuals: plain language leads the way, and definitions and theorems crystallize where they should.

## 5.1 Why Not Field-Aligned Coordinates

Chapter 1 opened by saying this program nails its grid to the laboratory frame and will not follow the field. Now we look closely: why, at what cost, for what gain.

Where the temptation lies: along a field line the plasma is nearly uniform — gradients along the field are far smaller than across it — so one would love coordinates in which an axis runs along the field, making the parallel derivative cheap (a single axis) and few points enough along it. This is what field-aligned codes do, and inside the closed flux surfaces they do it beautifully. But the catch: such coordinates require the field lines to lie on nicely nested surfaces. At the separatrix, the X-point, the scrape-off layer — where field lines strike the wall — there are no such surfaces; the coordinate stretches, shears, and breaks, and that broken region is exactly where much of the interesting physics lives. So this program does not align: it nails the grid to the toroidal planes of the laboratory frame, and to take the parallel derivative it honestly traces the field lines and interpolates onto neighbouring planes. The price is a heavier parallel direction; the reward is the whole device on one grid that never degenerates.

Placed back in the book's frame, the level at which this choice falls matters.

> **Remark (the choice falls at $\mathrm{sample}_g$).** Field-aligned and FCI differ at the sampling $\mathrm{sample}_g$ — the choice of grid $g$ — not at the physics $[\![\mathsf{op}]\!]$. The operator $b\cdot\nabla$ is one invariant object; the former picks a chart fitted to $b$ and makes the parallel derivative diagonal, the latter the laboratory chart, in which $b\cdot\nabla$ couples mesh and $\varphi$ (hence a non-trivial support $\sigma$ on those factors, §5.3). $[\![b\cdot\nabla]\!]$ is one thing; its matrix changes with the chart — the concrete form of Chapter 1's coordinate independence.

The remaining sections give the explicit representation under the FCI chart.

## 5.2 The Parallel Gradient: an Invariant Operator

What is $b\cdot\nabla$, really? $b$ is the unit vector along the field, and $b\cdot\nabla f$ is the rate at which $f$ changes as you walk along a field line — a directional derivative, in the one direction parallel dynamics cares about. It does not care about coordinates. But write it in laboratory axes and you get $b\cdot\nabla = b_R\partial_R + b_Z\partial_Z + (b_\varphi/R)\partial_\varphi$ — all three pieces, because R, Z, $\varphi$ all change together as you move along the line.

A trap to avoid: you might think "the parallel direction is mostly toroidal, so take $\partial/\partial\varphi$ — difference $f$ between neighbouring planes at the same $(R,Z)$." Wrong: as $\varphi$ advances the field line drifts away from $(R,Z)$; differencing at fixed $(R,Z)$ measures the wrong thing. The right way is to **follow the field line**: stand at a grid point, step a little along the field — a small toroidal step lands you on the next plane at a slightly shifted $(R',Z')$ — compare $f$ here with $f$ there, divide by the distance travelled along the line, and you have $b\cdot\nabla f$.

Write that picture as an operator, and the FCI representation is plain.

> **Definition 5.1 (Parallel gradient).** $b\cdot\nabla=(B/|B|)\cdot\nabla$, the directional derivative along the unit field vector. Let $\Phi_s:M\to M$ be the flow moving a point along the field by arc length $s$. Then for any $f$,
> $$b\cdot\nabla f=\left.\frac{\mathrm{d}}{\mathrm{d}s}\big(\Phi_s^{*}f\big)\right|_{s=0}:$$
> the parallel gradient is the **infinitesimal generator of the pullback $\Phi_s^{*}$ along the field-line flow**. This is the invariant statement, free of any coordinate.

> **Remark (the FCI representation).** To represent $b\cdot\nabla$ discretely is therefore two steps: sample the flow $\Phi_{s_\alpha}$ at a few arc lengths $s_\alpha$ (the neighbouring toroidal planes), and finite-difference in $s$. The first asks for $f$ at $\Phi_{s_\alpha}(x)$, off the grid — hence interpolation (§5.3). So the discrete parallel gradient factors as **(a finite difference in arc length) $\circ$ (an interpolated pullback $\Phi_{s_\alpha}^{*}$)** — the "discrete representation of a pulled-back operator" of the chapter's subtitle. A naive $\partial_\varphi$ on the grid would sample $\Phi$ at fixed $(R,Z)$ — not along the field, the wrong flow.

## 5.3 The Field-Line Map: Tracing and Interpolation

Section 5.2 left two jobs: interpolate $f$ where the field line lands, and difference along the line — the two factors of the last section, made concrete. **Tracing:** for each grid point $(i,k)$ ($i$ a mesh point, $k$ a toroidal plane), trace along the field to the neighbouring planes $k\pm1$ and $k\pm2$ (to $\pm2$, for a five-point stencil and fourth-order accuracy); this is done once, ahead of time, with the equilibrium field (§5.4), and where the field line pierces each plane is its **footprint**. **Interpolating:** the footprint is not a grid point, so take a weighted average of the few surrounding mesh points; which points and what weights are fixed once (the field line does not move), and stored as a sparse map. **Differencing:** the footprints are not evenly spaced — the arc length to each (the field-line length) differs — so use a non-uniform five-point derivative, weighted by the actual spacings.

Write the three steps as one formula.

> **Definition 5.2 (Discrete parallel gradient and its support).** Let $W^{(\alpha)}$ be the interpolated pullback to plane $k+\alpha$, $(W^{(\alpha)}f)_i=\sum_j w^{(\alpha)}_k(i,j)\,f_{j,k+\alpha}$ (rows sum to one, reproducing constants); let $c_\alpha=L_\alpha'(0)$ be the Lagrange-derivative weights on the non-uniform nodes $\{-\ell_{mm},-\ell_m,0,\ell_p,\ell_{pp}\}$ (the field-line lengths). Then
> $$\boxed{\,b\cdot\nabla f\big|_{i,k}\ \approx\ \sum_{\alpha} c_\alpha^{(i,k)}\sum_{j} w^{(\alpha)}_{k}(i,j)\, f_{\,j,\,k+\alpha}\,.}$$
> Its support is $\sigma(b\cdot\nabla)=\text{halo}(\varphi,2)\ \vee\ \text{gather}(\text{mesh})$: $\text{halo}(\varphi,2)$ from the reach to planes $\alpha\in\{\pm1,\pm2\}$, $\text{gather}(\text{mesh})$ from the footprint interpolation crossing a possible mesh-shard boundary.

In the code $W^{(\alpha)}$ is `weighted_gather_sum(f, field_interp_indices, field_interp_weights)`, equally the CSR map `map_α` of genex; $c_\alpha$ is `prefac_cd_y_α`, computed once by `monomials_first_derivative`; $\alpha=0$ is the identity (the local point, not interpolated). This boxed formula is a discrete representation of a pulled-back operator: five points along the field, hence fourth order; its truncation is the source, here, of the $+O(h^k)$ Chapter 1 attached to $\mathrm{sample}_g$. It also gives the abstract three kinds of communication of §4.3 their first fully concrete instance — a halo and a gather, one each — and makes precise what §2.2 and §4.2 meant by "$\mathcal{L}_{\mathrm{sv}}$ is local in $(\text{mesh},\varphi)$": local up to this fixed FCI stencil, whose reach is exactly this $\sigma$.

> **Remark (hyperdiffusion).** On the same field-line stencil genex places a second set of weights, `prefac_hyp_y_α` (from `monomials_fourth_derivative`), a fourth-derivative parallel hyperdiffusion that stabilizes the scheme. It shares the same $W^{(\alpha)}$ and the same $\sigma$, replacing only $c_\alpha$, and so changes neither the representation nor the communication bill.

## 5.4 Reconstructing the Equilibrium: $\psi$ and B-Splines

The tracing of §5.3 must know, at any $(R,Z)$, which way the field points — that is, $b$ at any point. And $b$ comes from the equilibrium: in a tokamak the poloidal field is given by the poloidal flux $\psi(R,Z)$ and its gradient ($B_{\text{pol}}\propto(\partial_Z\psi,-\partial_R\psi)/R$), with the toroidal field, and these fix $b$. But the equilibrium gives $\psi$ only on a source grid; to trace a line you need $\psi$ between the grid points too. The way: fit a cubic B-spline to $\psi$ once, and thereafter evaluate, at any point, $\psi$ with its $R$- and $Z$-derivatives.

> **Definition 5.3 (Spline reconstruction).** The cubic-B-spline interpolation $\iota_{\mathrm{sp}}:\mathbb{R}^{N_{\mathrm{src}}}\to\mathcal{W}$ carries the $\psi$ values on the source grid into a spline subspace $\mathcal{W}$; $\psi_{\mathrm{sp}}=\iota_{\mathrm{sp}}(\psi_{\mathrm{data}})$, and its gradient, may be evaluated anywhere. In the code, `ParallaxBSpline2D`, returning `psi`, `psi_r`, `psi_z` through `dbvalu`, aligned with PARALLAX's `bspline-fortran`.

It is worth pausing here, for this touches a thing that holds nowhere else. Chapters 1–3 insisted the sampling $\pi_\Lambda$ has **no** inverse. Yet this spline reconstruction is a **genuine** one.

> **Proposition 5.1 (the one $\pi^{-1}$ that truly means something).** With $\mathrm{samp}_{\mathrm{grid}}$ evaluation at the source-grid points, $\mathrm{samp}_{\mathrm{grid}}\circ\iota_{\mathrm{sp}}=\mathrm{id}$ (at the data points, i.e. interpolation). So within $\mathcal{W}$, "sample then reconstruct" holds exactly. This is the one place in the program where $\pi^{-1}$ exists exactly.

It does not contradict Chapter 1, for two reasons. First, what is reconstructed is the **static geometry** $\psi$ — it belongs to the model (Chapter 2), computed once, not the dynamic state the timestep drives; on the dynamic side there is no "true continuous $f$" to recover. Second, "exact" means exact **onto the subspace** $\mathcal{W}$, not exact recovery of the true equilibrium: $\mathcal{W}$ itself approximates the truth to $O(h^k)$. Both stand together — $\iota_{\mathrm{sp}}$ is exact onto $\mathcal{W}$, and $\mathcal{W}\approx\psi_{\text{true}}+O(h^k)$.

With this, Chapter 5 closes. The whole geometry of the FCI representation — the choice §5.1 placed at $\mathrm{sample}_g$ — is fixed, once, at mesh-generation time, out of $\psi$: $\psi_{\mathrm{sp}}\to b\to$ field-line integration $\to$ the footprint maps $w^{(\alpha)}$ and field-line lengths $\ell_\alpha$ of §5.3. The physical operator $[\![b\cdot\nabla]\!]$ was unchanged throughout; what changed is only its discrete matrix under this FCI chart — the full discharge, on the geometric side, of Chapter 1's coordinate independence.
