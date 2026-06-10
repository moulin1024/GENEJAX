# Chapter 5 · FCI Geometry: the Discrete Representation of a Pulled-Back Operator

> Mirror: [User §5](../user/05-fci-geometry.en.md)

## 5.1 Why Not Field-Aligned Coordinates

Chapter 1 set "coordinate independence" up as the physical layer of the spine. This section places the choice back in the frame of $\pi_\Lambda$: it is made at the level of the sampling $\mathrm{sample}_g$ — the choice of the grid $g$ — and not at the level of the physics $[\![\mathsf{op}]\!]$.

Along the field the plasma is nearly uniform: the parallel gradient is far smaller than the perpendicular one. A field-aligned discretization exploits this by adapting the grid $g$ to $b$, making one coordinate axis run along the field. The reward is that the parallel derivative becomes diagonal (a single axis), and very few points suffice along the field. But this requires a coordinate chart fitted to $b$, and such a chart exists only where the field foliates into surfaces; it is singular at the separatrix and the X-point, and it is absent in the scrape-off layer.

The FCI choice is to make $g$ independent of $b$ — the laboratory R-Z-$\varphi$ grid. The price is that the parallel operator is no longer diagonal: $b\cdot\nabla$ couples the mesh and $\varphi$ factors, and so carries a non-trivial support $\sigma$ on those two factors (§5.3). What is gained is a single non-degenerate chart over the whole domain, including the districts where flux coordinates fail.

The essential point is that this choice falls on $\mathrm{sample}_g$, not on $[\![\mathsf{op}]\!]$. The operator $b\cdot\nabla$ is one and the same invariant object; field-aligned and FCI differ only in the representation $\pi_\Lambda$ — the one choosing a chart fitted to $b$, the other the laboratory chart. This is the concrete form of Chapter 1's coordinate independence: $[\![b\cdot\nabla]\!]$ is one thing, and its matrix changes with the chart. The remaining sections give the explicit representation under the FCI chart.

## 5.2 The Parallel Gradient: an Invariant Operator

The parallel gradient is the directional derivative along the unit field vector, and it is coordinate-free.

> **Definition 5.1 (Parallel gradient).** $b\cdot\nabla=(B/|B|)\cdot\nabla$, the directional derivative along the unit field vector $b$. In R-Z-$\varphi$ coordinates,
> $$b\cdot\nabla=b_R\,\partial_R+b_Z\,\partial_Z+\frac{b_\varphi}{R}\,\partial_\varphi.$$

Rewriting it in the language of the field-line flow makes the FCI representation plain. Let $\Phi_s:M\to M$ be the flow that moves a point along the field by arc length $s$. Then for any $f$,

$$
b\cdot\nabla f=\left.\frac{\mathrm{d}}{\mathrm{d}s}\big(\Phi_s^{*}f\big)\right|_{s=0}.
$$

That is, the parallel gradient is the **infinitesimal generator of the pullback $\Phi_s^{*}$ along the field-line flow**. This is the invariant statement of $b\cdot\nabla$, free of any coordinate.

> **Remark (the FCI representation).** To represent $b\cdot\nabla$ discretely is therefore a matter of two steps: first, sample the flow $\Phi_{s_\alpha}$ at a few arc lengths $s_\alpha$ (the neighbouring toroidal planes); second, finite-difference in $s$. The first step asks for $f$ at $\Phi_{s_\alpha}(x)$, a point off the grid — hence an interpolation (§5.3). The discrete parallel gradient thus factors as
> $$b\cdot\nabla\ \approx\ (\text{a finite difference in arc length } s)\ \circ\ (\text{an interpolated pullback }\Phi_{s_\alpha}^{*}),$$
> which is the "discrete representation of a pulled-back operator" of the chapter title. A naive $\partial_\varphi$ on the grid would instead sample $\Phi$ at fixed $(R,Z)$ — not along the field, the wrong flow.

## 5.3 The Field-Line Map: Tracing and Interpolation

This section realizes the two factors of the decomposition of §5.2: the interpolated pullback $\Phi_{s_\alpha}^{*}$, and the finite difference in arc length.

**The interpolated pullback.** At a grid point $x_i$ on plane $k$, $\Phi_{s_\alpha}^{*}f$ is approximated by a sparse interpolation,

$$
\big(W^{(\alpha)}f\big)_{i}=\sum_{j} w^{(\alpha)}_{k}(i,j)\, f_{\,j,\,k+\alpha},
\qquad \alpha\in\{-2,-1,0,1,2\}.
$$

The field line traced from $(x_i,\varphi_k)$ to the neighbouring plane $k+\alpha$ lands off the grid, and so is interpolated as a weighted sum over surrounding mesh points; the weights $w^{(\alpha)}$ and indices are computed once (the geometry is static). Consistency requires the rows to sum to one (a partition of unity), reproducing constants. In the code $W^{(\alpha)}$ is `weighted_gather_sum(f, field_interp_indices, field_interp_weights)`, equally the CSR map `map_α` of genex; for $\alpha=0$ it is the identity (the local point, not interpolated).

**The arc-length finite difference.** The generator $\mathrm{d}/\mathrm{d}s$ is approximated, on the non-uniform nodes

$$
\{s_\alpha\}=\{-\ell_{mm},\,-\ell_{m},\,0,\,\ell_{p},\,\ell_{pp}\}
$$

(the field-line lengths to the footprints), by the Lagrange-derivative weights $c_\alpha=L_\alpha'(0)$. In the code $c_\alpha$ is `prefac_cd_y_α`, computed once by `monomials_first_derivative`.

**Putting them together,** the two factors join into the discrete parallel gradient,

$$
\boxed{\,b\cdot\nabla f\big|_{i,k}\ \approx\ \sum_{\alpha} c_\alpha^{(i,k)}\sum_{j} w^{(\alpha)}_{k}(i,j)\, f_{\,j,\,k+\alpha}\,.}
$$

This is the discrete representation of a pulled-back operator: five points along the field, hence fourth order in arc length, the interpolation order set by the stencil width. Its truncation is the concrete source, here, of the $+O(h^k)$ that Chapter 1 attached to $\mathrm{sample}_g$.

> **Definition 5.2 (Support of the parallel operator).** The support of the formula above is
> $$\sigma(b\cdot\nabla)=\text{halo}(\varphi,2)\ \vee\ \text{gather}(\text{mesh}),$$
> where $\text{halo}(\varphi,2)$ comes from the reach to neighbouring planes for $\alpha\in\{\pm1,\pm2\}$, and $\text{gather}(\text{mesh})$ from the footprint interpolation crossing a possible mesh-shard boundary. This concretely realizes two of the three kinds of §4.3, and makes precise what §2.2 and §4.2 meant by "$\mathcal{L}_{\mathrm{sv}}$ is local in $(\text{mesh},\varphi)$": local up to this fixed FCI stencil, whose reach is exactly this $\sigma$.

> **Remark (hyperdiffusion).** On the same field-line stencil genex places a second set of weights, `prefac_hyp_y_α` (from `monomials_fourth_derivative`), a fourth-derivative parallel hyperdiffusion that stabilizes the scheme. It shares the same $W^{(\alpha)}$ and the same $\sigma$, replacing only $c_\alpha$ by the fourth-derivative coefficients, and so changes neither the representation structure nor the communication bill of this section.

## 5.4 Reconstructing the Equilibrium: $\psi$ and B-Splines

The tracing of §5.3 must evaluate $b$ at arbitrary points. Now $b=B/|B|$, and $B$ is built from the poloidal flux $\psi(R,Z)$ and its gradient (the poloidal part $\propto(\partial_Z\psi,-\partial_R\psi)/R$), together with the toroidal field. The equilibrium supplies only $\{\psi(R_i,Z_j)\}$ on a source grid; the tracing needs $\psi$ and $\nabla\psi$ between the grid points. Hence a reconstruction.

> **Definition 5.3 (Spline reconstruction).** The cubic-B-spline interpolation $\iota_{\mathrm{sp}}:\mathbb{R}^{N_{\mathrm{src}}}\to\mathcal{W}$ carries the $\psi$ values on the source grid into a spline subspace $\mathcal{W}$; the result $\psi_{\mathrm{sp}}=\iota_{\mathrm{sp}}(\psi_{\mathrm{data}})$, and its gradient, may be evaluated at any $(R,Z)$. In the code this is `ParallaxBSpline2D`, returning `psi`, `psi_r`, `psi_z` through `dbvalu`, aligned with PARALLAX's `bspline-fortran`.

Here we meet a structure that holds nowhere else in the book. Chapter 1 declared the sampling $\pi_\Lambda$ to have no inverse; yet $\iota_{\mathrm{sp}}$ is a **genuine section**.

> **Proposition 5.1 (The one $\pi^{-1}$ that truly means something).** Let $\mathrm{samp}_{\mathrm{grid}}$ be evaluation at the source-grid points. Then
> $$\mathrm{samp}_{\mathrm{grid}}\circ\iota_{\mathrm{sp}}=\mathrm{id}\quad(\text{at the data points, i.e. interpolation}),$$
> so within the subspace $\mathcal{W}$, "sample then reconstruct" holds exactly. This is the one place in the program where $\pi^{-1}$ exists exactly.

It does not contradict Chapter 1, for two reasons, both to be stated. First, what is reconstructed here is the **static geometry** $\psi$, which belongs to the model (Chapter 2) and is computed once; on the dynamic side there is no "true continuous $f$" to recover, and the sampling there has indeed no inverse. Second, "exact" here means exact **onto the subspace** $\mathcal{W}$, not exact recovery of the true equilibrium: $\mathcal{W}$ itself approximates the truth to $O(h^k_{\mathrm{sp}})$. The two propositions stand together — $\iota_{\mathrm{sp}}$ is exact onto $\mathcal{W}$, and $\mathcal{W}\approx\psi_{\text{true}}+O(h^k)$.

With this, Chapter 5 closes. The whole geometry of the FCI representation — the choice §5.1 placed at the level of $\mathrm{sample}_g$ — is fixed, once, at mesh-generation time (the grid $g$ of Chapter 3), out of $\psi$: $\psi_{\mathrm{sp}}\to b\to$ field-line integration $\to$ the footprint maps $w^{(\alpha)}$ and field-line lengths $\ell_\alpha$ of the boxed formula of §5.3. The physical operator $[\![b\cdot\nabla]\!]$ was unchanged throughout; what changed is only its discrete matrix under this FCI chart — the full discharge, on the geometric side, of Chapter 1's coordinate independence.
