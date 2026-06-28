# Numerical Stability Analysis for VP Field Prediction and Galerkin Correction

This note summarizes the numerical stability mechanism of the field-solve
replacement scheme for 1D1V Vlasov-Poisson, together with the VP-informed
scalar model used to generate complex-plane stability-region diagrams.

The central point is:

$$
\boxed{
\text{we do not approximate the full kinetic state;}
\qquad
\text{we approximate the low-dimensional field feedback trace.}
}
$$

In a high-dimensional kinetic simulation, each stage field solve crosses the
moment-field interface

$$
f(x,v)
\xrightarrow{\mathcal M}
\rho(x)=\int f(x,v)\,dv
\xrightarrow{\mathcal S}
E(x).
$$

This is both a mathematical and computational bottleneck.  The moment map
\(\mathcal M\) collapses phase-space parallelism to a lower-dimensional field
trace, and the field solver \(\mathcal S\), such as Poisson, is global and
elliptic.  AMG-Krylov solvers can reduce the elliptic cost, but coarse-grid
operations and global reductions remain communication dominated.  The proposed
method reduces the number of repeated stage traversals of
\(\mathcal S\mathcal M\).

## Vlasov-Poisson Setting

The semi-discrete Vlasov-Poisson equation is written as

$$
\frac{df}{dt}
=
F(f,E[f])
=
-vD_x f + E[f]D_v f,
$$

where the field is obtained from the density moment:

$$
\rho[f](x)
=
\int f(x,v)\,dv,
$$

$$
-D_{xx}\phi
=
\rho[f]-\rho_0,
\qquad
E[f]=-D_x\phi.
$$

Fully coupled RK4 evaluates

$$
E_i=E[f_i]
$$

at every RK stage.  The predictor-corrector method replaces this stage solve
by

$$
E_i
\approx
E_i^p+\delta E_i^G,
$$

where \(E_i^p\) is a cubic endpoint-history predictor and
\(\delta E_i^G\) is a Galerkin correction in a recent defect subspace.

## Missing Field-Feedback Defect

Define the missing same-stage field feedback as

$$
d_i
=
E[f_i]-E_i^p.
$$

For a Galerkin projector \(\Pi\), the corrected residual is

$$
d_i^G
=
(I-\Pi)d_i.
$$

The Vlasov operator is linear in the field argument, so

$$
F(f_i,E[f_i]-d_i^G)-F(f_i,E[f_i])
=
-d_i^G D_v f_i.
$$

On a bounded set where

$$
\|D_v f_i\|\le M_v,
$$

we have

$$
\|F(f_i,E[f_i]-d_i^G)-F(f_i,E[f_i])\|
\le
M_v\|d_i^G\|.
$$

Thus the defect acts as an additional forcing in the stage equations.

For the one-step map, let \(S_{\mathrm{RK}}\) denote fully coupled RK4 and
let \(S_G\) denote the predictor-Galerkin method.  If

$$
\|DS_{\mathrm{RK}}(Y)\|
\le
1+\alpha_{\mathrm{RK}}\Delta t
$$

and

$$
\max_i \|D_Y d_i^G(Y)\|\le \epsilon_G,
$$

then the corrected method satisfies

$$
\|DS_G(Y)\|
\le
1+
\left(
\alpha_{\mathrm{RK}}+C_{\mathrm{def}}\epsilon_G
\right)\Delta t
+
O(\Delta t^2\epsilon_G).
$$

This is the stability bridge:

$$
\boxed{
\text{residual missing field feedback}
\Rightarrow
\text{extra numerical growth rate}.
}
$$

The goal of the Galerkin correction is therefore not to change the RK4
stability polynomial.  It reduces the perturbation of the one-step map caused
by the missing field solve.

## Raw Four-Frame Galerkin Basis

The practical low-memory version uses the same four endpoint frames already
needed by the cubic predictor.  Let

$$
D_n=
\begin{bmatrix}
d_n & d_{n-1} & d_{n-2} & d_{n-3}
\end{bmatrix},
$$

and

$$
\mathcal B_4(n)
=
\operatorname{range}(D_n).
$$

After QR or SVD orthonormalization, define the orthogonal projection

$$
\Pi_4:\mathcal H\to \mathcal B_4(n).
$$

The corrected residual is

$$
d_i^G
=
(I-\Pi_4)d_i.
$$

This avoids maintaining a large snapshot library.  The storage is

$$
O(4N),
$$

and the Gram or QR construction costs only a small number of inner products.
By contrast, a POD library with \(m\) snapshots costs \(O(mN)\) storage,
\(O(m^2N)\) covariance work, and \(O(m^3)\) dense eigensolve work.

## Local Defect-Manifold Assumption

The key assumption is not global low rank.  It is local-in-time smoothness of
the defect trajectory:

$$
\operatorname{dist}
\left(
d(t_n+c_i\Delta t),
\mathcal B_4(n)
\right)
\le
\eta_n.
$$

If the Hilbert-space-valued curve \(d(t)\) is four times differentiable, then
cubic interpolation gives

$$
d(t_n+c\Delta t)
=
\sum_{j=0}^{3}
\ell_j(c)d(t_{n-j})
+
R_4(c),
$$

with

$$
\|R_4(c)\|
\le
C_{\mathrm{int}}\Delta t^4
\max_{s\in[t_n-3\Delta t,t_n+\Delta t]}
\|d^{(4)}(s)\|.
$$

Since the interpolating combination lies in \(\mathcal B_4(n)\),

$$
\eta_n
\le
C_{\mathrm{int}}\Delta t^4
\max_s\|d^{(4)}(s)\|.
$$

Therefore

$$
\|d_i^G\|
=
O(\Delta t^4),
$$

and the one-step stability perturbation is

$$
C_{\mathrm{def}}\eta_n\Delta t
=
O(\Delta t^5).
$$

This matches the RK4 local truncation scale.  If the stage defect leaves the
recent four-frame span with \(O(1)\) distance, then the local Taylor regime is
already failing; at that point one should reduce \(\Delta t\), add filtering
or collisional smoothing, or perform a full stage field solve.

## Differential-Geometric Interpretation

The defect is a curve in a Hilbert space:

$$
\Gamma:t\mapsto d(t)\in\mathcal H.
$$

The four recent frames define a local time-delay secant subspace:

$$
\mathcal B_4(n)
=
\operatorname{span}
\{d(t_n),d(t_{n-1}),d(t_{n-2}),d(t_{n-3})\}.
$$

Taylor expansion shows that this subspace approximates the local third-order
osculating space

$$
\mathcal J_3(n)
=
\operatorname{span}
\{d_n,\dot d_n,\ddot d_n,d_n^{(3)}\}.
$$

Galerkin correction removes the tangential predictable part of the missing
feedback.  The remaining stability-relevant component is the normal residual:

$$
d_\perp(t_n+c\Delta t)
=
(I-\Pi_4)d(t_n+c\Delta t).
$$

Thus

$$
\boxed{
\text{predictable tangential defect is corrected;}
\qquad
\text{normal defect drives instability.}
}
$$

The corresponding geometric schematic is:

![defect geometry](figures/defect_geometry_cartoon.png)

## Predictor-Galerkin Complementarity

The cubic predictor and the Galerkin correction use the same four-frame
information in different ways.

The cubic predictor chooses one prescribed point in \(\mathcal B_4(n)\):

$$
d^p(c)
=
D_n\ell(c),
$$

where \(\ell(c)\) are the cubic endpoint-history weights.

The true stage defect decomposes as

$$
d(c)
=
\Pi_4d(c)
+
(I-\Pi_4)d(c).
$$

Therefore the pure predictor error is

$$
d(c)-d^p(c)
=
\underbrace{\left(\Pi_4d(c)-D_n\ell(c)\right)}_
{\text{in-span predictor mismatch}}
+
\underbrace{(I-\Pi_4)d(c)}_
{\text{normal geometric residual}}.
$$

The Galerkin correction removes the in-span mismatch and leaves only the
normal residual:

$$
d_G(c)
=
(I-\Pi_4)d(c).
$$

Because orthogonal projection is the best approximation in the four-frame
space,

$$
\|d_G(c)\|
\le
\|d(c)-D_n\ell(c)\|.
$$

This gives the complementarity mechanism:

1. If the four frames are nearly collinear, the defect trajectory is locally
   coherent, and the cubic predictor is already accurate.
2. If the four frames span a richer local space, the fixed cubic extrapolation
   can choose a poor in-span point, but Galerkin correction has enough local
   directions to compensate.
3. If the stage defect has a large normal component outside
   \(\mathcal B_4(n)\), neither pure prediction nor in-span Galerkin correction
   can recover it; this indicates that the time step is too large for the
   local defect geometry.

The mechanism is illustrated here:

![predictor Galerkin complementarity](figures/predictor_galerkin_complementarity.png)

## Why POD Is a Reference, Not the Main Algorithm

A larger snapshot-POD basis can be useful as an explanatory or benchmark
construction.  For a pool of \(m\) snapshots,

$$
C_m
=
\frac1m
\sum_{j=0}^{m-1}
d_{n-j}\otimes d_{n-j},
$$

and POD gives

$$
\Pi_r^{\mathrm{POD}}
=
\sum_{\ell=1}^{r}
u_\ell\otimes u_\ell.
$$

The in-pool residual energy is exactly the POD tail:

$$
\frac{
\sum_{j=0}^{m-1}
\|(I-\Pi_r^{\mathrm{POD}})d_{n-j}\|^2
}{
\sum_{j=0}^{m-1}
\|d_{n-j}\|^2
}
=
\frac{
\sum_{\ell>r}\lambda_\ell
}{
\sum_{\ell\ge1}\lambda_\ell
}.
$$

However, maintaining a large snapshot library is costly in kinetic
simulations.  The raw four-frame basis is preferred because it uses the
already-available predictor history.  POD remains useful for interpreting
what kind of spectrum would make a larger memory basis effective.

For Maxwellian phase mixing, the phase-mixed force profile is

$$
g(a)(v)=v e^{-iav},
\qquad
a=k v_{\mathrm{th}}\Delta t.
$$

Its Hermite energy concentrates around

$$
n\sim a^2.
$$

Thus a snapshot pool covering \(0\le a\le A\) has effective bandwidth

$$
N_{\mathrm{eff}}\sim A^2.
$$

This gives a VP-specific analogue of a spectral argument: stronger phase
mixing broadens the POD spectrum and requires larger rank.

![POD spectrum phase window scaling](figures/pod_spectrum_phase_window_scaling.png)

## VP-Informed Scalar Model Problem

A reviewer may expect a complex-plane stability-region plot.  For nonlinear
Vlasov-Poisson there is no universal Dahlquist region, because the linearized
operator depends on the frozen distribution.  We therefore construct a
VP-informed scalar split-feedback model.

Linearizing Vlasov-Poisson around a spatially homogeneous state \(f_0(v)\),
each Fourier mode satisfies

$$
\partial_t g_k
+
ikv\,g_k
+
E_k\partial_v f_0
=
0,
$$

with

$$
ikE_k
=
\int g_k(v)\,dv.
$$

This has two VP-specific pieces:

1. skew transport or phase mixing, represented by \(ikv\);
2. Poisson field feedback, smoothed by \(1/k\) and generated through a moment.

The scalar proxy is

$$
y'
=
\lambda_T y+\lambda_E y,
$$

where

$$
z_T=\Delta t\lambda_T=i\omega,
\qquad
\omega=kv\Delta t,
$$

and

$$
z_E=\Delta t\lambda_E
$$

represents the Poisson field-feedback strength.

The RK stages evaluate transport at the same-stage state, while field feedback
is partially recovered:

$$
k_i
=
\lambda_T y_i
+
\lambda_E
\left[
\alpha y_i
+
(1-\alpha)y_i^p
\right].
$$

Here \(y_i^p\) is the cubic endpoint-history prediction.  The parameter
\(\alpha\) encodes the amount of recovered same-stage feedback:

$$
\alpha=0
\quad\text{pure prediction},
$$

$$
\alpha=1
\quad\text{fully coupled RK4}.
$$

For the raw four-frame basis, \(\alpha\) should be phase dependent:

$$
\alpha_4^{\mathrm{raw}}(a)
=
\frac{
\|P_{\mathcal B_4}g(a)\|^2
}{
\|g(a)\|^2
},
$$

where

$$
\mathcal B_4
=
\operatorname{span}
\{g(0),g(\delta a),g(2\delta a),g(3\delta a)\}.
$$

The scalar model is lifted to a four-history companion matrix because the
cubic predictor uses endpoint history:

$$
\begin{bmatrix}
y_{n+1}\\
y_n\\
y_{n-1}\\
y_{n-2}
\end{bmatrix}
=
A(z_E,i\omega,\alpha)
\begin{bmatrix}
y_n\\
y_{n-1}\\
y_{n-2}\\
y_{n-3}
\end{bmatrix}.
$$

The complex-plane stability region is defined by

$$
\rho(A(z_E,i\omega,\alpha))\le 1.
$$

This plot is not a complete nonlinear VP stability theorem.  It is a
VP-structured diagnostic: the vertical axis is the transport phase
\(\omega=kv\Delta t\), the horizontal axis is field-feedback strength \(z_E\),
and \(\alpha\) models the amount of same-stage feedback recovered by the
Galerkin correction.

## Complex-Plane Stability Results

As a sanity check, the RK4 3/8 stability region is:

![RK4 3/8 stability region](figures/rk4_38_stability_region.png)

For a generic recovered-feedback scalar model, the stability regions move
from pure extrapolation toward fully coupled RK4 as the same-stage recovery
fraction increases:

![recovery complex regions](figures/recovery_complex_stability_regions.png)

The VP-informed scalar model uses the split

$$
z=z_E+i\omega,
$$

where \(i\omega\) is the transport phase and \(z_E\) is the field-feedback
strength.  The raw four-frame version is:

![VP-informed four-frame complex regions](figures/vp_informed_complex_regions_four_frame_prior.png)

The corresponding four-frame capture prior is:

![raw four-frame capture prior](figures/raw_four_frame_capture_prior.png)

For comparison, one may also use a Maxwellian-Hermite physics prior:

![Maxwellian Hermite capture prior](figures/maxwellian_hermite_capture_prior.png)

and a snapshot-POD prior:

![VP-informed POD prior](figures/vp_informed_complex_regions_pod_prior.png)

The paper should emphasize the raw four-frame result as the algorithmic model,
and use the POD/Hermite variants only as interpretive references.

## Interpretation of the Stability Regions

The complex-plane diagrams should be interpreted conservatively.

They do not say:

$$
\text{this is the absolute stability region of nonlinear VP}.
$$

They say:

$$
\text{this is the stability region of a VP-informed frozen split-feedback proxy}.
$$

The proxy preserves the three structures needed for the paper's stability
argument:

1. the transport contribution is imaginary and phase-mixing-like;
2. the field contribution is a separate feedback channel;
3. Galerkin correction acts only on the missing same-stage field feedback.

The diagrams show the expected mechanism:

$$
\text{pure predictor}
\quad\to\quad
\text{missing same-stage feedback},
$$

$$
\text{Galerkin correction}
\quad\to\quad
\text{partial recovery of same-stage feedback},
$$

$$
\text{full RK4}
\quad\to\quad
\text{zero missing field-feedback defect}.
$$

In the raw four-frame model, recovery is strong only when the current
phase-mixed force direction remains close to the span of the last four
directions.  This matches the local defect-manifold assumption used in the
stability proof.

## Final Stability Statement

The numerical stability mechanism can be summarized as:

$$
\boxed{
\|DS_G(Y)\|
\le
1+
\left(
\alpha_{\mathrm{RK}}
+
C_{\mathrm{def}}
\operatorname{dist}
\left(
d_{\mathrm{stage}},
\mathcal B_4(n)
\right)
\right)\Delta t
+
\cdots
}
$$

If the stage defect remains close to the recent four-frame defect geometry,
then

$$
\operatorname{dist}
\left(
d_{\mathrm{stage}},
\mathcal B_4(n)
\right)
=
O(\Delta t^4),
$$

and the extra growth caused by replacing the field solve is

$$
O(\Delta t^5).
$$

Therefore the Galerkin-corrected predictor preserves the fully coupled RK4
stability behavior up to the same local order, while avoiding repeated stage
field solves.  Instability appears when the stage field-feedback defect
develops a large normal component outside the recent four-frame subspace,
which is precisely the regime where the time step is too large for the local
VP defect geometry.
