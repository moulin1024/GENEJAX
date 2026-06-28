# Stability for the 1D1V Vlasov-Poisson Scheme

This note is restricted to the semi-discrete 1D1V Vlasov-Poisson problem.  We
first record the textbook zero-stability argument for the RK4 3/8-rule, because
this is the time integrator used in the Vlasov-Poisson implementation.  The
later stability argument should specialize this estimate to the Vlasov-Poisson
stage map with cubic Poisson prediction and Galerkin Poisson correction.

## RK4 3/8-Rule Zero-Stability Warm-Up

Consider the ODE

$$
y' = F(t,y),
$$

and assume that \(F\) is Lipschitz in the state variable:

$$
\|F(t,y)-F(t,z)\|
\le
L\|y-z\|.
$$

The RK4 3/8-rule stages are

$$
Y_1 = y_n,
$$

$$
Y_2 = y_n + \frac{\Delta t}{3}K_1,
$$

$$
Y_3 = y_n + \Delta t\left(-\frac{1}{3}K_1+K_2\right),
$$

$$
Y_4 = y_n + \Delta t\left(K_1-K_2+K_3\right),
$$

with

$$
K_i = F(t_n+c_i\Delta t,Y_i),
$$

where

$$
c_1=0,\qquad c_2=\frac{1}{3},\qquad c_3=\frac{2}{3},\qquad c_4=1.
$$

The step update is

$$
y_{n+1}
=
y_n
+
\frac{\Delta t}{8}
\left(K_1+3K_2+3K_3+K_4\right).
$$

Let \(z_n\) be a second input and let \(Z_i\), \(H_i\) denote the corresponding
stages and stage slopes:

$$
H_i = F(t_n+c_i\Delta t,Z_i).
$$

Define

$$
e_0 = \|y_n-z_n\|,
\qquad
e_i = \|Y_i-Z_i\|.
$$

Stage 1 gives

$$
e_1=e_0.
$$

For stage 2,

$$
e_2
\le
e_0
+
\frac{\Delta t}{3}
\|K_1-H_1\|.
$$

Using the Lipschitz bound,

$$
e_2
\le
e_0
+
\frac{L\Delta t}{3}e_1
=
\left(1+\frac{L\Delta t}{3}\right)e_0.
$$

For stage 3,

$$
e_3
\le
e_0
+
\Delta t
\left(
\frac{1}{3}\|K_1-H_1\|
+
\|K_2-H_2\|
\right).
$$

Therefore

$$
e_3
\le
e_0
+
L\Delta t
\left(
\frac{1}{3}e_1
+
e_2
\right).
$$

Substituting the bounds for \(e_1\) and \(e_2\),

$$
e_3
\le
\left[
1
+
\frac{L\Delta t}{3}
+
L\Delta t
\left(1+\frac{L\Delta t}{3}\right)
\right]e_0.
$$

For stage 4,

$$
e_4
\le
e_0
+
\Delta t
\left(
\|K_1-H_1\|
+
\|K_2-H_2\|
+
\|K_3-H_3\|
\right).
$$

Hence

$$
e_4
\le
e_0
+
L\Delta t(e_1+e_2+e_3).
$$

For \(0\le \Delta t \le \Delta t_0\), the stage bounds imply that there is a
constant \(C_s\), independent of \(\Delta t\), such that

$$
e_i \le C_s e_0,
\qquad i=1,2,3,4.
$$

Now compare the two RK updates:

$$
y_{n+1}-z_{n+1}
=
y_n-z_n
+
\frac{\Delta t}{8}
\left[
(K_1-H_1)
+3(K_2-H_2)
+3(K_3-H_3)
+(K_4-H_4)
\right].
$$

Taking norms and applying the Lipschitz estimate,

$$
\|y_{n+1}-z_{n+1}\|
\le
e_0
+
\frac{L\Delta t}{8}
\left(e_1+3e_2+3e_3+e_4\right).
$$

Using \(e_i\le C_s e_0\),

$$
\|y_{n+1}-z_{n+1}\|
\le
\left(1+C\Delta t\right)e_0.
$$

That is,

$$
\|\Psi_{\Delta t}(y_n)-\Psi_{\Delta t}(z_n)\|
\le
\left(1+C\Delta t\right)\|y_n-z_n\|.
$$

This is the standard zero-stability estimate for the one-step RK4 3/8-rule on
a Lipschitz ODE.  Since the method is one-step, no additional root condition is
needed, unlike for linear multistep methods.

## Matrix Form of the Same Argument

The RK4 3/8-rule Butcher matrix is

$$
A =
\begin{pmatrix}
0 & 0 & 0 & 0 \\
\frac{1}{3} & 0 & 0 & 0 \\
-\frac{1}{3} & 1 & 0 & 0 \\
1 & -1 & 1 & 0
\end{pmatrix},
$$

and

$$
b =
\begin{pmatrix}
\frac{1}{8}\\
\frac{3}{8}\\
\frac{3}{8}\\
\frac{1}{8}
\end{pmatrix}.
$$

Let \(Y=(Y_1,Y_2,Y_3,Y_4)\) and \(Z=(Z_1,Z_2,Z_3,Z_4)\).  In a product norm,
the stage equations imply

$$
\|Y-Z\|
\le
\|\mathbf{1}\|\,\|y_n-z_n\|
+
\Delta t\,L\,\|A\|\,\|Y-Z\|.
$$

If

$$
\Delta t\,L\,\|A\| < 1,
$$

then

$$
\|Y-Z\|
\le
\frac{\|\mathbf{1}\|}{1-\Delta t L\|A\|}
\|y_n-z_n\|.
$$

The update equation gives

$$
\|\Psi_{\Delta t}(y_n)-\Psi_{\Delta t}(z_n)\|
\le
\|y_n-z_n\|
+
\Delta t\,L\,\|b\|\,\|Y-Z\|.
$$

Therefore, for sufficiently small \(\Delta t\),

$$
\|\Psi_{\Delta t}(y_n)-\Psi_{\Delta t}(z_n)\|
\le
\left(1+C\Delta t\right)\|y_n-z_n\|.
$$

For Vlasov-Poisson, the vector field in this warm-up will be replaced by

$$
F(t,f) = \mathcal{K}(t,f,S(f)),
$$

where

$$
S(f)=L^{-1}q(f)
$$

is the discrete Poisson solve on the zero-mean subspace.  The next step is not
to prove a general theorem for arbitrary field-coupled systems, but to prove a
Vlasov-Poisson estimate for the actual extended state

$$
Y_n =
\left(
f_n,
\phi_n,\phi_{n-1},\phi_{n-2},\phi_{n-3},
\mathcal{M}_n
\right),
$$

where \(\mathcal{M}_n\) is the recycled Poisson correction memory.  The target
bound is

$$
\|Y_{n+1}-\widehat{Y}_{n+1}\|
\le
(1+C\Delta t)\|Y_n-\widehat{Y}_n\|.
$$

## Vlasov-Poisson Extended State

For the 1D1V semi-discrete Vlasov-Poisson problem, write

$$
\dot f = \mathcal{K}(t,f,\phi),
$$

$$
L\phi = q(f),
$$

where

$$
L=-D_{xx},
\qquad
q(f)=\rho(f)-\langle \rho(f)\rangle .
$$

On the zero-mean subspace, assume \(L^{-1}\) is bounded.  The Poisson solve is

$$
S(f)=L^{-1}q(f).
$$

The numerical method carries the extended state

$$
Y_n =
\left(
f_n,
\mathcal{H}_n,
\mathcal{M}_n
\right),
$$

where the endpoint field history is

$$
\mathcal{H}_n =
(\phi_n,\phi_{n-1},\phi_{n-2},\phi_{n-3}),
$$

and the recycled Galerkin memory is

$$
\mathcal{M}_n =
\{(\delta\phi^{(r)},\delta q^{(r)})\}_{r=1}^{R}.
$$

Use a weighted max norm

$$
\|Y_n\|
=
\max
\left\{
\|f_n\|,
\gamma_H\|\mathcal{H}_n\|_\infty,
\gamma_M\|\mathcal{M}_n\|_\infty
\right\},
$$

with

$$
\|\mathcal{H}_n\|_\infty
=
\max_{0\le \ell\le 3}
\|\phi_{n-\ell}\|,
$$

and

$$
\|\mathcal{M}_n\|_\infty
=
\max_{1\le r\le R}
\left(
\|\delta\phi^{(r)}\|
+
\|\delta q^{(r)}\|
\right).
$$

The weights \(\gamma_H>0\) and \(\gamma_M>0\) are fixed constants chosen below.
Since the state is finite-dimensional and the history and memory ranks are
fixed, this is equivalent to any other product norm, but it makes the shift
updates nonexpansive.

## Assumptions

The following assumptions are used for the zero-stability estimate.

1. The numerical and comparison trajectories remain in a bounded set
   \(\mathcal{B}\) of semi-discrete states.
2. The discrete Poisson inverse is bounded on the zero-mean subspace.
3. The Vlasov RHS is Lipschitz on \(\mathcal{B}\):

$$
\|\mathcal{K}(t,f,\phi)-\mathcal{K}(t,g,\psi)\|
\le
C_K(\|f-g\|+\|\phi-\psi\|).
$$

4. The Galerkin correction map has fixed rank and is locally Lipschitz in the
   memory.  This excludes rank switching caused by tolerance thresholds.
5. The time step satisfies \(0\le \Delta t\le \Delta t_0\), with
   \(\Delta t_0\) small enough for the stage estimates below.

The fixed-rank assumption is important.  The implementation may skip memory
updates when a defect norm is below a tolerance.  That adaptive branch is not
globally Lipschitz at the switching surface.  The theorem below applies to the
fixed-rank theoretical method, or to intervals where the adaptive method does
not switch rank.

## Lipschitz Poisson Solve

Since \(q\) is a linear velocity-integration and mean-removal operator, there
is a constant \(C_q\) such that

$$
\|q(f)-q(g)\|
\le
C_q\|f-g\|.
$$

Therefore

$$
\|S(f)-S(g)\|
=
\|L^{-1}(q(f)-q(g))\|
\le
\|L^{-1}\|C_q\|f-g\|.
$$

Thus

$$
\|S(f)-S(g)\|
\le
C_S\|f-g\|.
$$

## Lipschitz Cubic Predictor

At an RK stage \(c_i\in\{0,1/3,2/3,1\}\), the cubic endpoint predictor is

$$
\phi_i^p
=
\sum_{\ell=0}^{3}
L_\ell(c_i)\phi_{n-\ell}.
$$

For two histories \(\mathcal{H}_n\) and \(\widehat{\mathcal{H}}_n\),

$$
\|\phi_i^p-\widehat{\phi}_i^p\|
\le
\sum_{\ell=0}^{3}
|L_\ell(c_i)|
\|\phi_{n-\ell}-\widehat{\phi}_{n-\ell}\|.
$$

Hence

$$
\|\phi_i^p-\widehat{\phi}_i^p\|
\le
C_P
\|\mathcal{H}_n-\widehat{\mathcal{H}}_n\|_\infty,
$$

where

$$
C_P =
\max_{c_i\in\{0,1/3,2/3,1\}}
\sum_{\ell=0}^{3}|L_\ell(c_i)|.
$$

This is a fixed constant.

## Lipschitz Poisson Residual

For a stage distribution \(f_i\), define the predicted Poisson residual

$$
r_i = q(f_i)-L\phi_i^p.
$$

For another stage \(\widehat f_i\) and predicted field
\(\widehat\phi_i^p\),

$$
\|r_i-\widehat r_i\|
\le
\|q(f_i)-q(\widehat f_i)\|
+
\|L(\phi_i^p-\widehat\phi_i^p)\|.
$$

Using the bounds above,

$$
\|r_i-\widehat r_i\|
\le
C_q\|f_i-\widehat f_i\|
+
\|L\|C_P
\|\mathcal{H}_n-\widehat{\mathcal{H}}_n\|_\infty.
$$

Thus

$$
\|r_i-\widehat r_i\|
\le
C
\left(
\|f_i-\widehat f_i\|
+
\|\mathcal{H}_n-\widehat{\mathcal{H}}_n\|_\infty
\right).
$$

## Lipschitz Galerkin Poisson Correction

For a fixed memory \(\mathcal{M}\), let \(B_\mathcal{M}\) denote the
orthonormalized recycled field basis.  The Galerkin correction is

$$
\delta\phi_i^G
=
G_{\mathcal{M}}(r_i),
$$

where

$$
G_{\mathcal{M}}(r)
=
B_\mathcal{M}
\arg\min_\alpha
\left\|
r-LB_\mathcal{M}\alpha
\right\|_W^2
+
\lambda\|\alpha\|_2^2.
$$

For fixed \(B_\mathcal{M}\), this is a linear map of \(r\).  With regularization
or a uniformly bounded pseudoinverse on the active subspace, there is a
constant \(C_G\) such that

$$
\|G_{\mathcal{M}}(r)-G_{\mathcal{M}}(\widehat r)\|
\le
C_G\|r-\widehat r\|.
$$

For two nearby fixed-rank memories, assume the basis construction and reduced
solve are locally Lipschitz:

$$
\|G_{\mathcal{M}}(r)-G_{\widehat{\mathcal{M}}}(\widehat r)\|
\le
C_G\|r-\widehat r\|
+
C_M\|\mathcal{M}-\widehat{\mathcal{M}}\|_\infty.
$$

Combining this with the residual estimate gives

$$
\|\delta\phi_i^G-\widehat{\delta\phi}_i^G\|
\le
C
\left(
\|f_i-\widehat f_i\|
+
\|\mathcal{H}_n-\widehat{\mathcal{H}}_n\|_\infty
+
\|\mathcal{M}_n-\widehat{\mathcal{M}}_n\|_\infty
\right).
$$

The corrected stage field is

$$
\widetilde\phi_i
=
\phi_i^p+\delta\phi_i^G.
$$

Therefore

$$
\|\widetilde\phi_i-\widehat{\widetilde\phi}_i\|
\le
C
\left(
\|f_i-\widehat f_i\|
+
\|\mathcal{H}_n-\widehat{\mathcal{H}}_n\|_\infty
+
\|\mathcal{M}_n-\widehat{\mathcal{M}}_n\|_\infty
\right).
$$

## Stage RHS Bound

The stage slopes are

$$
K_i =
\mathcal{K}(t_n+c_i\Delta t,f_i,\widetilde\phi_i).
$$

By the Vlasov RHS Lipschitz assumption,

$$
\|K_i-\widehat K_i\|
\le
C_K
\left(
\|f_i-\widehat f_i\|
+
\|\widetilde\phi_i-\widehat{\widetilde\phi}_i\|
\right).
$$

Thus

$$
\|K_i-\widehat K_i\|
\le
C
\left(
\|f_i-\widehat f_i\|
+
\|\mathcal{H}_n-\widehat{\mathcal{H}}_n\|_\infty
+
\|\mathcal{M}_n-\widehat{\mathcal{M}}_n\|_\infty
\right).
$$

Let

$$
E_n =
\|Y_n-\widehat Y_n\|.
$$

Since \(E_n\) controls the initial distribution, history, and memory
differences, the stage RHS estimate can be written as

$$
\|K_i-\widehat K_i\|
\le
C
\left(
\|f_i-\widehat f_i\|
+
E_n
\right).
$$

## RK Stage Stability for Vlasov-Poisson

For the 3/8-rule,

$$
f_1=f_n,
$$

$$
f_2=f_n+\frac{\Delta t}{3}K_1,
$$

$$
f_3=f_n+\Delta t\left(-\frac{1}{3}K_1+K_2\right),
$$

$$
f_4=f_n+\Delta t(K_1-K_2+K_3).
$$

Define

$$
d_i=\|f_i-\widehat f_i\|.
$$

Then

$$
d_1\le E_n.
$$

For stage 2,

$$
d_2
\le
E_n
+
\frac{\Delta t}{3}\|K_1-\widehat K_1\|
\le
(1+C\Delta t)E_n.
$$

For stage 3,

$$
d_3
\le
E_n
+
\Delta t
\left(
\frac{1}{3}\|K_1-\widehat K_1\|
+
\|K_2-\widehat K_2\|
\right).
$$

Using the stage RHS estimate and the bound for \(d_2\),

$$
d_3
\le
C_s E_n
$$

for \(0\le\Delta t\le\Delta t_0\).  The same argument gives

$$
d_4
\le
C_s E_n.
$$

Consequently,

$$
\|K_i-\widehat K_i\|
\le
C_s E_n,
\qquad i=1,2,3,4.
$$

The distribution update is

$$
f_{n+1}
=
f_n
+
\frac{\Delta t}{8}
(K_1+3K_2+3K_3+K_4).
$$

Therefore

$$
\|f_{n+1}-\widehat f_{n+1}\|
\le
\|f_n-\widehat f_n\|
+
\frac{\Delta t}{8}
\left(
\|K_1-\widehat K_1\|
+3\|K_2-\widehat K_2\|
+3\|K_3-\widehat K_3\|
+\|K_4-\widehat K_4\|
\right).
$$

Since \(\|f_n-\widehat f_n\|\le E_n\),

$$
\|f_{n+1}-\widehat f_{n+1}\|
\le
(1+C\Delta t)E_n.
$$

## Endpoint Solve and History Update

At the end of the step, the algorithm performs one true Poisson solve:

$$
\phi_{n+1}=S(f_{n+1}).
$$

Thus

$$
\|\phi_{n+1}-\widehat\phi_{n+1}\|
\le
C_S
\|f_{n+1}-\widehat f_{n+1}\|
\le
C_S(1+C\Delta t)E_n.
$$

The history update is the shift

$$
(\phi_n,\phi_{n-1},\phi_{n-2},\phi_{n-3})
\mapsto
(\phi_{n+1},\phi_n,\phi_{n-1},\phi_{n-2}).
$$

Therefore

$$
\|\mathcal{H}_{n+1}-\widehat{\mathcal{H}}_{n+1}\|_\infty
\le
\max
\left\{
\|\phi_{n+1}-\widehat\phi_{n+1}\|,
\|\mathcal{H}_{n}-\widehat{\mathcal{H}}_{n}\|_\infty
\right\}.
$$

Choose the history weight so that

$$
\gamma_H C_S \le 1.
$$

Using the bound for \(f_{n+1}\),

$$
\gamma_H
\|\mathcal{H}_{n+1}-\widehat{\mathcal{H}}_{n+1}\|_\infty
\le
(1+C\Delta t)E_n.
$$

## Memory Update

The endpoint memory update appends the new defect pair

$$
\delta\phi_{n+1}
=
\phi_{n+1}-\phi_{n+1}^p,
$$

and

$$
\delta q_{n+1}
=
q(f_{n+1})-q_{n+1}^p.
$$

Here \(\phi_{n+1}^p\) and \(q_{n+1}^p\) are endpoint cubic predictions from
the previous endpoint histories.  The prediction maps are Lipschitz, \(S\) is
Lipschitz, and \(q\) is Lipschitz.  Hence

$$
\|\delta\phi_{n+1}-\widehat{\delta\phi}_{n+1}\|
+
\|\delta q_{n+1}-\widehat{\delta q}_{n+1}\|
\le
C_D(1+C\Delta t)E_n,
$$

for a constant \(C_D\) depending on the Poisson solve, charge map, endpoint
predictor weights, and the chosen \(\gamma_H\).  For a fixed-rank FIFO
append/drop memory update,

$$
\|\mathcal{M}_{n+1}-\widehat{\mathcal{M}}_{n+1}\|_\infty
\le
\max
\left\{
\|\mathcal{M}_{n}-\widehat{\mathcal{M}}_{n}\|_\infty,
C_D(1+C\Delta t)E_n
\right\}.
$$

Choose the memory weight so that

$$
\gamma_M C_D \le 1.
$$

Then

$$
\gamma_M
\|\mathcal{M}_{n+1}-\widehat{\mathcal{M}}_{n+1}\|_\infty
\le
(1+C\Delta t)E_n.
$$

Again, this excludes discontinuous rank switching at tolerance thresholds.

## Vlasov-Poisson Zero-Stability Theorem

Under the assumptions above, the extended one-step map for the semi-discrete
1D1V Vlasov-Poisson cubic predictor plus Galerkin corrector is zero-stable on
bounded fixed-rank intervals.  That is, for sufficiently small \(\Delta t\),
there is a constant \(C\), independent of \(\Delta t\), such that

$$
\|Y_{n+1}-\widehat Y_{n+1}\|
\le
(1+C\Delta t)\|Y_n-\widehat Y_n\|.
$$

The estimate is local in the usual nonlinear sense: it holds while both
extended trajectories remain in the bounded set where the Poisson solve,
Vlasov RHS, Galerkin basis construction, and memory update are Lipschitz.

## From Missing Field-Feedback Defect to Stability Margin

The zero-stability estimate above proves that the extended one-step map is
Lipschitz.  It does not yet explain why reducing the predictor defect should
improve the practical stability margin.  That link comes from viewing the
missing same-stage field feedback as a perturbation of the fully coupled RK4
stage map.

Let \(S_{\mathrm{RK}}\) denote the fully coupled RK4 3/8 one-step map, where
the Poisson equation is solved consistently at every stage.  Let \(S_R\)
denote the cubic predictor plus rank-\(R\) Galerkin corrector one-step map.
At stage \(i\), write the field used by the corrected method as

$$
E_{i,R}
=
E_i^{\mathrm{RK}} - d_{i,R},
$$

where

$$
d_{i,R}
=
(I-\Pi_R)d_i
$$

is the residual missing field-feedback defect after Galerkin projection.  For
pure cubic prediction, \(\Pi_R=0\) and \(d_{i,R}=d_i\).  For fully coupled
RK4, \(d_{i,R}=0\).

The semi-discrete Vlasov operator is

$$
F(f,E)
=
-vD_x f + E D_v f.
$$

Thus the only direct perturbation caused by the missing field feedback is

$$
F(f_i,E_i^{\mathrm{RK}}-d_{i,R})
-
F(f_i,E_i^{\mathrm{RK}})
=
-d_{i,R}D_v f_i.
$$

On a bounded set where

$$
\|D_v f_i\|\le M_v,
$$

we have the stage forcing estimate

$$
\|F(f_i,E_i^{\mathrm{RK}}-d_{i,R})
-
F(f_i,E_i^{\mathrm{RK}})\|
\le
M_v\|d_{i,R}\|.
$$

Therefore the one-step map differs from fully coupled RK4 by

$$
\|S_R(Y)-S_{\mathrm{RK}}(Y)\|
\le
C_{\mathrm{rk}}\Delta t
\max_i \|d_{i,R}\|
+O(\Delta t^2\max_i\|d_{i,R}\|),
$$

where \(C_{\mathrm{rk}}\) depends on the RK weights, the stage Lipschitz
constants, and the bound \(M_v\), but not on \(\Delta t\).

For stability we apply the same estimate to the Fréchet derivatives of the
one-step maps.  Assume the fully coupled RK4 map satisfies, in the norm used
above,

$$
\|DS_{\mathrm{RK}}(Y)\|
\le
1+\alpha_{\mathrm{RK}}\Delta t
$$

on the bounded set of interest.  If the residual defect map is differentiable
or locally Lipschitz and satisfies

$$
\max_i
\|D_Y d_{i,R}(Y)\|
\le
\epsilon_R,
$$

then

$$
\|DS_R(Y)-DS_{\mathrm{RK}}(Y)\|
\le
C_{\mathrm{def}}\Delta t\,\epsilon_R
+O(\Delta t^2\epsilon_R).
$$

Consequently,

$$
\|DS_R(Y)\|
\le
1+
\left(
\alpha_{\mathrm{RK}}
+
C_{\mathrm{def}}\epsilon_R
\right)\Delta t
+O(\Delta t^2\epsilon_R).
$$

This is the desired link:

$$
\boxed{
\text{residual missing defect}
\quad\Longrightarrow\quad
\text{extra numerical growth rate}
}
$$

The cubic predictor has \(\epsilon_R=\epsilon_0\).  The Galerkin-corrected
method has

$$
\epsilon_R
=
\max_i\|D_Y(I-\Pi_R)d_i(Y)\|.
$$

If the defect is smooth in the field basis and \(\Pi_R\) captures the first
\(R\) modes, then a standard projection-tail estimate gives

$$
\epsilon_R
\lesssim
R^{-r}\|D_Yd\|_{H^r}
$$

for Sobolev-regular defects, and

$$
\epsilon_R
\lesssim
e^{-\sigma R}\|D_Yd\|_{\sigma}
$$

for analytic defects.

Hence Galerkin correction improves stability not by changing the RK4
stability polynomial, but by reducing the defect-induced perturbation of the
one-step map.  A sufficient practical stability condition is

$$
\alpha_{\mathrm{RK}} + C_{\mathrm{def}}\epsilon_R \le 0
$$

in a contractive norm, or more generally

$$
C_{\mathrm{def}}\epsilon_R < m
$$

when the fully coupled method has a stability margin \(m\).  This makes the
rank dependence explicit:

$$
C_{\mathrm{def}}R^{-r}\|D_Yd\|_{H^r} < m
$$

or, in the analytic case,

$$
C_{\mathrm{def}}e^{-\sigma R}\|D_Yd\|_{\sigma} < m.
$$

This is the theoretical bridge between the Galerkin defect-projection picture
and the observed stability improvement.

## VP-Informed Complex-Plane Proxy

A reviewer may still expect a complex-plane stability plot.  For nonlinear
Vlasov-Poisson there is no universal Dahlquist stability region, because the
linearized operator depends on the frozen distribution \(f\).  However, one
can build a model problem that keeps the specific VP structure more faithfully
than the scalar equation \(y'=\lambda y\).

Linearizing around a spatially homogeneous state \(f_0(v)\), each spatial
Fourier mode satisfies

$$
\partial_t g_k
+
ikv\,g_k
+
E_k\,\partial_v f_0
=
0,
$$

with

$$
ikE_k
=
\int g_k(v)\,dv.
$$

Thus the linearized VP operator has two distinct parts:

1. a skew transport/phase-mixing part \(ikv\);
2. a Poisson field-feedback part, smoothed by \(1/k\) and low-rank in velocity
   through the density moment \(\int g_k\,dv\).

The corresponding scalar split-feedback proxy is

$$
y'
=
\lambda_T y+\lambda_E y,
$$

where

$$
z_T=\Delta t\,\lambda_T=i\omega,
\qquad
\omega=kv\Delta t,
$$

and \(z_E=\Delta t\,\lambda_E\) represents the Poisson field feedback.  In the
RK stages, the transport part is evaluated at the same-stage RK state, while
the field-feedback part is only partially recovered:

$$
k_i
=
\lambda_T y_i
+
\lambda_E
\left[
\alpha_R y_i
+
(1-\alpha_R)y_i^p
\right].
$$

Here \(y_i^p\) is the cubic endpoint-history prediction.  The parameter
\(\alpha_R\) is a proxy for Galerkin capture of the missing field feedback:

$$
\alpha_R=0
\quad\text{for pure prediction},
$$

$$
\alpha_R=1
\quad\text{for fully coupled RK4},
$$

and, under a Sobolev tail prior,

$$
1-\alpha_R
\simeq
(R+1)^{-r}.
$$

This proxy gives a complex-plane plot in the variables

$$
z=z_E+i\omega.
$$

The plot should be interpreted as follows:

- the vertical axis is the VP transport phase \(kv\Delta t\);
- the horizontal axis is the field-feedback strength \(z_E\);
- Galerkin rank changes the same-stage recovery fraction \(\alpha_R\);
- the Poisson smoothing constraint can be overlaid as a band in which
  \(|z_E|\) becomes smaller relative to large \(|kv\Delta t|\).

This is not a complete nonlinear VP stability theorem, but it is a
VP-structured complex-plane diagnostic.  It connects the familiar stability
region language to the actual mechanism of the method: predicted Poisson
feedback perturbs the same-stage field coupling, and Galerkin correction
reduces that perturbation.

### Maxwellian-Hermite Capture Prior

The recovery fraction \(\alpha_R\) should not be chosen arbitrarily.  A more
physics-informed choice is obtained from the velocity structure of the
linearized VP force term.

For the normalized Maxwellian

$$
M(v)
=
\frac{1}{\sqrt{2\pi}}e^{-v^2/2},
$$

the field-force direction is

$$
\partial_vM(v)=-vM(v).
$$

After transport over a dimensionless phase-mixing parameter

$$
a=k v_{\mathrm{th}}\Delta t,
$$

the weighted velocity profile has the form

$$
v e^{-iav}.
$$

Let \(\{H_n\}_{n\ge 0}\) be the orthonormal probabilists' Hermite basis in
\(L^2(M\,dv)\).  Define the rank-\(R\) Galerkin capture prior by the Hermite
energy fraction

$$
\alpha_R(a)
=
\sum_{n=1}^{R}
\left|
\left\langle
v e^{-iav},H_n
\right\rangle_M
\right|^2.
$$

The mode \(n=0\) is omitted because the un-mixed Maxwellian force direction
is \(H_1\), not the density mode.  Using the identity

$$
\mathbb{E}\left[H_n(V)e^{tV}\right]
=
t^n e^{t^2/2},
\qquad
V\sim\mathcal{N}(0,1),
$$

and differentiating with respect to \(t\), one obtains for \(n\ge 1\)

$$
\left|
\left\langle
v e^{-iav},H_n
\right\rangle_M
\right|^2
=
e^{-a^2}
\frac{
a^{2n-2}(n-a^2)^2
}{
n!
}.
$$

Thus

$$
\boxed{
\alpha_R(a)
=
\sum_{n=1}^{R}
e^{-a^2}
\frac{
a^{2n-2}(n-a^2)^2
}{
n!
}
}
$$

with

$$
0\le \alpha_R(a)\le 1.
$$

This prior has the correct VP behavior.  For weak phase mixing
\(a\approx 0\), rank \(R=1\) captures the Maxwellian force direction almost
exactly.  As \(a\) grows, phase mixing transfers energy into higher Hermite
modes, and a larger Galerkin rank is required.  Therefore the complex-plane
proxy can use the phase-dependent recovery fraction

$$
\alpha_R=\alpha_R(|\omega|)
$$

instead of an arbitrary algebraic rank law.

### Snapshot-POD Galerkin Basis

The actual algorithm does not usually choose the first \(r\) Hermite modes.
Instead, it forms a pool of recent correction snapshots and computes a POD
basis.  Let the pool size be \(m\), and let the retained Galerkin rank be
\(r\).  For field-feedback defect snapshots

$$
d_{n-j},\qquad j=0,\ldots,m-1,
$$

define the empirical covariance

$$
C_m
=
\frac{1}{m}
\sum_{j=0}^{m-1}
d_{n-j}\otimes d_{n-j}.
$$

Let

$$
C_m u_\ell
=
\lambda_\ell u_\ell,
\qquad
\lambda_1\ge \lambda_2\ge\cdots,
$$

and define the POD projection

$$
\Pi_r^{\mathrm{POD}}
=
\sum_{\ell=1}^{r}
u_\ell\otimes u_\ell.
$$

Then the Galerkin residual defect is

$$
d_{i,r}^{\mathrm{POD}}
=
(I-\Pi_r^{\mathrm{POD}})d_i,
$$

and the stability perturbation estimate becomes

$$
\epsilon_r^{\mathrm{POD}}
=
\max_i
\|D_Y(I-\Pi_r^{\mathrm{POD}})d_i(Y)\|.
$$

Equivalently, for a frozen defect direction \(g\),

$$
\alpha_r^{\mathrm{POD}}(g)
=
\frac{
\|\Pi_r^{\mathrm{POD}}g\|^2
}{
\|g\|^2
}
$$

is the recovered field-feedback fraction, and

$$
1-\alpha_r^{\mathrm{POD}}(g)
=
\frac{
\|(I-\Pi_r^{\mathrm{POD}})g\|^2
}{
\|g\|^2
}
$$

is the remaining defect energy.

The average in-pool optimality of POD gives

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
\sum_{\ell\ge 1}\lambda_\ell
}.
$$

Thus, when the current defect remains close to the recent snapshot manifold,
the stability penalty is controlled by the POD tail:

$$
C_{\mathrm{def}}\epsilon_r^{\mathrm{POD}}
\quad\text{is small if}\quad
\sum_{\ell>r}\lambda_\ell
\ll
\sum_{\ell\ge1}\lambda_\ell.
$$

For a Maxwellian VP-informed model, the snapshots can be chosen as the
phase-mixed force directions

$$
g(a_j)(v)=v e^{-ia_jv},
\qquad
a_j=k v_{\mathrm{th}}(t_n-t_{n-j}),
$$

and the POD basis is obtained from their Hermite coefficient covariance.  The
corresponding recovery fraction for a new phase \(a\) is

$$
\alpha_r^{\mathrm{POD}}(a)
=
\frac{
\|\Pi_r^{\mathrm{POD}}g(a)\|^2
}{
\|g(a)\|^2
}.
$$

This version matches the practical algorithm: the basis is not prescribed by
hand, but learned from the recent defect snapshot pool.

### Raw Four-Frame Basis Without POD

If no POD truncation is used and the Galerkin basis is built directly from the
last four defect frames, the construction is even simpler.  Define

$$
\mathcal{B}_4(n)
=
\operatorname{span}
\{d_n,d_{n-1},d_{n-2},d_{n-3}\},
$$

and let

$$
\Pi_4^{\mathrm{raw}}
$$

be the orthogonal projection onto this span after QR orthonormalization.  Then

$$
d_{i,4}^{\mathrm{raw}}
=
(I-\Pi_4^{\mathrm{raw}})d_i,
$$

and the stability perturbation is controlled by

$$
\epsilon_4^{\mathrm{raw}}
=
\max_i
\|D_Y(I-\Pi_4^{\mathrm{raw}})d_i(Y)\|.
$$

For a frozen defect direction \(g\), the recovery fraction is

$$
\alpha_4^{\mathrm{raw}}(g)
=
\frac{
\|\Pi_4^{\mathrm{raw}}g\|^2
}{
\|g\|^2
}.
$$

This is not a POD spectral-tail estimate.  It is a local-in-time subspace
approximation estimate: the current defect must lie close to the four-frame
time-delay span.

There is an important equivalence.  If the snapshot pool contains exactly the
same four frames and POD keeps all four nonzero modes, then

$$
\operatorname{range}(\Pi_4^{\mathrm{POD}})
=
\operatorname{range}(\Pi_4^{\mathrm{raw}}).
$$

Thus POD does not improve the projection subspace unless it either

1. uses a larger snapshot pool \(m>4\);
2. truncates to \(r<4\) for denoising or compression;
3. reweights the effective basis through the Galerkin solve.

In the Maxwellian phase-mixing proxy, the raw four-frame basis generated by
recent phases

$$
a_j=j\delta a,
\qquad j=0,1,2,3,
$$

is

$$
\mathcal{B}_4
=
\operatorname{span}
\{g(0),g(\delta a),g(2\delta a),g(3\delta a)\},
\qquad
g(a)(v)=v e^{-iav}.
$$

The phase-dependent recovery is then

$$
\alpha_4^{\mathrm{raw}}(a)
=
\frac{
\|P_{\mathcal{B}_4}g(a)\|^2
}{
\|g(a)\|^2
}.
$$

This captures the practical tradeoff.  If the four frames are very close in
time, the basis is locally accurate but nearly redundant and covers only a
narrow phase window.  If the four frames are far apart, the span covers a
wider window but may become less accurate for the immediate local defect and
can be more poorly conditioned.

The key local assumption is therefore not global low rank.  It is that the
missing field-feedback defect does not leave its recent time-delay manifold
within one RK step.  More precisely, for each RK stage \(c_i\in[0,1]\), assume

$$
\operatorname{dist}
\left(
d(t_n+c_i\Delta t),
\mathcal{B}_4(n)
\right)
\le
\eta_n,
$$

where

$$
\mathcal{B}_4(n)
=
\operatorname{span}
\{d(t_n),d(t_{n-1}),d(t_{n-2}),d(t_{n-3})\}.
$$

Then

$$
\|(I-\Pi_4^{\mathrm{raw}})d(t_n+c_i\Delta t)\|
\le
\eta_n.
$$

If \(d(t)\) is four times differentiable as a curve in the chosen Hilbert
space, this assumption follows from cubic time interpolation:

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

Since the interpolant lies in \(\mathcal{B}_4(n)\), one obtains

$$
\eta_n
\le
C_{\mathrm{int}}\Delta t^4
\max_{s\in[t_n-3\Delta t,t_n+\Delta t]}
\|d^{(4)}(s)\|.
$$

This is the natural assumption behind the raw four-frame Galerkin correction.
It says that the missing feedback defect evolves smoothly enough over the
local RK window for the recent delay span to remain predictive.

It is also consistent with the stability limit of RK4 itself.  If the defect
changes so violently over one step that

$$
\eta_n=O(1),
$$

then the stage dynamics have moved far away from the local Taylor regime.  In
that case, neither the cubic predictor nor the underlying explicit RK4 method
should be expected to provide a robust stability margin at the chosen
\(\Delta t\).  Reducing \(\Delta t\), adding filtering/collision, or solving
the stage field more implicitly would then be required.

Under the local defect-manifold assumption, the extra growth estimate becomes

$$
\|DS_4^{\mathrm{raw}}(Y)\|
\le
1+
\left(
\alpha_{\mathrm{RK}}
+
C_{\mathrm{def}}\eta_n
\right)\Delta t
+O(\Delta t^2\eta_n).
$$

For a smooth defect curve,

$$
C_{\mathrm{def}}\eta_n\Delta t
=
O(\Delta t^5),
$$

so the raw four-frame Galerkin correction restores the fully coupled RK4
stability behavior up to a fifth-order perturbation in one step.

### Differential-Geometric Viewpoint

The preceding assumption has a natural geometric interpretation.  The missing
field-feedback defect is not just a vector; along the numerical trajectory it
forms a curve in a Hilbert space:

$$
\Gamma:
t\mapsto d(t)\in\mathcal{H}.
$$

The four stored frames

$$
d(t_n),\quad d(t_{n-1}),\quad d(t_{n-2}),\quad d(t_{n-3})
$$

define a local time-delay secant subspace

$$
\mathcal{B}_4(n)
=
\operatorname{span}
\{d(t_n),d(t_{n-1}),d(t_{n-2}),d(t_{n-3})\}.
$$

This subspace is a finite-difference approximation to the local osculating
space of the defect curve.  Formally, Taylor expansion gives

$$
d(t_n-\ell\Delta t)
=
d_n
-\ell\Delta t\,\dot d_n
+
\frac{\ell^2\Delta t^2}{2}\ddot d_n
-
\frac{\ell^3\Delta t^3}{6}d_n^{(3)}
+
O(\Delta t^4),
$$

for \(\ell=0,1,2,3\).  Hence, when the local jet is nondegenerate,

$$
\mathcal{B}_4(n)
\approx
\operatorname{span}
\{d_n,\dot d_n,\ddot d_n,d_n^{(3)}\}.
$$

The Galerkin correction therefore removes the component of the missing field
feedback that lies in this local osculating space.  The remaining perturbation
is the normal component

$$
d_\perp(t_n+c\Delta t)
=
(I-\Pi_4^{\mathrm{raw}})d(t_n+c\Delta t).
$$

Thus the relevant quantity is not the size of the defect itself, but the
normal distance of the next stage defect to the recent local defect geometry:

$$
\|d_\perp(t_n+c\Delta t)\|
=
\operatorname{dist}
\left(
d(t_n+c\Delta t),
\mathcal{B}_4(n)
\right).
$$

The geometric picture is:

$$
\boxed{
\text{predictable tangential defect}
\quad\text{is corrected,}
\qquad
\text{unpredictable normal defect}
\quad\text{drives instability.}
}
$$

If the defect curve has small local curvature over the RK window, the stage
defect remains close to the secant/osculating subspace and the normal
component is high order.  If the curve bends sharply, the normal component can
become large even when the stored defect vectors themselves are large and well
resolved.

This also clarifies the role of explicit RK stability.  RK4 assumes that the
solution flow is locally well represented by a fourth-order Taylor model over
one step.  The raw four-frame Galerkin correction assumes the same thing for
the defect curve.  When the defect curve leaves its recent osculating space,
the failure is geometric: the local time step is too large relative to the
curvature of the VP defect manifold.

One can make this curvature dependence explicit.  Let

$$
\mathcal{J}_3(n)
=
\operatorname{span}
\{d_n,\dot d_n,\ddot d_n,d_n^{(3)}\}
$$

be the third-order osculating space.  If the principal angle between
\(\mathcal{B}_4(n)\) and \(\mathcal{J}_3(n)\) is \(O(\Delta t)\), then

$$
\operatorname{dist}
\left(
d(t_n+c\Delta t),
\mathcal{B}_4(n)
\right)
\le
C\Delta t^4
\max_{s}
\|d^{(4)}(s)\|
+
C\Delta t
\operatorname{dist}
\left(
d(t_n+c\Delta t),
\mathcal{J}_3(n)
\right).
$$

For a genuinely one-dimensional smooth defect trajectory, the second distance
is also controlled by the fourth derivative, recovering the earlier
\(O(\Delta t^4)\) estimate.  For a broader nonlinear defect manifold, the same
formula separates two effects:

1. **Temporal curvature** along the observed trajectory, measured by
   \(d^{(4)}\).
2. **Manifold drift** away from the recent osculating space, measured by the
   principal angle and normal distance.

This is the geometric stability mechanism of the raw four-frame method.  The
method is stable when the VP defect manifold is locally flat enough over one
time step; instability appears when the stage defect acquires a large normal
component that cannot be represented by the recent time-delay secant space.

### Predictor-Galerkin Complementarity

There is a finer mechanism behind the raw four-frame construction.  The cubic
predictor and the Galerkin corrector use the same four-frame information, but
they use it in different ways.

Let

$$
D_n
=
\begin{bmatrix}
d_n & d_{n-1} & d_{n-2} & d_{n-3}
\end{bmatrix},
$$

and let

$$
\mathcal{B}_4(n)=\operatorname{range}(D_n).
$$

At RK stage \(c\), the cubic predictor chooses one prescribed vector in this
space:

$$
d^p(c)
=
D_n\ell(c),
$$

where \(\ell(c)\in\mathbb{R}^4\) are the cubic endpoint-history weights.  The
true stage defect can be decomposed as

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

The Galerkin correction removes the first term by allowing the correction to
choose the best vector in \(\mathcal{B}_4(n)\), rather than the single cubic
extrapolated vector \(D_n\ell(c)\).  Thus after Galerkin correction the
remaining defect is only

$$
d_G(c)
=
(I-\Pi_4)d(c).
$$

This gives the sharp comparison

$$
\|d_G(c)\|
=
\|(I-\Pi_4)d(c)\|
\le
\|d(c)-D_n\ell(c)\|.
$$

The inequality simply says that orthogonal projection is the best
approximation in the four-frame space, while the cubic predictor is one
particular approximation in that space.

This explains the complementarity:

1. **Nearly collinear four frames.**  If the four recent defects are almost
   collinear, the defect curve is locally moving along a very simple
   direction.  The cubic predictor is already reliable because the local
   temporal geometry is smooth and effectively one-dimensional.  The Galerkin
   space has little additional dimension, but little additional correction is
   needed.
2. **Richer four-frame span.**  If the four frames span a larger local space,
   the scalar cubic extrapolation coefficients may select a poor point inside
   that space; the predictor becomes less certain.  But precisely in this
   regime the Galerkin space is richer, and it can replace the fixed predictor
   vector by the best in-space correction.
3. **Large normal component.**  If the stage defect leaves
   \(\mathcal{B}_4(n)\), neither cubic prediction nor in-space Galerkin
   correction can recover that normal component.  This is the true geometric
   stability limitation.

Thus the method has a built-in fallback structure:

$$
\boxed{
\begin{array}{c}
\text{simple local geometry}
\Rightarrow
\text{predictor is accurate},\\[2mm]
\text{richer local geometry}
\Rightarrow
\text{Galerkin correction has room to compensate},\\[2mm]
\text{large normal drift}
\Rightarrow
\text{time step is too large for the local VP defect geometry}.
\end{array}}
$$

This also clarifies the role of conditioning.  When the four frames are nearly
collinear, the Gram matrix

$$
G=D_n^\ast D_n
$$

may be ill-conditioned.  In implementation, the projection should therefore
be formed by QR or SVD with a rank tolerance.  Dropping nearly dependent
directions does not hurt the above mechanism: those directions correspond to
small geometric volume, and the predictor is expected to be accurate in that
locally coherent regime.

### What Controls the Snapshot-POD Spectrum?

The stability gain therefore depends on the POD eigenvalue tail.  This is
analogous in spirit to using an energy spectrum in turbulence, but there is
not a universal VP analogue of the Kolmogorov \(k^{-5/3}\) law for POD
eigenvalues.  The relevant spectrum depends on the kinetic mechanism that
generates the defect snapshots.

For the linearized Maxwellian VP proxy, the dominant mechanism is phase
mixing.  In Hermite variables, the phase-mixed force direction

$$
g(a)(v)=v e^{-iav}
$$

has Hermite energy coefficients

$$
E_n(a)
=
e^{-a^2}
\frac{
a^{2n-2}(n-a^2)^2
}{
n!
},
\qquad n\ge1.
$$

This distribution is concentrated around Hermite indices

$$
n\sim a^2.
$$

Thus a snapshot pool covering

$$
0\le a_j\le A
$$

generates a defect manifold whose effective Hermite bandwidth scales like

$$
N_{\mathrm{eff}}\sim A^2.
$$

Consequently the POD spectrum is expected to show a knee around

$$
r\sim A^2.
$$

Before that knee, adding POD modes can substantially reduce the residual
defect.  After that knee, the tail should decay rapidly if the snapshots are
well described by smooth phase mixing.

This gives a VP-specific analogue of a spectrum-based argument:

$$
\text{wider phase-mixing window}
\quad\Longrightarrow\quad
\text{broader POD spectrum}
\quad\Longrightarrow\quad
\text{larger rank needed for stability recovery}.
$$

Different regimes lead to different tails:

1. **Coherent or weakly mixed regime.**  The defect snapshots lie near a
   low-dimensional manifold, and the POD eigenvalues decay rapidly.
2. **Landau phase-mixing regime.**  Energy moves toward higher Hermite modes;
   the effective rank grows like \(A^2\).
3. **Nonlinear echo or filamentation regime.**  The snapshot manifold broadens,
   and the POD tail can decay much more slowly.
4. **Filtered or collisional regime.**  High Hermite modes are damped, giving a
   sharper high-rank cutoff.

Therefore the paper should not claim a universal POD spectral law.  A
defensible claim is weaker and more precise: for VP near Maxwellian
phase-mixing dynamics, the snapshot-POD spectrum is controlled by the Hermite
cascade scale \(a^2\), and the Galerkin rank required for stability recovery
tracks the effective bandwidth of the recent defect snapshot pool.
