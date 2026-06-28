# Consistency of the Cubic Predictor plus Galerkin Corrector

This note proves time consistency for the 1D1V semi-discrete
Vlasov-Poisson problem.  Spatial and velocity grids are fixed throughout the
argument, so all constants below may depend on the spatial discretization but
not on the time step.

## RK4 3/8-Rule Warm-Up

Before considering field reconstruction, recall the standard fourth-order
Runge-Kutta method for

$$
y' = F(t,y).
$$

The Vlasov-Poisson implementation uses the RK4 3/8-rule tableau:

$$
\begin{array}{c|cccc}
0 & 0 & 0 & 0 & 0 \\
\frac{1}{3} & \frac{1}{3} & 0 & 0 & 0 \\
\frac{2}{3} & -\frac{1}{3} & 1 & 0 & 0 \\
1 & 1 & -1 & 1 & 0 \\
\hline
& \frac{1}{8} & \frac{3}{8} & \frac{3}{8} & \frac{1}{8}
\end{array}
$$

For the linear test equation

$$
y' = \lambda y,
$$

with

$$
z = \lambda \Delta t,
$$

the RK4 update has the stability polynomial

$$
R(z)
=
1+z+\frac{z^2}{2}+\frac{z^3}{6}+\frac{z^4}{24}.
$$

This matches the Taylor expansion of \(e^z\) through degree four:

$$
e^z
=
1+z+\frac{z^2}{2}+\frac{z^3}{6}+\frac{z^4}{24}
+ \mathcal{O}(z^5).
$$

Hence the RK4 3/8 rule has one-step local error \(\mathcal{O}(\Delta t^5)\)
on the linear test equation.  For smooth nonlinear ODEs, the RK order
conditions give the same local order.  The scalar quadrature conditions include

$$
\sum_i b_i = 1,
$$

$$
\sum_i b_i c_i = \frac{1}{2},
$$

$$
\sum_i b_i c_i^2 = \frac{1}{3},
$$

$$
\sum_i b_i c_i^3 = \frac{1}{4}.
$$

The rooted-tree conditions involving the internal coefficients \(a_{ij}\) are
also satisfied by the 3/8-rule tableau.  In this note we use this standard
result as the baseline: if the exact field \(S(f)\) is used at every stage,
then the semi-discrete Vlasov-Poisson ODE has local truncation error

$$
\mathcal{O}(\Delta t^5).
$$

The purpose of the remaining argument is to show that replacing the exact
stage field by the cubic predictor plus Galerkin corrector only adds another
\(\mathcal{O}(\Delta t^5)\) one-step perturbation.

## Semi-Discrete Problem

Let

$$
f(t) \in \mathbb{R}^{N_x N_v}
$$

denote the semi-discrete distribution function.  The discrete charge density is

$$
q(f) = \rho(f) - \langle \rho(f) \rangle .
$$

The discrete Poisson equation is

$$
L \phi = q(f),
$$

where

$$
L = -D_{xx}.
$$

On the zero-mean subspace we assume that \(L\) is invertible.  Hence the
semi-discrete field solve is the smooth map

$$
S(f) = L^{-1} q(f),
$$

and the exact field is

$$
\phi(t) = S(f(t)).
$$

The kinetic equation can then be written as an autonomous field-eliminated ODE

$$
\frac{d f}{d t} = F(t,f),
$$

with

$$
F(t,f) = \mathcal{K}(t,f,S(f)).
$$

The algorithm approximates the stage field \(S(f_{n,i})\) by

$$
\widetilde{\phi}_{n,i}
=
\phi^p_{n,i}
+
\delta \phi^G_{n,i}.
$$

Here \(\phi^p_{n,i}\) is a cubic endpoint-history predictor and
\(\delta \phi^G_{n,i}\) is the Galerkin residual correction.

## Cubic Endpoint Predictor

For a Runge-Kutta stage

$$
t_{n,i} = t_n + c_i \Delta t,
$$

define normalized interpolation nodes

$$
0,\quad -1,\quad -2,\quad -3.
$$

The corresponding physical times are

$$
t_n,\quad t_{n-1},\quad t_{n-2},\quad t_{n-3}.
$$

The cubic endpoint predictor is

$$
\phi^p_{n,i}
=
\sum_{\ell=0}^{3}
L_\ell(c_i)\,\phi_{n-\ell},
$$

where \(L_\ell\) are the Lagrange basis functions for the nodes
\(0,-1,-2,-3\).  Symbolically,

$$
L_0(c) =
\frac{(c+1)(c+2)(c+3)}{6},
$$

$$
L_1(c) =
-\frac{c(c+2)(c+3)}{2},
$$

$$
L_2(c) =
\frac{c(c+1)(c+3)}{2},
$$

$$
L_3(c) =
-\frac{c(c+1)(c+2)}{6}.
$$

The SymPy check in `proof/check_consistency_sympy.py` verifies that this
interpolant is exact for monomials of degree \(0,1,2,3\), and that for the
quartic monomial

$$
c^4 - I_3[c^4]
=
c(c+1)(c+2)(c+3).
$$

Therefore, if \(\phi \in C^4\), the Lagrange remainder gives

$$
\phi(t_n+c_i\Delta t) - \phi^p_{n,i}
=
\frac{\phi^{(4)}(\xi_{n,i})}{4!}
\prod_{\ell=0}^{3}
(c_i+\ell)\,\Delta t^4
$$

for some \(\xi_{n,i}\in[t_{n-3},t_{n+1}]\).  Hence

$$
\|\phi(t_{n,i})-\phi^p_{n,i}\|
\le
C \Delta t^4.
$$

## Predicted Poisson Residual

Insert the exact stage distribution

$$
f_i^\ast = f(t_{n,i})
$$

into the algorithm and define the predicted Poisson residual

$$
r^p_{n,i}
=
q(f_i^\ast) - L\phi^p_{n,i}.
$$

Since the exact field satisfies

$$
q(f_i^\ast) = L\phi(t_{n,i}),
$$

we have

$$
r^p_{n,i}
=
L\left(\phi(t_{n,i})-\phi^p_{n,i}\right).
$$

Because \(L\) is fixed for the semi-discrete problem,

$$
\|r^p_{n,i}\|
\le
\|L\|\,\|\phi(t_{n,i})-\phi^p_{n,i}\|
\le
C \Delta t^4.
$$

Thus the predictor violates the stage Poisson equation only by fourth order.

## Galerkin Corrector

Let \(B\in\mathbb{R}^{N_x\times R}\) be the recycled field-defect basis.  The
Galerkin correction is

$$
\delta\phi^G_{n,i} = B\alpha_{n,i},
$$

where

$$
\alpha_{n,i}
=
\arg\min_\alpha
\left\|
q(f_i^\ast)-L(\phi^p_{n,i}+B\alpha)
\right\|_W^2
+
\lambda \|\alpha\|_2^2.
$$

Equivalently,

$$
\alpha_{n,i}
=
\arg\min_\alpha
\left\|
r^p_{n,i}-LB\alpha
\right\|_W^2
+
\lambda \|\alpha\|_2^2.
$$

We assume the reduced correction map is uniformly bounded: there is a constant
\(C_G\), independent of \(\Delta t\), such that

$$
\|\delta\phi^G_{n,i}\|
\le
C_G\|r^p_{n,i}\|.
$$

This follows, for example, if the rank \(R\) is fixed, the basis is uniformly
bounded, and either \(LB\) has a uniformly bounded pseudoinverse on the active
subspace or the least-squares problem is regularized with a fixed positive
ridge parameter.

Consequently,

$$
\|\delta\phi^G_{n,i}\|
\le
C \Delta t^4.
$$

The corrected stage field therefore satisfies

$$
\widetilde{\phi}_{n,i}
-
\phi(t_{n,i})
=
\left(\phi^p_{n,i}-\phi(t_{n,i})\right)
+
\delta\phi^G_{n,i}
=
\mathcal{O}(\Delta t^4).
$$

The Galerkin correction is not required to improve the formal order.  The
consistency requirement is that it remains a bounded response to the
fourth-order predictor residual.

## Stage RHS Error

Assume the semi-discrete Vlasov RHS is locally Lipschitz in the field:

$$
\|\mathcal{K}(t,f,\phi_1)-\mathcal{K}(t,f,\phi_2)\|
\le
C_K\|\phi_1-\phi_2\|.
$$

Then, on the exact solution trajectory,

$$
\mathcal{K}(t_{n,i},f(t_{n,i}),\widetilde{\phi}_{n,i})
-
\mathcal{K}(t_{n,i},f(t_{n,i}),\phi(t_{n,i}))
=
\mathcal{O}(\Delta t^4).
$$

Thus each stage RHS has a fourth-order perturbation relative to the full
field-solved Runge-Kutta stage.

## Local Truncation Error

Let the underlying explicit Runge-Kutta method have order four.  Applied to the
field-eliminated ODE \(f'=F(t,f)\), its local truncation error is

$$
\mathcal{O}(\Delta t^5).
$$

The additional error caused by replacing the exact stage field with
\(\widetilde{\phi}_{n,i}\) is

$$
\Delta t
\sum_i b_i\,\mathcal{O}(\Delta t^4)
=
\mathcal{O}(\Delta t^5).
$$

The SymPy script checks the symbolic order identity

$$
\Delta t\sum_i b_i\epsilon_i\Delta t^4
=
\Delta t^5\sum_i b_i\epsilon_i.
$$

Combining the RK4 3/8-rule local truncation error with this field
reconstruction error gives

$$
\tau_{n+1}
=
\mathcal{O}(\Delta t^5).
$$

## Theorem

Assume:

1. The semi-discrete exact solution is smooth on the time interval of interest.
2. The exact field trajectory satisfies \(\phi(t)\in C^4\).
3. \(L=-D_{xx}\) is invertible on the zero-mean subspace.
4. The Vlasov RHS is locally Lipschitz in \(\phi\).
5. The Galerkin correction operator is uniformly bounded.
6. The chosen explicit Runge-Kutta tableau has order four.

Then the cubic endpoint predictor plus Galerkin corrector is fourth-order
consistent for the semi-discrete 1D1V Vlasov-Poisson system:

$$
\tau_{n+1}
=
\mathcal{O}(\Delta t^5).
$$

Equivalently, the method has fourth-order local consistency in time.

## Reproducing the Symbolic Checks

From the repository root, run

```bash
/Users/moulin/miniforge3/bin/python3 proof/check_consistency_sympy.py
```

The script verifies:

1. The RK4 3/8-rule stability polynomial matches \(e^z\) through degree four.
2. The scalar RK4 3/8-rule quadrature order conditions through degree four.
3. Exactness of the endpoint-history predictor for degrees \(0\) through \(3\).
4. The quartic interpolation remainder
   \(c(c+1)(c+2)(c+3)\Delta t^4/4!\).
5. The fact that an \(\mathcal{O}(\Delta t^4)\) stage field/RHS perturbation
   contributes only \(\mathcal{O}(\Delta t^5)\) to one RK step.
