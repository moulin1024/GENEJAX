"""
Self-contained 2D embedded-boundary spectral element prototype for Poisson:

    -Delta u = f in Omega
          u = g on Gamma = {phi(x,y)=0}

Features:
  * Rectangular background spectral-element mesh.
  * Continuous tensor-product GLL Lagrange basis, order p.
  * Circle or ellipse level-set embedded boundary.
  * Cut elements integrated by the high-order Saye height-function quadrature
    (subdivision-free; the legacy sub-triangulation path is kept for reference).
  * Dirichlet boundary conditions imposed weakly by symmetric Nitsche.
  * Optional simple cut-cell diagonal stabilization and face ghost penalty.

Dependencies:
  numpy, scipy, matplotlib

Run:
  python embedded_boundary_sem_poisson.py

This is a compact research/prototyping implementation, not a production solver.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, List, Sequence, Tuple

import numpy as np
from numpy.polynomial.legendre import Legendre, leggauss
from scipy.sparse import coo_matrix, csr_matrix, lil_matrix
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt


Array = np.ndarray
Point = Tuple[float, float]
Polygon = List[Point]


# -----------------------------------------------------------------------------
# GLL nodes and Lagrange basis
# -----------------------------------------------------------------------------

def gll_nodes_weights(p: int) -> Tuple[Array, Array]:
    """Gauss-Lobatto-Legendre nodes and weights on [-1, 1]."""
    if p < 1:
        raise ValueError("Polynomial order p must be >= 1.")
    if p == 1:
        return np.array([-1.0, 1.0]), np.array([1.0, 1.0])

    Pp = Legendre.basis(p)
    interior = Pp.deriv().roots()
    nodes = np.concatenate(([-1.0], np.sort(interior), [1.0]))
    weights = np.zeros_like(nodes)
    for i, x in enumerate(nodes):
        weights[i] = 2.0 / (p * (p + 1) * (Pp(x) ** 2))
    return nodes, weights


def barycentric_weights(nodes: Array) -> Array:
    """Barycentric interpolation weights for arbitrary distinct nodes."""
    n = len(nodes)
    w = np.ones(n)
    for j in range(n):
        for k in range(n):
            if k != j:
                w[j] /= nodes[j] - nodes[k]
    return w


def lagrange_values_and_derivatives(x: float, nodes: Array, bw: Array) -> Tuple[Array, Array]:
    """Return L_i(x) and dL_i/dx at interpolation nodes."""
    n = len(nodes)
    diff = x - nodes
    hit = np.where(np.abs(diff) < 1e-13)[0]

    if len(hit) > 0:
        k = int(hit[0])
        L = np.zeros(n)
        dL = np.zeros(n)
        L[k] = 1.0
        for j in range(n):
            if j != k:
                dL[j] = bw[j] / bw[k] / (nodes[k] - nodes[j])
        dL[k] = -np.sum(dL)
        return L, dL

    tmp = bw / diff
    denom = np.sum(tmp)
    L = tmp / denom

    # derivative of barycentric cardinal functions
    s = np.sum(1.0 / diff * L)
    dL = L * (s - 1.0 / diff)
    return L, dL


def lagrange_values_and_derivatives_many(xs: Array, nodes: Array, bw: Array) -> Tuple[Array, Array]:
    """Vectorized barycentric evaluation of L_i and dL_i/dx at many points.

    Returns arrays of shape (len(xs), len(nodes)). Points that land exactly on
    an interpolation node (rare for Gauss quadrature) are handled by falling
    back to the scalar routine for just those rows.
    """
    xs = np.asarray(xs, dtype=float)
    diff = xs[:, None] - nodes[None, :]            # (n, m)
    hit_rows = np.where(np.any(np.abs(diff) < 1e-13, axis=1))[0]

    safe = np.where(np.abs(diff) < 1e-13, 1.0, diff)
    tmp = bw[None, :] / safe                       # (n, m)
    denom = np.sum(tmp, axis=1, keepdims=True)
    L = tmp / denom
    s = np.sum(L / safe, axis=1, keepdims=True)
    dL = L * (s - 1.0 / safe)

    for r in hit_rows:
        L[r], dL[r] = lagrange_values_and_derivatives(float(xs[r]), nodes, bw)
    return L, dL


# -----------------------------------------------------------------------------
# Level sets
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class EllipseLevelSet:
    cx: float = 0.0
    cy: float = 0.0
    rx: float = 0.75
    ry: float = 0.55

    def phi(self, x: float, y: float) -> float:
        # Negative inside, zero on boundary.
        return ((x - self.cx) / self.rx) ** 2 + ((y - self.cy) / self.ry) ** 2 - 1.0

    def grad_phi(self, x: float, y: float) -> Array:
        return np.array([
            2.0 * (x - self.cx) / (self.rx ** 2),
            2.0 * (y - self.cy) / (self.ry ** 2),
        ])

    def normal(self, x: float, y: float) -> Array:
        g = self.grad_phi(x, y)
        nrm = np.linalg.norm(g)
        if nrm == 0.0:
            return np.array([1.0, 0.0])
        return g / nrm


class SplineLevelSet:
    """Signed-distance level set wrapping a closed parametric spline boundary.

    Bridges a parametric boundary (scipy splprep / BSpline) to the implicit
    interface the Saye quadrature expects:

        phi(x, y)      = signed distance to the curve  (negative inside),
        grad_phi(x, y) = unit outward normal           (|grad phi| = 1).

    The distance and its gradient are obtained by nearest-point projection:
    a dense polyline sample seeds the closest parameter, which is then refined
    by Newton on (C(s) - p) . C'(s) = 0. The inside/outside sign comes from a
    point-in-polygon test on the sample polyline, so the result is independent
    of the spline's orientation.

    A signed-distance function is the ideal input for the height-function rule
    (|grad phi| = 1 keeps d phi/d h well conditioned). It develops a kink only on
    the medial axis, which for a gently curved domain lies deep in the interior,
    far from the cut band where quadrature points live.

    Parameters
    ----------
    tck:
        A spline representation from scipy.interpolate.splprep([xs, ys], per=1).
    n_samples:
        Number of polyline samples used for nearest-point seeding and the
        inside/outside polygon test.
    """

    def __init__(self, tck, n_samples: int = 2000, newton_iter: int = 8):
        from scipy.interpolate import splev
        from scipy.spatial import cKDTree

        self._tck = tck
        self._splev = splev
        self._newton_iter = newton_iter

        s = np.linspace(0.0, 1.0, n_samples, endpoint=False)
        self._s_samples = s
        sx, sy = splev(s, tck)
        self._samples = np.column_stack([sx, sy])
        self._tree = cKDTree(self._samples)

        # Global orientation: signed polygon area > 0 for a counter-clockwise
        # parameterization, whose outward normal is (y', -x'); flip otherwise.
        area = 0.5 * np.sum(sx * np.roll(sy, -1) - np.roll(sx, -1) * sy)
        self._orient = 1.0 if area > 0.0 else -1.0

    def _outward_normal(self, s: Array) -> Tuple[Array, Array]:
        dx, dy = self._splev(s, self._tck, der=1)
        dx = np.asarray(dx, dtype=float)
        dy = np.asarray(dy, dtype=float)
        t = np.hypot(dx, dy)
        t = np.where(t < 1e-30, 1.0, t)
        return self._orient * dy / t, -self._orient * dx / t

    def _project(self, px: Array, py: Array):
        """Nearest curve point and signed distance via projection + Newton.

        Returns the signed distance and the outward unit normal at the nearest
        point. Because (p - X*) is parallel to the curve normal at the optimum,
        the signed distance is exactly (p - X*) . n_hat -- smooth and zero on the
        true spline, with no polyline-induced discontinuity.
        """
        _, idx = self._tree.query(np.column_stack([px, py]))
        s = self._s_samples[idx].astype(float)

        for _ in range(self._newton_iter):
            cx, cy = self._splev(s, self._tck)
            dx, dy = self._splev(s, self._tck, der=1)
            ddx, ddy = self._splev(s, self._tck, der=2)
            ex = np.asarray(cx) - px
            ey = np.asarray(cy) - py
            f = ex * dx + ey * dy
            fp = dx * dx + dy * dy + ex * ddx + ey * ddy
            fp = np.where(np.abs(fp) < 1e-30, 1.0, fp)
            s = (s - f / fp) % 1.0

        cx, cy = self._splev(s, self._tck)
        nx, ny = self._outward_normal(s)
        sd = (px - np.asarray(cx)) * nx + (py - np.asarray(cy)) * ny
        return sd, nx, ny

    # -- public level-set interface -------------------------------------------
    def phi(self, x, y):
        scalar = np.isscalar(x) and np.isscalar(y)
        px = np.atleast_1d(np.asarray(x, dtype=float)).ravel()
        py = np.atleast_1d(np.asarray(y, dtype=float)).ravel()
        sd, _, _ = self._project(px, py)
        return float(sd[0]) if scalar else sd.reshape(np.shape(x))

    def grad_phi(self, x, y):
        scalar = np.isscalar(x) and np.isscalar(y)
        px = np.atleast_1d(np.asarray(x, dtype=float)).ravel()
        py = np.atleast_1d(np.asarray(y, dtype=float)).ravel()
        _, nx, ny = self._project(px, py)
        if scalar:
            return np.array([float(nx[0]), float(ny[0])])
        return np.vstack([nx, ny])

    def normal(self, x, y) -> Array:
        return self.grad_phi(x, y)


# -----------------------------------------------------------------------------
# Exact solution, X-point-like tensor coefficient, and source term
# -----------------------------------------------------------------------------
# We now solve the tensor-coefficient problem
#
#     -div(A(x,y) grad u) = f.
#
# The coefficient below is a smooth, regularized mock-up of an X-point metric.
# It uses the hyperbolic flux function
#
#     psi(x,y) = 0.5 * (y^2 - x^2),
#
# whose gradient vanishes at the X point (0,0).  The tensor has a strong
# directionality aligned with grad(psi), and its eigenvalue scale contains a
# Jacobian-like factor J ~ sqrt(x^2+y^2+eps^2).  The eps/floors keep the MMS
# problem uniformly elliptic while still reproducing the numerical character of
# an X-point neighborhood: rapid metric variation and high anisotropy.
# -----------------------------------------------------------------------------

def xpoint_jacobian_like(x: float, y: float, eps_j: float = 0.06):
    """Regularized Jacobian-like factor that becomes small near the X point."""
    return np.sqrt(x * x + y * y + eps_j * eps_j)


def _A_components(x, y):
    """Distinct entries (Axx, Axy, Ayy) of the SPD tensor A(x,y).

    Written with elementwise NumPy ops so the same code serves scalar inputs,
    NumPy arrays (for vectorized assembly), and complex inputs (for complex-step
    differentiation of the manufactured source).
    """
    eps_dir = 0.08
    eps_j = 0.06
    floor = 0.04

    J = np.sqrt(x * x + y * y + eps_j * eps_j)

    # Mock metric eigenvalue behavior.  One scale becomes small near the X-point,
    # while the other grows like 1/J but remains bounded by eps_j.
    lambda_perp = floor + J
    lambda_para = floor + 0.20 / J

    gx = -x
    gy = y
    denom = x * x + y * y + eps_dir * eps_dir

    # Smooth dyadic direction field.  At the X point the dyadic smoothly vanishes,
    # so A becomes isotropic instead of singular.
    exx = gx * gx / denom
    exy = gx * gy / denom
    eyy = gy * gy / denom

    delta = lambda_para - lambda_perp
    Axx = lambda_perp + delta * exx
    Axy = delta * exy
    Ayy = lambda_perp + delta * eyy
    return Axx, Axy, Ayy


def coefficient_tensor_A(x: float, y: float) -> Array:
    """Smooth SPD tensor A(x,y) mimicking an X-point metric coefficient.

    A = lambda_iso I + lambda_aniso e_psi e_psi^T,

    where e_psi is aligned with grad psi = (-x, y).  The coefficient remains
    smooth because both the direction and the Jacobian-like scale are
    regularized.
    """
    Axx, Axy, Ayy = _A_components(x, y)
    return np.array([[Axx, Axy], [Axy, Ayy]])


def coefficient_tensor_A_vec(x: Array, y: Array) -> Tuple[Array, Array, Array]:
    """Vectorized tensor entries at many points. Returns (Axx, Axy, Ayy) arrays."""
    return _A_components(np.asarray(x, dtype=float), np.asarray(y, dtype=float))


def max_eigenvalue_A(x: float, y: float) -> float:
    """Largest eigenvalue of the real SPD tensor A."""
    return float(np.linalg.eigvalsh(np.asarray(coefficient_tensor_A(x, y), dtype=float))[-1])


def max_eigenvalue_A_vec(x: Array, y: Array) -> Array:
    """Largest eigenvalue of A at many points via the closed-form 2x2 formula."""
    Axx, Axy, Ayy = coefficient_tensor_A_vec(x, y)
    half_tr = 0.5 * (Axx + Ayy)
    radius = np.sqrt((0.5 * (Axx - Ayy)) ** 2 + Axy ** 2)
    return half_tr + radius


def _complex_step_derivative_A(x: float, y: float, direction: str, h: float = 1e-30) -> Array:
    """Derivative of A by complex-step differentiation.

    This keeps the MMS source essentially machine-precision accurate without
    hand-coding lengthy derivatives of the mock X-point tensor.
    """
    if direction == "x":
        return np.imag(coefficient_tensor_A(x + 1j * h, y)) / h
    if direction == "y":
        return np.imag(coefficient_tensor_A(x, y + 1j * h)) / h
    raise ValueError(direction)


def u_exact(x: float, y: float) -> float:
    return np.sin(np.pi * x) * np.sin(np.pi * y)


def grad_u_exact(x: float, y: float) -> Array:
    return np.array([
        np.pi * np.cos(np.pi * x) * np.sin(np.pi * y),
        np.pi * np.sin(np.pi * x) * np.cos(np.pi * y),
    ])


def forcing_f(x: float, y: float) -> float:
    """Manufactured source for -div(A grad u_exact)."""
    A = coefficient_tensor_A(x, y)
    Ax = _complex_step_derivative_A(x, y, "x")
    Ay = _complex_step_derivative_A(x, y, "y")

    ux, uy = grad_u_exact(x, y)
    u = u_exact(x, y)
    uxx = -np.pi ** 2 * u
    uyy = -np.pi ** 2 * u
    uxy = np.pi ** 2 * np.cos(np.pi * x) * np.cos(np.pi * y)

    Axx, Axy, Ayy = A[0, 0], A[0, 1], A[1, 1]
    Axx_x = Ax[0, 0]
    Axy_x = Ax[0, 1]
    Axy_y = Ay[0, 1]
    Ayy_y = Ay[1, 1]

    # div(A grad u) = d_x(Axx ux + Axy uy) + d_y(Axy ux + Ayy uy)
    div_A_grad_u = (
        Axx_x * ux + Axx * uxx
        + Axy_x * uy + Axy * uxy
        + Axy_y * ux + Axy * uxy
        + Ayy_y * uy + Ayy * uyy
    )
    return -float(np.real(div_A_grad_u))


def forcing_f_vec(x: Array, y: Array, h: float = 1e-30) -> Array:
    """Vectorized manufactured source for -div(A grad u_exact) at many points."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    Axx, Axy, Ayy = _A_components(x, y)

    # Complex-step derivatives of the tensor entries (machine precision).
    Axx_x, Axy_x, _ = (np.imag(c) / h for c in _A_components(x + 1j * h, y))
    _, Axy_y, Ayy_y = (np.imag(c) / h for c in _A_components(x, y + 1j * h))

    sx = np.sin(np.pi * x)
    sy = np.sin(np.pi * y)
    cx = np.cos(np.pi * x)
    cy = np.cos(np.pi * y)
    u = sx * sy
    ux = np.pi * cx * sy
    uy = np.pi * sx * cy
    uxx = -np.pi ** 2 * u
    uyy = -np.pi ** 2 * u
    uxy = np.pi ** 2 * cx * cy

    div_A_grad_u = (
        Axx_x * ux + Axx * uxx
        + Axy_x * uy + Axy * uxy
        + Axy_y * ux + Axy * uxy
        + Ayy_y * uy + Ayy * uyy
    )
    return -div_A_grad_u


# -----------------------------------------------------------------------------
# Mesh and basis connectivity
# -----------------------------------------------------------------------------

@dataclass
class SEMMesh:
    nx: int
    ny: int
    p: int
    xmin: float = -1.0
    xmax: float = 1.0
    ymin: float = -1.0
    ymax: float = 1.0

    def __post_init__(self) -> None:
        self.gll, self.gll_w = gll_nodes_weights(self.p)
        self.bw = barycentric_weights(self.gll)
        self.hx = (self.xmax - self.xmin) / self.nx
        self.hy = (self.ymax - self.ymin) / self.ny
        self.ngx = self.nx * self.p + 1
        self.ngy = self.ny * self.p + 1
        self.ndof = self.ngx * self.ngy

        # Coordinates of global SEM nodes. Endpoints are shared between elements.
        xs = np.zeros(self.ngx)
        ys = np.zeros(self.ngy)
        for ex in range(self.nx):
            x0 = self.xmin + ex * self.hx
            for i, xi in enumerate(self.gll):
                xs[ex * self.p + i] = x0 + 0.5 * self.hx * (xi + 1.0)
        for ey in range(self.ny):
            y0 = self.ymin + ey * self.hy
            for j, eta in enumerate(self.gll):
                ys[ey * self.p + j] = y0 + 0.5 * self.hy * (eta + 1.0)
        self.xs = xs
        self.ys = ys

    def gid(self, gx: int, gy: int) -> int:
        return gy * self.ngx + gx

    def node_xy(self, gid: int) -> Point:
        gy, gx = divmod(gid, self.ngx)
        return float(self.xs[gx]), float(self.ys[gy])

    def element_bounds(self, ex: int, ey: int) -> Tuple[float, float, float, float]:
        x0 = self.xmin + ex * self.hx
        x1 = x0 + self.hx
        y0 = self.ymin + ey * self.hy
        y1 = y0 + self.hy
        return x0, x1, y0, y1

    def element_dofs(self, ex: int, ey: int) -> Array:
        ids = []
        for j in range(self.p + 1):
            gy = ey * self.p + j
            for i in range(self.p + 1):
                gx = ex * self.p + i
                ids.append(self.gid(gx, gy))
        return np.array(ids, dtype=int)

    def map_to_reference(self, x: float, y: float, ex: int, ey: int) -> Tuple[float, float]:
        x0, x1, y0, y1 = self.element_bounds(ex, ey)
        xi = 2.0 * (x - x0) / (x1 - x0) - 1.0
        eta = 2.0 * (y - y0) / (y1 - y0) - 1.0
        return xi, eta

    def basis_at(self, x: float, y: float, ex: int, ey: int) -> Tuple[Array, Array, Array]:
        """Return tensor-product basis N, dN/dx, dN/dy on element.

        Local dof ordering is n = j*(p+1)+i (y-index outer, x-index inner), which
        matches element_dofs(). np.outer(a_y, a_x).ravel() reproduces exactly that
        ordering, replacing the original double Python loop.
        """
        xi, eta = self.map_to_reference(x, y, ex, ey)
        lx, dlx = lagrange_values_and_derivatives(xi, self.gll, self.bw)
        ly, dly = lagrange_values_and_derivatives(eta, self.gll, self.bw)

        N = np.outer(ly, lx).ravel()
        dNdx = (2.0 / self.hx) * np.outer(ly, dlx).ravel()
        dNdy = (2.0 / self.hy) * np.outer(dly, lx).ravel()
        return N, dNdx, dNdy

    def basis_at_many(self, xs: Array, ys: Array, ex: int, ey: int) -> Tuple[Array, Array, Array]:
        """Tensor-product basis at many physical points in one element.

        Returns N, dN/dx, dN/dy each of shape (npoints, (p+1)^2) with the same
        n = j*(p+1)+i local dof ordering as basis_at().
        """
        xs = np.asarray(xs, dtype=float)
        ys = np.asarray(ys, dtype=float)
        x0, x1, y0, y1 = self.element_bounds(ex, ey)
        xi = 2.0 * (xs - x0) / (x1 - x0) - 1.0
        eta = 2.0 * (ys - y0) / (y1 - y0) - 1.0

        lx, dlx = lagrange_values_and_derivatives_many(xi, self.gll, self.bw)
        ly, dly = lagrange_values_and_derivatives_many(eta, self.gll, self.bw)

        n = xs.shape[0]
        # N[k, j*(p+1)+i] = ly[k, j] * lx[k, i]
        N = np.einsum("kj,ki->kji", ly, lx).reshape(n, -1)
        dNdx = (2.0 / self.hx) * np.einsum("kj,ki->kji", ly, dlx).reshape(n, -1)
        dNdy = (2.0 / self.hy) * np.einsum("kj,ki->kji", dly, lx).reshape(n, -1)
        return N, dNdx, dNdy


# -----------------------------------------------------------------------------
# Geometry utilities: triangle clipping and quadrature
# -----------------------------------------------------------------------------

def clip_polygon_inside(poly: Polygon, phi: Callable[[float, float], float]) -> Polygon:
    """Sutherland-Hodgman clipping by implicit halfspace phi<=0.

    Edges are intersected using linear interpolation of phi along each segment.
    """
    if not poly:
        return []
    out: Polygon = []
    prev = poly[-1]
    prev_phi = phi(*prev)
    prev_in = prev_phi <= 0.0

    for curr in poly:
        curr_phi = phi(*curr)
        curr_in = curr_phi <= 0.0
        if curr_in != prev_in:
            t = prev_phi / (prev_phi - curr_phi)
            ix = prev[0] + t * (curr[0] - prev[0])
            iy = prev[1] + t * (curr[1] - prev[1])
            out.append((float(ix), float(iy)))
        if curr_in:
            out.append(curr)
        prev, prev_phi, prev_in = curr, curr_phi, curr_in
    return out


def polygon_to_triangles(poly: Polygon) -> List[Tuple[Point, Point, Point]]:
    """Fan triangulation of a convex clipped polygon."""
    if len(poly) < 3:
        return []
    return [(poly[0], poly[i], poly[i + 1]) for i in range(1, len(poly) - 1)]


def triangle_area(a: Point, b: Point, c: Point) -> float:
    return 0.5 * abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def tri_quad_points(a: Point, b: Point, c: Point) -> Iterable[Tuple[float, float, float]]:
    """Legacy degree-2 symmetric triangle quadrature.

    Kept for reference. The assembly now uses tri_quad_points_duffy(), which is
    much more accurate for high-order SEM and variable tensor coefficients.
    """
    area = triangle_area(a, b, c)
    bary = [
        (2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0),
        (1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0),
        (1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0),
    ]
    for l1, l2, l3 in bary:
        x = l1 * a[0] + l2 * b[0] + l3 * c[0]
        y = l1 * a[1] + l2 * b[1] + l3 * c[1]
        yield float(x), float(y), area / 3.0


def tri_quad_points_duffy(a: Point, b: Point, c: Point, q: int) -> Iterable[Tuple[float, float, float]]:
    """High-order Duffy Gauss quadrature on a physical triangle.

    Uses the map from the unit square (r,s) in [0,1]^2 to the reference triangle:

        X(r,s) = a + r(1-s)(b-a) + r s (c-a).

    The Jacobian is 2*area*r. Tensor-product Gauss-Legendre on [0,1]^2 then
    gives an accurate and simple high-order triangle rule. For SEM order p,
    q=max(p+3,8) is a reasonable default for variable-coefficient MMS tests.
    """
    if q < 1:
        raise ValueError("Triangle quadrature order q must be >= 1.")
    xg, wg = leggauss(q)
    rg = 0.5 * (xg + 1.0)
    rw = 0.5 * wg
    sg = rg
    sw = rw

    ax, ay = a
    bax = b[0] - ax
    bay = b[1] - ay
    cax = c[0] - ax
    cay = c[1] - ay
    area2 = abs(bax * cay - bay * cax)

    for r, wr in zip(rg, rw):
        for s, ws in zip(sg, sw):
            l1 = 1.0 - r
            l2 = r * (1.0 - s)
            l3 = r * s
            x = l1 * ax + l2 * b[0] + l3 * c[0]
            y = l1 * ay + l2 * b[1] + l3 * c[1]
            w = wr * ws * area2 * r
            yield float(x), float(y), float(w)


def cut_volume_triangles(mesh: SEMMesh, ex: int, ey: int, level: EllipseLevelSet, nsub: int) -> List[Tuple[Point, Point, Point]]:
    """Subdivide element into small rectangles, split into triangles, clip by phi<=0."""
    x0, x1, y0, y1 = mesh.element_bounds(ex, ey)
    tris: List[Tuple[Point, Point, Point]] = []
    for ix in range(nsub):
        xa = x0 + (x1 - x0) * ix / nsub
        xb = x0 + (x1 - x0) * (ix + 1) / nsub
        for iy in range(nsub):
            ya = y0 + (y1 - y0) * iy / nsub
            yb = y0 + (y1 - y0) * (iy + 1) / nsub
            raw = [
                [(xa, ya), (xb, ya), (xb, yb)],
                [(xa, ya), (xb, yb), (xa, yb)],
            ]
            for t in raw:
                clipped = clip_polygon_inside(t, level.phi)
                tris.extend(polygon_to_triangles(clipped))
    return tris


def marching_square_segments(mesh: SEMMesh, ex: int, ey: int, level: EllipseLevelSet, nsub: int) -> List[Tuple[Point, Point]]:
    """Approximate phi=0 inside an element by linear marching-squares segments.

    In the high-order boundary path, these segments are used only as initial
    guesses. The actual Nitsche integration uses projected high-order curves.
    """
    x0, x1, y0, y1 = mesh.element_bounds(ex, ey)
    segments: List[Tuple[Point, Point]] = []

    def edge_intersection(p0: Point, p1: Point, f0: float, f1: float) -> Point:
        t = f0 / (f0 - f1)
        return (float(p0[0] + t * (p1[0] - p0[0])), float(p0[1] + t * (p1[1] - p0[1])))

    for ix in range(nsub):
        xa = x0 + (x1 - x0) * ix / nsub
        xb = x0 + (x1 - x0) * (ix + 1) / nsub
        for iy in range(nsub):
            ya = y0 + (y1 - y0) * iy / nsub
            yb = y0 + (y1 - y0) * (iy + 1) / nsub
            pts = [(xa, ya), (xb, ya), (xb, yb), (xa, yb)]
            vals = [level.phi(*p) for p in pts]
            crossings: List[Point] = []
            for k in range(4):
                p0, p1 = pts[k], pts[(k + 1) % 4]
                f0, f1 = vals[k], vals[(k + 1) % 4]
                if f0 == 0.0:
                    crossings.append(p0)
                if f0 * f1 < 0.0:
                    crossings.append(edge_intersection(p0, p1, f0, f1))
            # Remove duplicates caused by exact-zero corners.
            unique: List[Point] = []
            for p in crossings:
                if not any((abs(p[0] - q[0]) + abs(p[1] - q[1])) < 1e-12 for q in unique):
                    unique.append(p)
            if len(unique) == 2:
                segments.append((unique[0], unique[1]))
            elif len(unique) == 4:
                # Ambiguous saddle case; split into two short segments.
                segments.append((unique[0], unique[1]))
                segments.append((unique[2], unique[3]))
    return segments


def project_to_level_set(
    x: float,
    y: float,
    level: EllipseLevelSet,
    max_iter: int = 12,
    tol: float = 1e-13,
) -> Point:
    """Newton/normal projection of a nearby point onto phi(x,y)=0.

    The update is

        X <- X - phi(X) grad(phi)(X) / |grad(phi)(X)|^2.

    This is robust for smooth level sets as long as the initial point is close
    to the interface. Marching-squares intersection points and their linear
    interpolants satisfy that condition in cut cells.
    """
    xx = float(x)
    yy = float(y)
    for _ in range(max_iter):
        ph = level.phi(xx, yy)
        if abs(ph) < tol:
            break
        g = level.grad_phi(xx, yy)
        g2 = float(np.dot(g, g))
        if g2 < 1e-30:
            break
        xx -= ph * g[0] / g2
        yy -= ph * g[1] / g2
    return float(xx), float(yy)


@dataclass
class BoundaryCurve:
    """High-order Lagrange parameterization of one boundary segment."""
    nodes_s: Array
    nodes_x: Array
    nodes_y: Array
    bw: Array

    def eval_with_derivative(self, s: float) -> Tuple[float, float, float, float, float]:
        L, dL = lagrange_values_and_derivatives(s, self.nodes_s, self.bw)
        x = float(np.dot(L, self.nodes_x))
        y = float(np.dot(L, self.nodes_y))
        dxds = float(np.dot(dL, self.nodes_x))
        dyds = float(np.dot(dL, self.nodes_y))
        jac = float(np.hypot(dxds, dyds))
        return x, y, dxds, dyds, jac

    def eval(self, s: float) -> Tuple[float, float, float]:
        x, y, _, _, jac = self.eval_with_derivative(s)
        return x, y, jac


def reconstruct_boundary_curves_high_order(
    mesh: SEMMesh,
    ex: int,
    ey: int,
    level: EllipseLevelSet,
    nsub: int,
    q_geom: int,
) -> List[BoundaryCurve]:
    """Build projected high-order boundary curves in one cut element.

    Procedure:
      1. Use marching-squares line segments as initial geometric guesses.
      2. Place q_geom GLL interpolation nodes on each segment.
      3. Project every node to the true level set phi=0.
      4. Return a high-order Lagrange curve through the projected nodes.

    This removes the dominant low-order geometry error from straight-line
    boundary segments while retaining a generic level-set interface.
    """
    if q_geom < 2:
        raise ValueError("q_geom must be >= 2.")

    segments = marching_square_segments(mesh, ex, ey, level, nsub)
    curves: List[BoundaryCurve] = []

    # Avoid duplicate zero-length curves that can appear from tiny cells.
    seen_midpoints: List[Point] = []

    for a, b in segments:
        curve = make_projected_boundary_curve(a, b, level, q_geom)
        if curve is None:
            continue
        mid = (float(curve.nodes_x[len(curve.nodes_x) // 2]), float(curve.nodes_y[len(curve.nodes_y) // 2]))
        if any(np.hypot(mid[0] - q[0], mid[1] - q[1]) < 1e-11 for q in seen_midpoints):
            continue
        seen_midpoints.append(mid)
        _, _, jac0 = curve.eval(0.0)
        if jac0 > 1e-14:
            curves.append(curve)

    return curves


def make_projected_boundary_curve(
    a: Point,
    b: Point,
    level: EllipseLevelSet,
    q_geom: int,
) -> BoundaryCurve | None:
    """Create a high-order projected level-set curve between two endpoints."""
    ax, ay = a
    bx, by = b
    if np.hypot(bx - ax, by - ay) < 1e-14:
        return None

    nodes_s, _ = gll_nodes_weights(q_geom - 1)
    bw = barycentric_weights(nodes_s)
    xs: List[float] = []
    ys: List[float] = []

    for s in nodes_s:
        t = 0.5 * (s + 1.0)
        x_guess = (1.0 - t) * ax + t * bx
        y_guess = (1.0 - t) * ay + t * by
        xp, yp = project_to_level_set(x_guess, y_guess, level)
        xs.append(xp)
        ys.append(yp)

    curve = BoundaryCurve(
        nodes_s=nodes_s,
        nodes_x=np.asarray(xs, dtype=float),
        nodes_y=np.asarray(ys, dtype=float),
        bw=bw,
    )
    _, _, jac0 = curve.eval(0.0)
    if jac0 < 1e-14:
        return None
    return curve


def _gauss01(q: int) -> Tuple[Array, Array]:
    """Gauss-Legendre nodes and weights on [0,1]."""
    xg, wg = leggauss(q)
    return 0.5 * (xg + 1.0), 0.5 * wg


def _fan_straight_edge_quad(
    center: Point,
    p0: Point,
    p1: Point,
    q: int,
) -> Iterable[Tuple[float, float, float]]:
    """Integrate the straight fan patch between center and edge p0--p1.

    Map (r,t) in [0,1]^2 to

        X(r,t) = (1-r) C + r ((1-t) p0 + t p1).

    The Jacobian is r * |cross(p0-C, p1-C)|.
    """
    rg, rw = _gauss01(q)
    tg, tw = _gauss01(q)
    cx, cy = center
    e0x = p0[0] - cx
    e0y = p0[1] - cy
    e1x = p1[0] - cx
    e1y = p1[1] - cy
    area2 = abs(e0x * e1y - e0y * e1x)
    if area2 < 1e-30:
        return
    for r, wr in zip(rg, rw):
        for t, wt in zip(tg, tw):
            bx = (1.0 - t) * p0[0] + t * p1[0]
            by = (1.0 - t) * p0[1] + t * p1[1]
            x = (1.0 - r) * cx + r * bx
            y = (1.0 - r) * cy + r * by
            w = wr * wt * r * area2
            yield float(x), float(y), float(w)


def _fan_curved_edge_quad(
    center: Point,
    curve: BoundaryCurve,
    q: int,
) -> Iterable[Tuple[float, float, float]]:
    """Integrate the curved fan patch between center and a high-order curve.

    Map (r,t) in [0,1]^2 to

        X(r,t) = (1-r) C + r B(t),

    where B(t) is the projected level-set curve. Since BoundaryCurve is
    parameterized by s in [-1,1], t is mapped to s=2t-1 and dB/dt=2 dB/ds.
    """
    rg, rw = _gauss01(q)
    tg, tw = _gauss01(q)
    cx, cy = center
    for r, wr in zip(rg, rw):
        for t, wt in zip(tg, tw):
            s = 2.0 * t - 1.0
            bx, by, dbxds, dbyds, _ = curve.eval_with_derivative(float(s))
            dbxdt = 2.0 * dbxds
            dbydt = 2.0 * dbyds
            vx = bx - cx
            vy = by - cy
            jac = r * abs(vx * dbydt - vy * dbxdt)
            if jac < 1e-30:
                continue
            x = (1.0 - r) * cx + r * bx
            y = (1.0 - r) * cy + r * by
            w = wr * wt * jac
            yield float(x), float(y), float(w)


def _choose_inside_fan_center(poly: Polygon, level: EllipseLevelSet) -> Point:
    """Choose a point inside the clipped physical subcell for fan integration."""
    cx = float(np.mean([p[0] for p in poly]))
    cy = float(np.mean([p[1] for p in poly]))
    if level.phi(cx, cy) <= 1e-12:
        return cx, cy

    # Fallback: average strictly inside vertices.
    inside = [p for p in poly if level.phi(*p) < -1e-12]
    if inside:
        cx = float(np.mean([p[0] for p in inside]))
        cy = float(np.mean([p[1] for p in inside]))
        if level.phi(cx, cy) <= 1e-12:
            return cx, cy

    # Last resort: use a slightly inward-shifted projected boundary point.
    p = poly[0]
    xp, yp = project_to_level_set(p[0], p[1], level)
    n = level.normal(xp, yp)
    return float(xp - 1e-8 * n[0]), float(yp - 1e-8 * n[1])


def cut_volume_quadrature_points_high_order(
    mesh: SEMMesh,
    ex: int,
    ey: int,
    level: EllipseLevelSet,
    nsub: int,
    q: int,
    q_geom: int,
) -> Iterable[Tuple[float, float, float]]:
    """High-order cut-cell volume quadrature with curved level-set geometry.

    Each background cut element is subdivided into small squares. For a full
    inside square, tensor-product Gauss quadrature is used. For a cut square:

      1. Linear clipping is used only to determine the topology of the inside
         region and to choose an interior fan center.
      2. Edges whose endpoints lie on phi=0 are replaced by high-order
         projected BoundaryCurve objects.
      3. The physical subregion is integrated by fan patches from the interior
         center to each straight or curved edge.

    This upgrades the cut-volume geometry from straight clipped triangles to
    curved high-order level-set boundary pieces, matching the high-order
    boundary Nitsche integration.
    """
    x0, x1, y0, y1 = mesh.element_bounds(ex, ey)
    rg, rw = _gauss01(q)
    boundary_tol = 1e-9

    for ix in range(nsub):
        xa = x0 + (x1 - x0) * ix / nsub
        xb = x0 + (x1 - x0) * (ix + 1) / nsub
        hx = xb - xa
        for iy in range(nsub):
            ya = y0 + (y1 - y0) * iy / nsub
            yb = y0 + (y1 - y0) * (iy + 1) / nsub
            hy = yb - ya

            square: Polygon = [(xa, ya), (xb, ya), (xb, yb), (xa, yb)]
            vals = [level.phi(*p) for p in square]
            center_val = level.phi(0.5 * (xa + xb), 0.5 * (ya + yb))

            if max(vals) <= 0.0:
                # Full physical subcell: tensor-product Gauss.
                for r, wr in zip(rg, rw):
                    x = xa + hx * r
                    for s, ws in zip(rg, rw):
                        y = ya + hy * s
                        yield float(x), float(y), float(wr * ws * hx * hy)
                continue

            # Most outside cells are skipped. The center check protects against
            # missing a tiny island inside a square whose corners are outside.
            sign_changes = any(vals[k] * vals[(k + 1) % 4] < 0.0 for k in range(4))
            if min(vals) > 0.0 and center_val > 0.0 and not sign_changes:
                continue

            poly = clip_polygon_inside(square, level.phi)
            if len(poly) < 3:
                continue

            c = _choose_inside_fan_center(poly, level)

            for k in range(len(poly)):
                p0 = poly[k]
                p1 = poly[(k + 1) % len(poly)]
                if np.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 1e-14:
                    continue

                p0_on = abs(level.phi(*p0)) < boundary_tol
                p1_on = abs(level.phi(*p1)) < boundary_tol

                if p0_on and p1_on:
                    curve = make_projected_boundary_curve(p0, p1, level, q_geom)
                    if curve is not None:
                        yield from _fan_curved_edge_quad(c, curve, q)
                else:
                    yield from _fan_straight_edge_quad(c, p0, p1, q)


# -----------------------------------------------------------------------------
# High-order implicit-domain quadrature (Saye height-function method)
# -----------------------------------------------------------------------------
# Reference: R. I. Saye, "High-order quadrature methods for implicitly defined
# surfaces and volumes in hyperrectangles", SIAM J. Sci. Comput. 37 (2015).
#
# Instead of subdividing a cut element into O(nsub^2) clipped sub-triangles
# (only 2nd-order accurate geometry, hence the huge point counts), we integrate
# the implicit region {phi<=0} directly:
#
#   1. Pick a "height" direction h (the coordinate along which phi varies most
#      at the element center, so the interface is a graph t = T(s) over the other
#      coordinate s and d phi/d h stays bounded away from zero).
#   2. Restrict the base coordinate s to the sub-intervals between breakpoints
#      where the interface crosses the s-edges of the element, so the integrand
#      is smooth on each piece (this restoration of smoothness is what preserves
#      high order).
#   3. On each base sub-interval put a 1D Gauss rule in s; for every base node
#      find the roots of phi along the height line and integrate the inside
#      height-interval with another 1D Gauss rule.
#
# The same height representation gives a high-order surface (boundary) rule via
# ds = |grad phi| / |d phi/d h| ds_base.
#
# This version chooses the height direction once per element from grad(phi) at
# the center. That is high-order for a convex, smoothly cut element such as the
# ellipse demo. The fully robust variant adds recursive subdivision when the
# interface fails to be a graph in either direction.
# -----------------------------------------------------------------------------

def _gauss_on(a: float, b: float, q: int) -> Tuple[Array, Array]:
    """Gauss-Legendre nodes and weights mapped from [-1,1] to [a, b]."""
    xg, wg = leggauss(q)
    return a + 0.5 * (b - a) * (xg + 1.0), 0.5 * (b - a) * wg


def _roots_on_segment(phi1d: Callable[[float], float], t0: float, t1: float,
                      nsamp: int, tol: float = 1e-13, maxit: int = 60) -> List[float]:
    """All roots of a scalar function on [t0, t1] via sampling + bisection.

    The segment is sampled at nsamp+1 points; every sign change is bracketed and
    refined to near machine precision. Robust for the smooth single-interface
    level sets used here (root pairs closer than the sample spacing can be
    missed -- the fully robust Saye variant guards against that).
    """
    ts = np.linspace(t0, t1, nsamp + 1)
    fs = np.array([phi1d(float(t)) for t in ts])
    roots: List[float] = []
    for k in range(nsamp):
        fa, fb = fs[k], fs[k + 1]
        a, b = ts[k], ts[k + 1]
        if fa == 0.0:
            roots.append(float(a))
            continue
        if fa * fb < 0.0:
            lo, hi, flo = a, b, fa
            for _ in range(maxit):
                mid = 0.5 * (lo + hi)
                fm = phi1d(float(mid))
                if abs(fm) < tol or (hi - lo) < tol:
                    lo = hi = mid
                    break
                if flo * fm < 0.0:
                    hi = mid
                else:
                    lo, flo = mid, fm
            roots.append(0.5 * (lo + hi))
    roots.sort()
    uniq: List[float] = []
    for r in roots:
        if not uniq or abs(r - uniq[-1]) > 1e-11:
            uniq.append(r)
    return uniq


def _saye_height_direction(mesh: SEMMesh, ex: int, ey: int, level: EllipseLevelSet) -> str:
    """Return 'y' (height = y, base = x) or 'x' (height = x, base = y)."""
    x0, x1, y0, y1 = mesh.element_bounds(ex, ey)
    g = level.grad_phi(0.5 * (x0 + x1), 0.5 * (y0 + y1))
    return "y" if abs(g[1]) >= abs(g[0]) else "x"


def _saye_base_breakpoints(level: EllipseLevelSet, direction: str,
                           box: Tuple[float, float, float, float], nsamp: int) -> List[float]:
    """Breakpoints partitioning the base coordinate into smooth pieces.

    These are the element edges plus the base-coordinate locations where the
    interface crosses the two height-direction edges of the element.
    """
    x0, x1, y0, y1 = box
    if direction == "y":   # base = x, height = y; interface meets y = y0, y1
        ends = (x0, x1)
        cross = []
        for yedge in (y0, y1):
            cross += [r for r in _roots_on_segment(lambda x: level.phi(x, yedge), x0, x1, nsamp)
                      if x0 < r < x1]
    else:                  # base = y, height = x; interface meets x = x0, x1
        ends = (y0, y1)
        cross = []
        for xedge in (x0, x1):
            cross += [r for r in _roots_on_segment(lambda y: level.phi(xedge, y), y0, y1, nsamp)
                      if y0 < r < y1]
    return sorted(set(ends) | set(cross))


def _line_inside_intervals(phi1d: Callable[[float], float], r0: float, r1: float,
                           nsamp: int) -> Tuple[List[Tuple[float, float]], List[float]]:
    """Inside sub-intervals (phi<=0) and interface roots along a height line."""
    roots = [r for r in _roots_on_segment(phi1d, r0, r1, nsamp) if r0 < r < r1]
    breaks = [r0] + roots + [r1]
    intervals: List[Tuple[float, float]] = []
    for k in range(len(breaks) - 1):
        a, b = breaks[k], breaks[k + 1]
        if phi1d(0.5 * (a + b)) <= 0.0:
            intervals.append((a, b))
    return intervals, roots


def saye_volume_quadrature(mesh: SEMMesh, ex: int, ey: int, level: EllipseLevelSet,
                           q: int, nsamp: int | None = None) -> Tuple[Array, Array, Array]:
    """High-order volume quadrature for {phi<=0} inside one element."""
    box = mesh.element_bounds(ex, ey)
    direction = _saye_height_direction(mesh, ex, ey, level)
    if nsamp is None:
        nsamp = max(16, 2 * q)
    x0, x1, y0, y1 = box
    r0, r1 = (y0, y1) if direction == "y" else (x0, x1)

    xs: List[Array] = []
    ys: List[Array] = []
    ws: List[Array] = []
    breaks = _saye_base_breakpoints(level, direction, box, nsamp)
    for k in range(len(breaks) - 1):
        base_nodes, base_w = _gauss_on(breaks[k], breaks[k + 1], q)
        for u, wu in zip(base_nodes, base_w):
            phi1d = (lambda t, u=u: level.phi(u, t)) if direction == "y" \
                else (lambda t, u=u: level.phi(t, u))
            intervals, _ = _line_inside_intervals(phi1d, r0, r1, nsamp)
            for a, b in intervals:
                tn, tw = _gauss_on(a, b, q)
                if direction == "y":
                    xs.append(np.full(q, u)); ys.append(tn)
                else:
                    xs.append(tn); ys.append(np.full(q, u))
                ws.append(wu * tw)
    if not xs:
        empty = np.empty(0)
        return empty, empty, empty
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)


def saye_boundary_quadrature(mesh: SEMMesh, ex: int, ey: int, level: EllipseLevelSet,
                             q: int, nsamp: int | None = None) -> Tuple[Array, Array, Array]:
    """High-order surface quadrature for {phi=0} inside one element.

    Weights already include the arclength factor ds = |grad phi| / |d phi/d h|
    times the base Gauss weight, so the returned ws are line integration weights.
    """
    box = mesh.element_bounds(ex, ey)
    direction = _saye_height_direction(mesh, ex, ey, level)
    if nsamp is None:
        nsamp = max(16, 2 * q)
    x0, x1, y0, y1 = box
    r0, r1 = (y0, y1) if direction == "y" else (x0, x1)

    xs: List[float] = []
    ys: List[float] = []
    ws: List[float] = []
    breaks = _saye_base_breakpoints(level, direction, box, nsamp)
    for k in range(len(breaks) - 1):
        base_nodes, base_w = _gauss_on(breaks[k], breaks[k + 1], q)
        for u, wu in zip(base_nodes, base_w):
            phi1d = (lambda t, u=u: level.phi(u, t)) if direction == "y" \
                else (lambda t, u=u: level.phi(t, u))
            _, roots = _line_inside_intervals(phi1d, r0, r1, nsamp)
            for t in roots:
                x, y = (u, t) if direction == "y" else (t, u)
                g = level.grad_phi(x, y)
                gn = float(np.hypot(g[0], g[1]))
                dphi_dh = abs(g[1]) if direction == "y" else abs(g[0])
                if dphi_dh < 1e-14:
                    continue
                xs.append(x); ys.append(y); ws.append(wu * gn / dphi_dh)
    return np.asarray(xs), np.asarray(ys), np.asarray(ws)


# -----------------------------------------------------------------------------
# Assembly
# -----------------------------------------------------------------------------

@dataclass
class SolverOptions:
    nsub_cut: int = 8
    nitsche_gamma: float = 20.0
    small_cell_fraction: float = 0.08
    diagonal_cut_stabilization: bool = True

    # Over-integration controls.
    # q_vol integrates full inside elements with tensor-product Gauss-Legendre.
    # q_tri integrates each clipped sub-triangle using Duffy Gauss quadrature.
    # q_geom is the number of interpolation nodes for each high-order boundary
    # curve segment. q_boundary is the Gauss rule for Nitsche boundary integrals.
    # If set to None, the code uses conservative defaults based on p.
    q_vol: int | None = None
    q_tri: int | None = None
    q_geom: int | None = None
    q_boundary: int | None = None

    # Strict high-order cut-SEM ghost penalty.
    # For m=1 this adds, on cut-band interior faces F,
    #
    #   alpha * h^(2m-1) * int_F [[d_n^m u_h]] [[d_n^m v_h]] ds.
    #
    # The implementation below currently supports m=1 exactly for tensor-product
    # Lagrange SEM bases. The option is explicit so that extending to m=2,3,...
    # is localized to normal_derivative_trace_on_face().
    ghost_penalty: bool = False
    ghost_penalty_alpha: float = 1e-2
    ghost_penalty_order: int = 1


def classify_element(mesh: SEMMesh, ex: int, ey: int, level: EllipseLevelSet) -> str:
    """Classify using element corners and center. Conservative enough for smooth ellipse demo."""
    x0, x1, y0, y1 = mesh.element_bounds(ex, ey)
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), ((x0 + x1) / 2, (y0 + y1) / 2)]
    vals = np.array([level.phi(*p) for p in pts])
    if np.all(vals <= 0.0):
        return "inside"
    if np.all(vals > 0.0):
        # Still could contain a tiny island if element surrounds the ellipse center;
        # sample center above catches the usual case for this demo.
        return "outside"
    return "cut"


def _volume_ke_fe(
    N: Array, dNdx: Array, dNdy: Array, w: Array,
    Axx: Array, Axy: Array, Ayy: Array, f: Array,
) -> Tuple[Array, Array]:
    """Stiffness and load contributions from a batch of volume quad points.

    Computes  Ke = sum_g w_g gradN_g^T A_g gradN_g  and  Fe = sum_g w_g f_g N_g
    as dense matrix products, equivalent to the per-point accumulation but
    vectorized over all quadrature points. Inputs are shape (npoints,...).
    """
    wAxx = (w * Axx)[:, None]
    wAxy = (w * Axy)[:, None]
    wAyy = (w * Ayy)[:, None]
    # The two off-diagonal contributions dNdx^T diag(wAxy) dNdy and its swap are
    # exact transposes, so assemble one product M and symmetrize.
    M = dNdx.T @ (dNdy * wAxy)
    Ke = dNdx.T @ (dNdx * wAxx) + M + M.T + dNdy.T @ (dNdy * wAyy)
    Fe = N.T @ (w * f)
    return Ke, Fe


def _reference_volume_basis(mesh: SEMMesh, gauss_1d: Array, gauss_1d_w: Array):
    """Precompute tensor-product basis on the Gauss grid of the reference element.

    Because the mesh is uniform, every "inside" element shares the same basis
    values and weights on its mapped Gauss grid; only the physical coordinates
    differ. Returns (N, dNdx, dNdy) of shape (nq^2, nen), the combined Gauss
    weights, and the 1D reference offsets used to place physical points.
    Point ordering is g = i*nq + j (x-index outer, y-index inner).
    """
    Lx, dLx = lagrange_values_and_derivatives_many(gauss_1d, mesh.gll, mesh.bw)
    nq = len(gauss_1d)
    # N[i*nq+j, jn*(p+1)+in] = Lx[i, in] * Lx[j, jn]
    N = np.einsum("ia,jb->ijba", Lx, Lx).reshape(nq * nq, -1)
    dNdx = (2.0 / mesh.hx) * np.einsum("ia,jb->ijba", dLx, Lx).reshape(nq * nq, -1)
    dNdy = (2.0 / mesh.hy) * np.einsum("ia,jb->ijba", Lx, dLx).reshape(nq * nq, -1)
    Wg = np.einsum("i,j->ij", gauss_1d_w, gauss_1d_w).reshape(nq * nq)
    return N, dNdx, dNdy, Wg


def assemble(mesh: SEMMesh, level: EllipseLevelSet, opt: SolverOptions) -> Tuple[csr_matrix, Array, Array, Array]:
    q_vol = opt.q_vol if opt.q_vol is not None else max(mesh.p + 3, 8)
    q_tri = opt.q_tri if opt.q_tri is not None else max(mesh.p + 3, 8)
    q_boundary = opt.q_boundary if opt.q_boundary is not None else max(mesh.p + 4, 8)
    gauss_1d, gauss_1d_w = leggauss(q_vol)

    # Reference-element basis on the Gauss grid, shared by every inside element.
    refN, refdNdx, refdNdy, refW = _reference_volume_basis(mesh, gauss_1d, gauss_1d_w)
    nq = len(gauss_1d)
    half_gll = 0.5 * (gauss_1d + 1.0)
    inside_jac = 0.25 * mesh.hx * mesh.hy
    inside_w = refW * inside_jac
    inside_volume = float(inside_w.sum())

    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    rhs = np.zeros(mesh.ndof)
    active = np.zeros(mesh.ndof, dtype=bool)
    volume_per_element = np.zeros((mesh.nx, mesh.ny))
    elem_class = np.empty((mesh.nx, mesh.ny), dtype=object)

    for ex in range(mesh.nx):
        for ey in range(mesh.ny):
            eclass = classify_element(mesh, ex, ey, level)
            elem_class[ex, ey] = eclass
            edofs = mesh.element_dofs(ex, ey)
            nen = len(edofs)

            if eclass == "outside":
                continue

            Ke = np.zeros((nen, nen))
            Fe = np.zeros(nen)

            if eclass == "inside":
                # Tensor-product Gauss-Legendre over-integration on the full
                # element. This avoids aliasing from the non-polynomial X-point
                # tensor coefficient A(x,y). Standard SEM GLL integration is
                # often insufficient for variable-coefficient MMS tests.
                #
                # The reference basis (refN, refdNdx, refdNdy) and weights are
                # precomputed once; here only the physical Gauss coordinates and
                # the coefficient/source samples change per element.
                x0, _, y0, _ = mesh.element_bounds(ex, ey)
                xq = x0 + mesh.hx * half_gll
                yq = y0 + mesh.hy * half_gll
                Xg = np.repeat(xq, nq)   # x-index outer to match g = i*nq + j
                Yg = np.tile(yq, nq)
                Axx, Axy, Ayy = coefficient_tensor_A_vec(Xg, Yg)
                fg = forcing_f_vec(Xg, Yg)
                Ke, Fe = _volume_ke_fe(refN, refdNdx, refdNdy, inside_w, Axx, Axy, Ayy, fg)
                volume_per_element[ex, ey] = inside_volume
            else:
                # Cut-cell volume integration via the Saye height-function rule.
                # The implicit region {phi<=0} is integrated directly with a small
                # high-order tensor rule per smooth base sub-interval -- O(q^2)
                # points instead of the O(nsub^2 * q^2) sub-triangulation.
                xv, yv, wv = saye_volume_quadrature(mesh, ex, ey, level, q_tri)
                if len(xv):
                    N, dNdx, dNdy = mesh.basis_at_many(xv, yv, ex, ey)
                    Axx, Axy, Ayy = coefficient_tensor_A_vec(xv, yv)
                    fv = forcing_f_vec(xv, yv)
                    Kv, Fv = _volume_ke_fe(N, dNdx, dNdy, wv, Axx, Axy, Ayy, fv)
                    Ke += Kv
                    Fe += Fv
                    volume_per_element[ex, ey] += float(wv.sum())

                # Embedded-boundary Nitsche terms for tensor-coefficient Poisson.
                # The consistency flux is n . A grad(u).  The penalty uses the
                # local largest eigenvalue of A, which is safer near an X-point
                # than a scalar Jacobian or n^T A n alone.
                eta_base = opt.nitsche_gamma * (mesh.p + 1) ** 2 / min(mesh.hx, mesh.hy)
                # Boundary points + arclength weights from the same height-function
                # representation (replaces projected high-order curve reconstruction).
                xb, yb, wb = saye_boundary_quadrature(mesh, ex, ey, level, q_boundary)
                if len(xb):
                    N, dNdx, dNdy = mesh.basis_at_many(xb, yb, ex, ey)
                    Axx, Axy, Ayy = coefficient_tensor_A_vec(xb, yb)

                    # Outward normals n = grad(phi)/|grad(phi)| at each point.
                    # grad_phi must accept array inputs and return shape (2, npts).
                    gphi = np.asarray(level.grad_phi(xb, yb), dtype=float)
                    gphix, gphiy = gphi[0], gphi[1]
                    gnorm = np.hypot(gphix, gphiy)
                    gnorm = np.where(gnorm == 0.0, 1.0, gnorm)
                    nx_ = gphix / gnorm
                    ny_ = gphiy / gnorm

                    g = u_exact(xb, yb)
                    eta_A = eta_base * max_eigenvalue_A_vec(xb, yb)

                    # flux_N = (A n) . grad N, per point and basis function.
                    Anx = Axx * nx_ + Axy * ny_
                    Any = Axy * nx_ + Ayy * ny_
                    fluxN = Anx[:, None] * dNdx + Any[:, None] * dNdy  # (npts, nen)

                    wcol = wb[:, None]
                    # Symmetric Nitsche: -(N flux^T) - (flux N^T) + eta_A N N^T.
                    Ke += (
                        -(wcol * N).T @ fluxN
                        - (wcol * fluxN).T @ N
                        + ((wb * eta_A)[:, None] * N).T @ N
                    )
                    Fe -= fluxN.T @ (wb * g)
                    Fe += N.T @ (wb * eta_A * g)

            if volume_per_element[ex, ey] <= 1e-15:
                continue

            # Optional simple diagonal stabilization for tiny cut cells.
            if eclass == "cut" and opt.diagonal_cut_stabilization:
                full_area = mesh.hx * mesh.hy
                frac = volume_per_element[ex, ey] / full_area
                if frac < opt.small_cell_fraction:
                    # This is not as principled as cell aggregation, but prevents
                    # near-null local cut modes in a small educational prototype.
                    scale = (opt.small_cell_fraction - frac) / opt.small_cell_fraction
                    Ke += scale * 1e-8 * np.trace(Ke) / max(nen, 1) * np.eye(nen)

            active[edofs] = True
            ii, jj = np.meshgrid(edofs, edofs, indexing="ij")
            rows.extend(ii.ravel().tolist())
            cols.extend(jj.ravel().tolist())
            vals.extend(Ke.ravel().tolist())
            rhs[edofs] += Fe

    A = coo_matrix((vals, (rows, cols)), shape=(mesh.ndof, mesh.ndof)).tocsr()

    if opt.ghost_penalty:
        A = add_face_derivative_ghost_penalty(
            A,
            mesh,
            elem_class,
            active,
            alpha=opt.ghost_penalty_alpha,
            derivative_order=opt.ghost_penalty_order,
        )

    return A, rhs, active, volume_per_element


def add_simple_face_ghost_penalty(A: csr_matrix, mesh: SEMMesh, elem_class: Array, active: Array, alpha: float) -> csr_matrix:
    """Backward-compatible wrapper for the strict face derivative ghost penalty."""
    return add_face_derivative_ghost_penalty(
        A=A,
        mesh=mesh,
        elem_class=elem_class,
        active=active,
        alpha=alpha,
        derivative_order=1,
    )


def normal_derivative_trace_on_face(
    mesh: SEMMesh,
    ex: int,
    ey: int,
    side: str,
    s: float,
    derivative_order: int = 1,
) -> Tuple[Array, Array]:
    """Trace of d_n^m basis on one element face.

    Parameters
    ----------
    side:
        One of "left", "right", "bottom", "top".
    s:
        GLL/quad coordinate along the face in [-1, 1].
    derivative_order:
        Currently only m=1 is implemented. This is the most common ghost
        penalty for Poisson. Higher m can be added by differentiating the
        1D cardinal basis repeatedly.

    Returns
    -------
    dofs, dnN:
        Element global dofs and the normal derivative of each local basis
        function, evaluated from the element interior with the element's
        outward unit normal.
    """
    if derivative_order != 1:
        raise NotImplementedError("Only first-normal-derivative ghost penalty is implemented.")

    edofs = mesh.element_dofs(ex, ey)

    if side == "left":
        x0, _, y0, y1 = mesh.element_bounds(ex, ey)
        x = x0
        y = y0 + 0.5 * mesh.hy * (s + 1.0)
        normal = np.array([-1.0, 0.0])
    elif side == "right":
        _, x1, y0, y1 = mesh.element_bounds(ex, ey)
        x = x1
        y = y0 + 0.5 * mesh.hy * (s + 1.0)
        normal = np.array([1.0, 0.0])
    elif side == "bottom":
        x0, x1, y0, _ = mesh.element_bounds(ex, ey)
        x = x0 + 0.5 * mesh.hx * (s + 1.0)
        y = y0
        normal = np.array([0.0, -1.0])
    elif side == "top":
        x0, x1, _, y1 = mesh.element_bounds(ex, ey)
        x = x0 + 0.5 * mesh.hx * (s + 1.0)
        y = y1
        normal = np.array([0.0, 1.0])
    else:
        raise ValueError(f"Unknown side: {side}")

    _, dNdx, dNdy = mesh.basis_at(x, y, ex, ey)
    dnN = normal[0] * dNdx + normal[1] * dNdy
    return edofs, dnN


def face_is_in_cut_band(elem_class: Array, e0: Tuple[int, int], e1: Tuple[int, int]) -> bool:
    """Return True for faces that should receive ghost stabilization.

    We stabilize interior faces in the cut band, i.e. faces for which at least
    one adjacent element is cut and the other is not outside. This is the usual
    region used by CutFEM/embedded-boundary methods to extend coercivity from
    the physical subdomain into badly cut elements.
    """
    c0 = elem_class[e0[0], e0[1]]
    c1 = elem_class[e1[0], e1[1]]
    if c0 == "outside" or c1 == "outside":
        return False
    return c0 == "cut" or c1 == "cut"


def add_face_derivative_ghost_penalty(
    A: csr_matrix,
    mesh: SEMMesh,
    elem_class: Array,
    active: Array,
    alpha: float,
    derivative_order: int = 1,
) -> csr_matrix:
    """Add strict high-order CutFEM/SEM ghost penalty on cut-band faces.

    For Poisson, the standard first-derivative ghost penalty is

        g_h(u,v) = sum_{F in F_Gamma} gamma_g h_F
                   int_F [[partial_n u]] [[partial_n v]] ds,

    where [[partial_n u]] is the jump of the normal derivative across an
    interior face. More generally, one often writes

        sum_m gamma_m h_F^(2m-1)
              int_F [[partial_n^m u]] [[partial_n^m v]] ds.

    This implementation assembles the m=1 term exactly on SEM faces using
    high-order 1D GLL quadrature along the face. For two neighboring elements
    K^- and K^+, the jump is formed with respect to a single face normal n:

        [[partial_n u]] = grad u^- . n - grad u^+ . n.

    Because normal_derivative_trace_on_face() returns outward normal traces,
    the right/top element trace is added with a plus sign when paired with the
    left/bottom element outward trace. That gives the same jump up to an overall
    sign, and the bilinear form is invariant to that sign.
    """
    if derivative_order != 1:
        raise NotImplementedError("Only m=1 is implemented. Extend normal_derivative_trace_on_face for higher m.")

    qx, qw = gll_nodes_weights(max(mesh.p + 1, 2))
    h = min(mesh.hx, mesh.hy)
    penalty_scale = alpha * h ** (2 * derivative_order - 1)

    # Accumulate penalty contributions as COO triplets and add them to A in one
    # sparse operation, instead of scattering element-by-element into a LIL.
    gp_rows: List[Array] = []
    gp_cols: List[Array] = []
    gp_vals: List[Array] = []

    def add_face_pair(
        left_elem: Tuple[int, int],
        left_side: str,
        right_elem: Tuple[int, int],
        right_side: str,
        face_length: float,
    ) -> None:
        ex0, ey0 = left_elem
        ex1, ey1 = right_elem
        if not face_is_in_cut_band(elem_class, left_elem, right_elem):
            return

        for s, ws in zip(qx, qw):
            dofs0, dn0 = normal_derivative_trace_on_face(mesh, ex0, ey0, left_side, s, derivative_order)
            dofs1, dn1 = normal_derivative_trace_on_face(mesh, ex1, ey1, right_side, s, derivative_order)

            # outward-normal traces on the two adjacent cells have opposite
            # physical normals. The derivative jump across the shared face can
            # therefore be represented as dn0 + dn1.
            dofs = np.concatenate([dofs0, dofs1])
            jump_vec = np.concatenate([dn0, dn1])

            # Ignore constrained/inactive dofs. This avoids coupling to nodes
            # that belong only to fully outside cells.
            mask = active[dofs]
            dofs = dofs[mask]
            jump_vec = jump_vec[mask]
            if len(dofs) == 0:
                continue

            # X-point tensor-coefficient version:
            # Scale the derivative-jump penalty by lambda_max(A) at the face
            # quadrature point. This is robust for strong anisotropy near the
            # mock X point. A flux-jump penalty is also possible, but is often
            # more parameter-sensitive for highly anisotropic tensors.
            if left_side in ("left", "right"):
                _, _, y0, _ = mesh.element_bounds(ex0, ey0)
                face_y = y0 + 0.5 * mesh.hy * (s + 1.0)
                if left_side == "right":
                    _, face_x, _, _ = mesh.element_bounds(ex0, ey0)
                else:
                    face_x, _, _, _ = mesh.element_bounds(ex0, ey0)
            else:
                x0, _, _, _ = mesh.element_bounds(ex0, ey0)
                face_x = x0 + 0.5 * mesh.hx * (s + 1.0)
                if left_side == "top":
                    _, _, _, face_y = mesh.element_bounds(ex0, ey0)
                else:
                    _, _, face_y, _ = mesh.element_bounds(ex0, ey0)

            aF = max_eigenvalue_A(face_x, face_y)
            weight = aF * penalty_scale * ws * 0.5 * face_length
            local = weight * np.outer(jump_vec, jump_vec)
            ii, jj = np.meshgrid(dofs, dofs, indexing="ij")
            gp_rows.append(ii.ravel())
            gp_cols.append(jj.ravel())
            gp_vals.append(local.ravel())

    # Vertical interior faces: element (ex,ey) right face paired with
    # element (ex+1,ey) left face.
    for ex in range(mesh.nx - 1):
        for ey in range(mesh.ny):
            add_face_pair(
                left_elem=(ex, ey),
                left_side="right",
                right_elem=(ex + 1, ey),
                right_side="left",
                face_length=mesh.hy,
            )

    # Horizontal interior faces: element (ex,ey) top face paired with
    # element (ex,ey+1) bottom face.
    for ex in range(mesh.nx):
        for ey in range(mesh.ny - 1):
            add_face_pair(
                left_elem=(ex, ey),
                left_side="top",
                right_elem=(ex, ey + 1),
                right_side="bottom",
                face_length=mesh.hx,
            )

    if not gp_rows:
        return A
    G = coo_matrix(
        (np.concatenate(gp_vals), (np.concatenate(gp_rows), np.concatenate(gp_cols))),
        shape=A.shape,
    ).tocsr()
    return A + G


# -----------------------------------------------------------------------------
# Solve, error estimate, plotting
# -----------------------------------------------------------------------------

def solve_embedded_poisson(
    nx: int = 12,
    ny: int = 12,
    p: int = 4,
    level: EllipseLevelSet = EllipseLevelSet(rx=0.72, ry=0.55),
    opt: SolverOptions = SolverOptions(),
) -> Tuple[SEMMesh, Array, Array, Array]:
    mesh = SEMMesh(nx=nx, ny=ny, p=p)
    A, rhs, active, vol = assemble(mesh, level, opt)

    active_ids = np.flatnonzero(active)
    Aaa = A[active_ids][:, active_ids]
    ba = rhs[active_ids]

    ua = spsolve(Aaa, ba)
    u = np.full(mesh.ndof, np.nan)
    u[active_ids] = ua
    return mesh, u, active, vol


def compute_l2_error(mesh: SEMMesh, u: Array, level: EllipseLevelSet, nsub: int = 10) -> Tuple[float, float]:
    """Compute L2 error with the same high-order implicit-domain quadrature.

    Inside elements use a tensor-product Gauss rule; cut elements use the Saye
    height-function volume rule. nsub is retained for signature compatibility but
    is no longer used by the (subdivision-free) quadrature.
    """
    err2 = 0.0
    norm2 = 0.0
    q = max(mesh.p + 4, 10)

    for ex in range(mesh.nx):
        for ey in range(mesh.ny):
            eclass = classify_element(mesh, ex, ey, level)
            if eclass == "outside":
                continue
            edofs = mesh.element_dofs(ex, ey)

            if eclass == "inside":
                x0, x1, y0, y1 = mesh.element_bounds(ex, ey)
                xn, xw = _gauss_on(x0, x1, q)
                yn, yw = _gauss_on(y0, y1, q)
                xv = np.repeat(xn, q)
                yv = np.tile(yn, q)
                wv = np.repeat(xw, q) * np.tile(yw, q)
            else:
                xv, yv, wv = saye_volume_quadrature(mesh, ex, ey, level, q)
            if not len(xv):
                continue
            N, _, _ = mesh.basis_at_many(xv, yv, ex, ey)
            uh = N @ u[edofs]
            ue = u_exact(xv, yv)
            err2 += float(np.sum(wv * (uh - ue) ** 2))
            norm2 += float(np.sum(wv * ue ** 2))

    return np.sqrt(err2), np.sqrt(err2 / max(norm2, 1e-30))


def plot_solution(mesh: SEMMesh, u: Array, level: EllipseLevelSet, title: str = "Embedded-boundary SEM solution") -> None:
    X, Y = np.meshgrid(mesh.xs, mesh.ys)
    U = u.reshape(mesh.ngy, mesh.ngx)

    mask = np.vectorize(level.phi)(X, Y) > 0.0
    Uplot = np.ma.masked_where(mask | np.isnan(U), U)

    fig, ax = plt.subplots(figsize=(6, 5))
    pcm = ax.pcolormesh(X, Y, Uplot, shading="auto")
    fig.colorbar(pcm, ax=ax, label="u_h")

    th = np.linspace(0, 2 * np.pi, 400)
    xb = level.cx + level.rx * np.cos(th)
    yb = level.cy + level.ry * np.sin(th)
    ax.plot(xb, yb, "k-", lw=1.5, label="embedded boundary")

    # Draw background element lines.
    for ex in range(mesh.nx + 1):
        x = mesh.xmin + ex * mesh.hx
        ax.plot([x, x], [mesh.ymin, mesh.ymax], color="0.85", lw=0.5)
    for ey in range(mesh.ny + 1):
        y = mesh.ymin + ey * mesh.hy
        ax.plot([mesh.xmin, mesh.xmax], [y, y], color="0.85", lw=0.5)

    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title)
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.show()


def main() -> None:
    level = EllipseLevelSet(cx=0.0, cy=0.0, rx=0.72, ry=0.55)
    opt = SolverOptions(
        nsub_cut=24,
        nitsche_gamma=50.0,
        small_cell_fraction=0.06,
        diagonal_cut_stabilization=False,
        q_vol=None,
        q_tri=None,
        q_geom=None,
        q_boundary=None,
        ghost_penalty=True,
        ghost_penalty_alpha=1e-2,
        ghost_penalty_order=1,
    )

    mesh, u, active, vol = solve_embedded_poisson(nx=28, ny=28, p=4, level=level, opt=opt)
    l2, rel = compute_l2_error(mesh, u, level, nsub=12)

    print("Embedded-boundary SEM X-point tensor-coefficient Poisson MMS demo")
    print(f"  background elements : {mesh.nx} x {mesh.ny}")
    print(f"  spectral order      : p = {mesh.p}")
    print(f"  global dofs         : {mesh.ndof}")
    print(f"  active dofs         : {np.count_nonzero(active)}")
    print(f"  L2 error            : {l2:.6e}")
    print(f"  relative L2 error   : {rel:.6e}")

    plot_solution(mesh, u, level)


if __name__ == "__main__":
    main()
