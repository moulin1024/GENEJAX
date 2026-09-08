"""Independent continuous circular gyrokinetic MMS and generated case files.

No production RHS, stencil, moment builder, or field matvec is used to make
forcing. Spatial derivatives below differentiate analytic scalar functions.
The phase-space measure is pi*(B + p_s*v*curl(b)_y) dv dmu.
"""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from netCDF4 import Dataset

from genejax.mesh.pipeline import generate_mesh_nc
from genejax.model.sources import PrescribedSources
from genejax.workflows import RunRequest

MASS = np.array([2.0, 1.0])
CHARGE = np.array([1.0, -1.0])
RHO = 0.02
BETA = 0.2
OMEGA = 3.0
SUPPORT = 0.32


def magnetic(rz):
    r, z = rz
    # Same analytic circular flux supplied to the independent mesh generator.
    # Its reference reader tapers the poloidal field near the source edge.
    s = jnp.min(jnp.array([r - 0.1, 3.0 - r, z + 2.0, 2.0 - z])) / 20.0
    taper = 1 - s**3 * (10 - 15 * s + 6 * s * s)
    vec = jnp.array([-z * taper / (2 * jnp.pi * r), (r - 1) * taper / (2 * jnp.pi * r), 1 / r])
    b = jnp.linalg.norm(vec)
    return jnp.concatenate((jnp.array([b]), vec / b))


def geometry(rz):
    b, br, bz, g = magnetic(rz)
    jac = jax.jacfwd(magnetic)(rz)
    dyr = br * jac[1, 0] + bz * jac[1, 1] - g * g / rz[0]
    dyz = br * jac[2, 0] + bz * jac[2, 1]
    curl = (dyz * br - dyr * bz + jac[1, 1] - jac[2, 0]) / g
    return jnp.array([b, br, bz, g, curl, dyr / g, dyz / g, jac[1, 1] / g, jac[2, 0] / g])


def amplitudes(q):
    r, z, y, t = q
    p = jnp.maximum(1 - ((r - 1) ** 2 + z * z) / SUPPORT**2, 0.0) ** 6
    a = p * (1 + 0.4 * (r - 1) / SUPPORT)
    n = 1 + jnp.array([0.08, 0.06]) * p * jnp.cos(y - OMEGA * t)
    c = jnp.array([0.025, -0.02]) * a * jnp.sin(y + OMEGA * t)
    d = jnp.array([0.006, 0.004]) * p * jnp.cos(2 * y - OMEGA * t)
    return jnp.stack((n, c, d))


def fields(q):
    r, z, y, t = q
    p = jnp.maximum(1 - ((r - 1) ** 2 + z * z) / SUPPORT**2, 0.0) ** 6
    a = p * (1 + 0.4 * (r - 1) / SUPPORT)
    return jnp.array(
        [
            0.03 * p * jnp.cos(y - OMEGA * t),
            0.02 * a * jnp.sin(y + OMEGA * t),
            0.01 * p * (r - 1) / SUPPORT * jnp.cos(2 * y - OMEGA * t),
            0.02 * OMEGA * a * jnp.cos(y + OMEGA * t),
        ]
    )


def field_source(q):
    """Continuous field residuals; E is the code's induction variable dA/dt."""
    r = q[0]
    u = fields(q)
    du = jax.jacfwd(fields)(q)
    ddu = jax.jacfwd(jax.jacfwd(fields))(q)
    moments = amplitudes(q)
    dm = jax.jacfwd(amplitudes)(q)

    def co(q):
        b = magnetic(q[:2])[0]
        return q[0] / b**2 * RHO**2 * jnp.dot(jnp.asarray(MASS), amplitudes(q)[0])

    coefficient = co(q)
    dc = jax.grad(co)(q)
    qn = -(
        coefficient * (ddu[0, 0, 0] + ddu[0, 1, 1]) + dc[0] * du[0, 0] + dc[1] * du[0, 1]
    ) / r - jnp.dot(jnp.asarray(CHARGE), moments[0])
    amp_prefac = BETA * jnp.asarray(CHARGE) / jnp.sqrt(2 * jnp.asarray(MASS))
    amp = -(RHO**2) * (ddu[1, 0, 0] + ddu[1, 1, 1] + du[1, 0] / r) - jnp.dot(
        amp_prefac, moments[1] / 2
    )
    bpar = u[2] + BETA / 2 * jnp.sum(moments[0]) / magnetic(q[:2])[0]
    ohm = -(RHO**2) * (ddu[3, 0, 0] + ddu[3, 1, 1] + du[3, 0] / r) - jnp.dot(
        amp_prefac, dm[1, :, 3] / 2
    )
    return jnp.array([qn, amp, bpar, ohm])


class CircularMMS:
    def __init__(self, model):
        self.model = model
        with Dataset(model.mesh["path"]) as ds:
            self.r = np.asarray(ds["RZ_grid"]["R"][0])
            self.z = np.asarray(ds["RZ_grid"]["Z"][0])
        self.y = np.arange(model.mesh["n_phi"]) * 2 * np.pi / model.mesh["n_phi"]
        self.coords = jnp.asarray(
            np.stack(
                np.broadcast_arrays(self.r[None, :], self.z[None, :], self.y[:, None]), axis=-1
            )
        )
        self.geom = jax.jit(jax.vmap(geometry))(jnp.asarray(np.stack((self.r, self.z), axis=-1)))
        self.geom_deriv = jax.jit(jax.vmap(jax.jacfwd(geometry)))(
            jnp.asarray(np.stack((self.r, self.z), axis=-1))
        )
        self.v = jnp.asarray(model.velocity_grid.vp)[None, None, None, :, None]
        self.mu = jnp.asarray(model.velocity_grid.mu)[None, None, None, None, :]
        self.mass = jnp.asarray(MASS)[None, :, None, None, None]
        self.charge = jnp.asarray(CHARGE)[None, :, None, None, None]
        self.p = RHO * jnp.sqrt(2 * self.mass) / self.charge
        self.mask = jnp.asarray(model.field_inputs_static["is_compute"])[None, None, :, None, None]
        self.exact = jax.jit(self._exact)
        self.forcing = jax.jit(self._forcing)
        self.field_forcing = jax.jit(self._field_forcing)
        self.exact_fields = jax.jit(lambda t: jax.vmap(jax.vmap(fields))(self.q(t)))
        self.t_ref = float(model.case.run.normalization.t_ref)
        self.n_ref = float(model.case.run.normalization.n_ref)
        self.coll_ref = (
            2.7719928e-4 * float(model.case.run.normalization.l_ref) * self.n_ref / self.t_ref**2
        )
        m0 = jax.vmap(jax.vmap(amplitudes))(self.q(0.0))
        n0, c0, d0 = (m0[..., i, :] for i in range(3))
        flow0 = c0 / (2 * n0)
        temp0 = 1 + d0 / (3 * n0) - 2 * flow0**2 / 3
        ne, te = n0[..., 1], temp0[..., 1]
        self.collog = 0.5 * jnp.log1p(
            (5.52049e-5 * self.t_ref / self.n_ref * te / ne)
            / (7.6176e-19 / self.t_ref / te + 2.0736e-20 / self.t_ref**2 / te**2)
        )

    def q(self, time):
        return jnp.concatenate(
            (self.coords, jnp.full(self.coords.shape[:-1] + (1,), time)), axis=-1
        )

    def _distribution_parts(self, time):
        q = self.q(time)
        a = jax.vmap(jax.vmap(amplitudes))(q).transpose(3, 0, 2, 1)  # species, phi, moment, mesh
        a = a.transpose(1, 0, 3, 2)  # phi,species,mesh,moment
        da = jax.vmap(jax.vmap(jax.jacfwd(amplitudes)))(q).transpose(0, 3, 1, 2, 4)
        n, c, d = (a[..., i, None, None] for i in range(3))
        b = self.geom[:, 0][None, None, :, None, None]
        curl = self.geom[:, 4][None, None, :, None, None]
        bps = b + self.p * self.v * curl
        base = b / bps * jnp.exp(-(self.v**2) - b * self.mu) / jnp.pi**1.5
        poly = n + c * self.v + d * (self.v**2 - 0.5)
        f = base * poly
        derivatives = []
        for k in range(4):
            dp = (
                da[..., 0, k, None, None]
                + da[..., 1, k, None, None] * self.v
                + da[..., 2, k, None, None] * (self.v**2 - 0.5)
            )
            logbase = 0.0
            if k < 2:
                db = self.geom_deriv[:, 0, k][None, None, :, None, None]
                dc = self.geom_deriv[:, 4, k][None, None, :, None, None]
                logbase = db / b - (db + self.p * self.v * dc) / bps - db * self.mu
            derivatives.append(base * (dp + poly * logbase))
        fv = base * (c + 2 * d * self.v + poly * (-2 * self.v - self.p * curl / bps))
        return f, derivatives, fv, (n, c, d), b, bps

    def _exact(self, time):
        return self._distribution_parts(time)[0]

    def _collision(self, f, moments, b, bps):
        n, c, d = moments
        u = c / (2 * n)
        temp = 1 + d / (3 * n) - 2 * u * u / 3
        result = jnp.zeros_like(f)
        # Independent analytic BGK pair formula (energy/momentum relaxation).
        for a in range(2):
            rhs = jnp.zeros_like(f[:, a : a + 1])
            for beta in range(2):
                ma, mb = MASS[a], MASS[beta]
                na, nb = n[:, a : a + 1], n[:, beta : beta + 1]
                ua, ub = u[:, a : a + 1], u[:, beta : beta + 1]
                ta, tb = temp[:, a : a + 1], temp[:, beta : beta + 1]
                nu = (
                    0.5
                    * self.coll_ref
                    * np.sqrt(ma * mb)
                    * (ma + mb)
                    / ma
                    * self.collog[:, None, :, None, None]
                    * nb
                    * (ma * tb + mb * ta) ** (-1.5)
                )
                uab = 0.5 * (ua + np.sqrt(ma / mb) * ub)
                tab = (mb * ta + ma * tb) / (ma + mb) + ma * mb / (3 * (ma + mb)) * (
                    ub / np.sqrt(mb) - ua / np.sqrt(ma)
                ) ** 2
                maxw = (
                    na
                    / (jnp.pi * tab) ** 1.5
                    * b
                    / bps[:, a : a + 1]
                    * jnp.exp(-((self.v - uab) ** 2 + b * self.mu) / tab)
                )
                rhs = rhs + nu * (maxw - f[:, a : a + 1])
            result = result.at[:, a : a + 1].set(rhs)
        return result

    def _forcing(self, time):
        f, df, fv, moments, b, bps = self._distribution_parts(time)
        fr, fz, fp, ft = df
        g = [self.geom[:, i][None, None, :, None, None] for i in range(9)]
        _, br, bz, bt, _, dyr, dyz, dzr, drz = g
        fy = br * fr + bz * fz + bt / self.coords[..., 0][:, None, :, None, None] * fp
        u = jax.vmap(jax.vmap(fields))(self.q(time))
        du = jax.vmap(jax.vmap(jax.jacfwd(fields)))(self.q(time))

        def expand(x):
            return x[:, None, :, None, None]

        phi, apar, bpar, epar = [expand(u[..., i]) for i in range(4)]
        grads = []
        for i in range(3):
            dx, dz, dp = [expand(du[..., i, k]) for k in range(3)]
            grads.append(
                (dx, br * dx + bz * dz + bt / self.coords[..., 0][:, None, :, None, None] * dp, dz)
            )
        phix, phiy, phiz = grads[0]
        ax, ay, az = grads[1]
        bx, by, bzfield = grads[2]
        dbx = self.geom_deriv[:, 0, 0][None, None, :, None, None]
        dbz = self.geom_deriv[:, 0, 1][None, None, :, None, None]
        dby = br * dbx + bz * dbz
        hx = self.charge * phix + self.mu * (dbx + bx)
        hy = self.charge * phiy + self.mu * (dby + by)
        hz = self.charge * phiz + self.mu * (dbz + bzfield)
        flutter = jnp.sqrt(2 / self.mass) * self.charge
        zx = self.charge * phix + self.mu * bx - flutter * self.v * ax
        zz = self.charge * phiz + self.mu * bzfield - flutter * self.v * az
        hyf = hy - flutter * self.v * ay
        bracket = (
            zx * fz - zz * fr - fz * (-self.mu * dbx + br * hyf) - fr * (self.mu * dbz - bz * hyf)
        )
        bracket = bracket - fy * (
            -br * (hz - flutter * self.v * az) + bz * (hx - flutter * self.v * ax)
        )
        curvature = -dyz * hx + (drz - dzr) * hy + dyr * hz
        flutter_grad = hx * (az - bz * ay) + hz * (br * ay - ax) + hy * (bz * ax - br * az)
        static = (
            -jnp.sqrt(2 / self.mass) * b * self.v * fy
            + 2 * RHO / self.charge * self.v**2 * (-dyz * fr + (drz - dzr) * fy + dyr * fz)
            + RHO / self.charge / bt * bracket
            + (
                b * hy / jnp.sqrt(2 * self.mass)
                - RHO / self.charge * curvature * self.v
                - RHO / jnp.sqrt(2 * self.mass) / bt * flutter_grad
            )
            * fv
        ) / bps
        dynamic = self.charge / jnp.sqrt(2 * self.mass) * epar * fv
        return (ft - static - self._collision(f, moments, b, bps) - dynamic) * self.mask

    def _field_forcing(self, time):
        return jax.vmap(jax.vmap(field_source))(self.q(time))

    def sources(self):
        return PrescribedSources(
            lambda: self.exact(0.0),
            self.forcing,
            lambda t: tuple(self.field_forcing(t)[..., i] for i in range(3)),
            lambda t: self.field_forcing(t)[..., 3],
        )


def write_case(root: Path, *, spacing, nphi=16, nvp=64, nmu=12):
    """Generate circular flux and all geometry through production preprocessing."""
    root.mkdir(parents=True, exist_ok=True)
    equilibrium = root / "circular.nc"
    with Dataset(equilibrium, "w") as ds:
        r = np.linspace(0.1, 3.0, 81)
        z = np.linspace(-2.0, 2.0, 81)
        ds.createDimension("R", len(r))
        ds.createDimension("Z", len(z))
        geom = ds.createGroup("Magnetic_geometry")
        geom.createVariable("R", "f8", ("R",))[:] = r
        geom.createVariable("Z", "f8", ("Z",))[:] = z
        geom.createVariable("psi", "f8", ("Z", "R"))[:] = 0.5 * (
            (r[None, :] - 1) ** 2 + z[:, None] ** 2
        )
        for k, v in {
            "magnetic_axis_R": 1.0,
            "magnetic_axis_Z": 0.0,
            "axis_Btor": 1.0,
            "magnetic_axis_units": "normalized",
            "axis_Btor_units": "normalized",
            "x_point_R": 1.0,
            "x_point_Z": -0.5,
            "x_point_units": "normalized",
        }.items():
            geom.setncattr(k, v)
        limits = ds.createGroup("Psi_limits")
        for k, v in {
            "psi_axis": 0.0,
            "psi_separatrix": 0.125,
            "rho_min": 0.0,
            "rho_max": 1.0,
        }.items():
            limits.setncattr(k, v)
        grid = ds.createGroup("Grid_limits")
        for k, v in {
            "spline_rmin": 0.1,
            "spline_rmax": 3.0,
            "spline_zmin": -2.0,
            "spline_zmax": 2.0,
            "grid_rmin": 0.5,
            "grid_rmax": 1.5,
            "grid_zmin": -0.5,
            "grid_zmax": 0.5,
        }.items():
            grid.setncattr(k, v)
        poly = ds.createGroup("divertor_polygon")
        poly.createDimension("points", 5)
        poly.createVariable("R_points", "f8", ("points",))[:] = [3, 4, 4, 3, 3]
        poly.createVariable("Z_points", "f8", ("points",))[:] = [3, 3, 4, 4, 3]
        poly.setncattr("invert", 0)
    # Choose moderate mass ratio and normalization: rho/L=.02, beta=.2.
    tref = 0.1
    nref = BETA / (403.0e-5 * tref)
    lref = 9.787151386e3 * np.sqrt(tref * 1.0e3) * 1.043968492e-8 / RHO
    params = root / "params_in.txt"
    params.write_text(f"""&params_normalization
 L_ref={lref:.17g}
 B_ref=1.0
 T_ref={tref}
 n_ref={nref:.17g}
/
&params_mesh
 equilibrium_type=3
 spacing_RZ={spacing}
 n_points_phi={nphi}
 n_points_vp={nvp}
 n_points_mu={nmu}
 n_points_sp=2
 length_vp=7.0
 length_mu=24.0
 quad_type_vp='simpson'
 grid_type_mu='gauss-laguerre'
 n_levels=3
 int_order=3
/
&equi_numerical_params
 equilibrium_case='circular'
 path_to_netcdf='.'
 flip_Z=.false.
 set_rhomin=.false.
/
&params_species
 masses=2.0,1.0
 charges=1.0,-1.0
 names='ions','electrons'
/
&params_gyrokinetic_system
 with_em_flutter=.true.
 with_bpar=.true.
 with_nlin_polarization=.false.
/
&params_initial_condition
 initial_perturbation='none'
 use_canonical_maxw=.false.
/
&params_time_loop
 dt=0.01
 n_timesteps=1
 steps_diagnostics=1
 steps_checkpoint=1
 time_stepping_scheme='rk4'
 start_from_checkpoint=.false.
/
&params_numerical_scheme
 buf_zone_size=0
 buf_zone_strength=0.0
 buf_zone_size_axis=0
 buf_zone_strength_axis=0.0
/
&params_collisions
 coll_type='bgk'
 relx_type='em'
 dens_floor=1.e-12
 temp_floor=1.e-12
/
""")
    for name in ("ions", "electrons"):
        (root / f"params_{name}.txt").write_text("""&params_species_config
 dist_initial_type='maxw'
 profile_type_dens='uniform'
 profile_type_temp='uniform'
 density=1.0
 temperature=1.0
/
""")
    generate_mesh_nc(
        output_mesh_path=root / "mesh.nc",
        equilibrium_path=equilibrium,
        params_path=params,
        flip_z=False,
        spline_backend_override="scipy",
        rk4_substeps=8,
        progress=lambda msg: print(msg, flush=True),
    )
    return params


def request(params, output, *, dt, steps, restart=None):
    req = RunRequest.from_paths(
        params,
        output_dir=output,
        field_solver="gmg",
        iterative_tol=1.0e-10,
        iterative_atol=1.0e-13,
        iterative_maxiter=200,
        gmg_preconditioner_precision="fp64",
        restart_dir=restart,
    )
    loop = replace(
        req.run.time_loop, dt=dt, n_timesteps=steps, start_from_checkpoint=restart is not None
    )
    return replace(req, run=replace(req.run, time_loop=loop))
