"""Predictions for the canonical circular case (uniform n, T): mesh metrics, kinetic limit,
FERK4 field-mediated limit and shielding growth from the paper's slab model.
Usage: python canon_pred.py CASE_DIR n_ref [hyp_y] [length_vp]"""
import sys, json, numpy as np, netCDF4 as nc
sys.path.insert(0, '../paper/latex/figures')
from sec5_model import model, aug, rk4_growth, R4
case, n_ref = sys.argv[1], float(sys.argv[2])
hyp_y = float(sys.argv[3]) if len(sys.argv) > 3 and not sys.argv[3].startswith('--') else 0.0
me = 0.0005486; mi = 2.0
d = nc.Dataset(f'{case}/mesh.nc'); p = 0
g = lambda a, b: np.asarray(d[a][b][p], float)
m = (g('parcon','not_in_target')*g('RZ_grid','not_ghost')*g('RZ_grid','not_filler')) == 1
fm2, fm1, fp1, fp2 = [g('parcon', k)[m] for k in ('fll_negative2','fll_negative1','fll_positive1','fll_positive2')]
nodes = np.stack([-fm2, -fm1, 0*fm1, fp1, fp2], 1)
def fdw(x, o):
    from math import factorial
    A = np.stack([x**k for k in range(5)], 1); b = np.zeros((x.shape[0], 5)); b[:, o] = factorial(o)
    return np.linalg.solve(A, b[..., None])[..., 0]
c1, c4 = fdw(nodes, 1), fdw(nodes, 4); dz = 0.25*(nodes[:, 4]-nodes[:, 0])
ks = np.linspace(0, 1, 97)[1:]*np.pi/dz[:, None]
E = np.exp(1j*ks[:, :, None]*nodes[:, None, :])
S1 = (E*c1[:, None, :]).sum(-1); S4 = (E*c4[:, None, :]).sum(-1).real
kpar = np.abs(S1.imag).max(1)
vp = np.asarray(d['vp_grid/vp'][:]); mu = np.asarray(d['mu_grid/mu'][:])
dBds = g('magnetic_field', 'dabsBdy')[m]
vmax = vp.max()*np.sqrt(2/me); kv = 1.3722/(vp[1]-vp[0]); amir = (1/np.sqrt(2*me))*mu.max()*np.abs(dBds)*kv
SYM = '--sym' in sys.argv
lam = []
for v in (vmax, -vmax):
    for s in (1, -1):
        lam.append(-v*(1j*S1.imag if SYM else S1) + 1j*s*amir[:, None] - hyp_y*S4)
lam = np.concatenate(lam, 1)
lo = np.full(m.sum(), 1e-8); hi = np.full(m.sum(), 1e-1)
for _ in range(50):
    mid = np.sqrt(lo*hi); ok = np.abs(R4(mid[:, None]*lam)).max(1) <= 1+1e-12
    lo = np.where(ok, mid, lo); hi = np.where(ok, hi, mid)
dt_kin = lo.min()
# plasma parameters (GENE-X normalization, T_e = T_i = 1)
B_ref = 1.0; T_ref = 0.02
beta = 403.0e-5*n_ref*T_ref/B_ref**2; bhat = beta*(mi/me)/2
rho_s = np.sqrt(mi*1.6726e-27*T_ref*1.602e-16)/(1.602e-19*B_ref)        # m, L_ref = 1 m
xi = vp.max()*np.sqrt(2)                                                  # v_max / v_t
kperps = [2*np.pi/1.15*rho_s, np.pi/0.025*rho_s]                          # box and grid scale, units rho_s
vti = 1/np.sqrt(mi)                                                       # c_ref units
dzmin = dz.min(); THETA = np.linspace(0.05, np.pi-0.05, 24)
kap = lambda t: (8*np.sin(t)-np.sin(2*t))/6
def ferk_growth(dt, hy):
    worst = -np.inf
    for t in THETA:
        k = kap(t)/dzmin; hm = dt*k*vti                                   # model step (units 1/(k v_ti))
        gam = hy*(2-2*np.cos(t))**2/dzmin**4/(k*vti)                      # damping rate in model units
        for kp in kperps:
            M = model(kp, bhat, N=len(vp), vmax=xi, gamma=gam)
            worst = max(worst, np.log(np.abs(np.linalg.eigvals(aug(hm, M))).max()))
    return worst
def rk_growth(dt, hy):
    worst = -np.inf
    for t in THETA:
        k = kap(t)/dzmin; hm = dt*k*vti; gam = hy*(2-2*np.cos(t))**2/dzmin**4/(k*vti)
        for kp in kperps:
            worst = max(worst, rk4_growth(hm, model(kp, bhat, N=len(vp), vmax=xi, gamma=gam)))
    return worst
def limit(fun, tol, lo_, hi_):
    for _ in range(18):
        mid = np.sqrt(lo_*hi_); lo_, hi_ = (mid, hi_) if fun(mid) <= tol else (lo_, mid)
    return lo_
x = (1/np.sqrt(bhat))/xi
out = dict(case=case, n_ref=n_ref, hyp_y=hyp_y, n_points=int(m.sum()),
           dz=[float(dz.min()), float(np.median(dz)), float(dz.max())], kpar_max=float(kpar.max()),
           ReS1dz_max=float(np.abs(S1.real*dz[:, None]).max()), mirror_omega_max=float(amir.max()),
           dt_kin=float(dt_kin), bhat=float(bhat), rho_s=float(rho_s), kperp_rho_s=[float(k) for k in kperps],
           x_box=float(x), v_max_over_vte=float(xi))
out['dt_FERK4_model'] = float(limit(lambda h: ferk_growth(h, hyp_y), 1e-6, 1e-7, 3e-2))
out['dt_RK4_model'] = float(limit(lambda h: rk_growth(h, hyp_y), 1e-9, 1e-7, 3e-2))
print(json.dumps(out, indent=1))
