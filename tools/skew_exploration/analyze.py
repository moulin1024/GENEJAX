"""Analyse the canonical-case runs: grid-scale field energy from the parallel fourth-derivative
stencil on the field-line maps, growth per step, and comparison with the predictions.
Usage: python analyze.py [run_id ...]   (default: all finished runs)"""
import sys, csv, glob, json, pathlib, numpy as np, netCDF4 as nc
import scipy.sparse as sp
here = pathlib.Path(__file__).parent
mesh = nc.Dataset(here.parent / 'canonL3' / 'mesh.nc')
g = lambda a, b: np.asarray(mesh[a][b][0], float)
comp = (g('parcon', 'not_in_target')*g('RZ_grid', 'not_ghost')*g('RZ_grid', 'not_filler')) == 1
R, Z = g('RZ_grid', 'R'), g('RZ_grid', 'Z')
nrz = comp.size
def csr(name):
    G = mesh['map_matrices'][name]
    i, j, v = (np.asarray(G[k][:]) for k in ('i', 'j', 'val'))
    base = 1 if i[0] == 1 else 0
    return sp.csr_matrix((v, j - base, i - base), shape=(nrz, nrz))
Mp1, Mp2, Mm1, Mm2 = (csr(f'map_{k}_plane001') for k in ('positive1', 'positive2', 'negative1', 'negative2'))
dist = [g('parcon', k) for k in ('fll_negative2', 'fll_negative1', 'fll_positive1', 'fll_positive2')]
nodes = np.stack([-dist[0], -dist[1], 0*dist[0], dist[2], dist[3]], 1)
from math import factorial
A = np.stack([nodes**k for k in range(5)], 1); b = np.zeros((nrz, 5)); b[:, 4] = factorial(4)
ok = comp & np.all(np.isfinite(nodes), 1) & (np.abs(np.linalg.det(A)) > 0)
c4 = np.zeros((nrz, 5)); c4[ok] = np.linalg.solve(A[ok], b[ok][..., None])[..., 0]
dz = 0.25*(nodes[:, 4]-nodes[:, 0])
def d4(u):                                   # u: (nphi, nrz) -> dz^4 * d^4u/ds^4 on each plane
    n = u.shape[0]; out = np.zeros_like(u)
    for p in range(n):
        st = [Mm2 @ u[(p-2) % n], Mm1 @ u[(p-1) % n], u[p], Mp1 @ u[(p+1) % n], Mp2 @ u[(p+2) % n]]
        out[p] = sum(c4[:, k]*st[k] for k in range(5))*dz**4
    out[:, ~ok] = 0
    return out
def load(run):
    t, phi, apar = [], [], []
    for f in sorted(glob.glob(str(run / 'out' / 'part_*' / 'em_fields.nc')), key=lambda s: int(s.split('part_')[1].split('/')[0])):
        with nc.Dataset(f) as d:
            t.append(d['time'][:]); phi.append(d['es_pot'][:]); apar.append(d['A_par'][:])
    return np.concatenate(t), np.concatenate(phi), np.concatenate(apar)
def growth(steps, E):
    """amplitude growth per step from the late half of log E, ignoring non-finite values"""
    m = np.isfinite(E) & (E > 0)
    if m.sum() < 6: return float('nan')
    s, y = steps[m], 0.5*np.log(E[m])
    k = len(s)//2
    return float(np.polyfit(s[k:], y[k:], 1)[0])
rows = {r['id']: r for r in csv.DictReader(open(here / 'matrix.csv'))}
ids = sys.argv[1:] or [r for r in rows if (here / r / 'DONE').exists()]
summary = {}
for rid in ids:
    run = here / rid; r = rows[rid]
    try:
        t, phi, apar = load(run)
    except Exception as e:
        summary[rid] = dict(error=str(e)); continue
    steps = np.rint(t/float(r['dt'])).astype(int)
    res = {}
    for name, u in (('phi', phi), ('A_par', apar)):
        Etot = np.array([np.sum(x[:, comp]**2) for x in u])
        Egs = np.array([np.sum(d4(x)[:, comp]**2) for x in u])
        res[name] = dict(growth_total=growth(steps, Etot), growth_gridscale=growth(steps, Egs),
                         E_gs_first=float(Egs[0]), E_gs_last=float(Egs[-1]), finite=bool(np.all(np.isfinite(Egs))))
        if name == 'phi' and np.isfinite(Egs[-1]):
            q = np.abs(d4(u[-1]))*comp; p, i = np.unravel_index(np.nanargmax(q), q.shape)
            res['max_gridscale_at'] = dict(R=float(R[i]), Z=float(Z[i]), plane=int(p))
    res.update(steps=int(steps[-1]), scheme=r['scheme'], dt=r['dt'], hyp_y=r['hyp_y'], n_ref=r['n_ref'], prediction=r['prediction'],
               rc=open(run / 'DONE').read().strip() if (run / 'DONE').exists() else 'running')
    summary[rid] = res
    print(f"{rid:28s} steps={res['steps']:5d} rc={res['rc']:>3s} | phi gs growth/step={res['phi']['growth_gridscale']:+.2e}"
          f"  A_par gs={res['A_par']['growth_gridscale']:+.2e} | predicted: {r['prediction']}")
json.dump(summary, open(here / 'summary.json', 'w'), indent=1)
