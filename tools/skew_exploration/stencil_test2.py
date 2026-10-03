import sys, numpy as np, netCDF4 as nc, scipy.sparse as sp
case = sys.argv[1]
d = nc.Dataset(f'{case}/mesh.nc'); g = lambda a, b: np.asarray(d[a][b][0], float)
nphi = d['phi_grid/phi'].shape[0]; nrz = g('RZ_grid', 'R').size
comp = (g('parcon','not_in_target')*g('RZ_grid','not_ghost')*g('RZ_grid','not_filler')) == 1
def csr(name):
    G = d['map_matrices'][name]; i, j, v = (np.asarray(G[k][:]) for k in ('i','j','val'))
    return sp.csr_matrix((v, j-1, i-1), shape=(nrz, nrz))
maps = {o: csr(f'map_{n}_plane001') for o, n in [(-2,'negative2'),(-1,'negative1'),(1,'positive1'),(2,'positive2')]}
dist = {o: g('parcon', k) for o, k in [(-2,'fll_negative2'),(-1,'fll_negative1'),(1,'fll_positive1'),(2,'fll_positive2')]}
nodes = np.stack([-dist[-2], -dist[-1], 0*dist[1], dist[1], dist[2]], 1)
A = np.stack([nodes**k for k in range(5)], 1); rhs = np.zeros((nrz, 5)); rhs[:, 1] = 1.0
c1 = np.zeros((nrz, 5)); c1[comp] = np.linalg.solve(A[comp], rhs[comp][..., None])[..., 0]
Pc = sp.diags(comp.astype(float))
rows = []
for p in range(nphi):
    row = [None]*nphi
    for k, o in enumerate((-2, -1, 0, 1, 2)):
        q = (p + o) % nphi; Mo = sp.identity(nrz, format='csr') if o == 0 else maps[o]
        blk = Pc @ sp.diags(c1[:, k]) @ Mo @ Pc
        row[q] = blk if row[q] is None else row[q] + blk
    rows.append(row)
D = sp.bmat(rows, format='csr')
# interior rows: all stencil neighbours computational
touch = np.ones(nrz, bool)
for o, Mo in maps.items():
    bad = Mo @ (~comp).astype(float)
    touch &= bad < 1e-12
interior = np.tile(comp & touch, nphi)
R, Z = g('RZ_grid','R'), g('RZ_grid','Z'); phi = np.asarray(d['phi_grid/phi'][:])
bR, bZ, bt, B = g('magnetic_field','normb_R'), g('magnetic_field','normb_Z'), g('magnetic_field','normb_tor'), g('magnetic_field','absB')
compall = np.tile(comp, nphi)
def field(ph):  return np.sin(ph)*(R-1)**2 + np.cos(ph)*Z**2
def dfield(ph): return bt/R*(np.cos(ph)*(R-1)**2 - np.sin(ph)*Z**2) + bR*2*np.sin(ph)*(R-1) + bZ*2*np.cos(ph)*Z
F = np.concatenate([field(ph) for ph in phi]); dF = np.concatenate([dfield(ph) for ph in phi])
vol = g('RZ_grid','RZw')*g('RZ_grid','jacobian')
def err(M, sel):
    e = (M@F - dF)[sel]; return float(np.sqrt(np.mean(e**2)/np.mean(dF[sel]**2)))
print(f"{case}: interior fraction {interior[compall].mean():.2f}")
print(f"  native D: interior rel err {err(D, interior):.2e}")
for name, w1 in [('dV', vol), ('B dV', vol*B)]:
    w = np.tile(np.where(comp, w1, 1.0), nphi); W, Wi = sp.diags(w), sp.diags(1/w)
    Ds = 0.5*(D - Wi @ D.T @ W)
    Wc = sp.diags(w*compall)
    skew = sp.linalg.norm(Wc@Ds + Ds.T@Wc)/sp.linalg.norm(Wc@Ds)
    print(f"  skew D_s (W = {name:5s}): skew defect {skew:.1e}, interior rel err {err(Ds, interior):.2e}")
