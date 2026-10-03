"""Check: genejax skew parallel derivative equals D_s = (D - W^{-1} D^T W)/2, W = J|B|,
and W D_s is antisymmetric on the computational points.

Usage: python tools/check_skew_parallel_stencil.py CASE_DIR   (CASE_DIR contains mesh.nc)
"""
import os, sys, pathlib, numpy as np
os.environ["GENEJAX_PARALLEL_STENCIL"] = "skew"
from types import SimpleNamespace
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from genejax.kinetic import static_operator as so, _stencils as st
from genejax.workflows import static_model as sm
mesh = sm._read_mesh_summary(pathlib.Path(sys.argv[1]) / 'mesh.nc')
run = SimpleNamespace(numerical_scheme=SimpleNamespace(hyp_y=0.0))
ctx = sm._static_operator_context(run, mesh, None)
n_mesh = int(mesh['n_mesh']); n_phi = int(mesh['n_phi'])
maps_np = so._map_operators(ctx, n_mesh); pref_np = so._parallel_psolvers(ctx)
maps = so._jax_padded_maps(maps_np, n_mesh, jnp)
pref = {k: jnp.asarray(v) for k, v in pref_np.items()}
rng = np.random.default_rng(0)
F = rng.standard_normal((n_phi, n_mesh))
comp = ctx.metadata['mesh_masks']['is_compute'] == 1.0
F[:, ~comp] = 0.0
Fj = jnp.asarray(F)
DsF = np.stack([np.asarray(st.y_first_hyper_toroidal(Fj[p], Fj, maps, pref, p, with_hyp_y=False)[0]) for p in range(n_phi)])
# reference: assemble D and D_s as sparse matrices
import scipy.sparse as sp
c = [pref_np[k] for k in ('cd_mm', 'cd_m', 'cd_o', 'cd_p', 'cd_pp')]
Pc = sp.diags(comp.astype(float)); I = sp.identity(n_mesh, format='csr')
M = {-2: maps_np['mm'], -1: maps_np['m'], 0: I, 1: maps_np['p'], 2: maps_np['pp']}
rows = []
for p in range(n_phi):
    row = [None]*n_phi
    for k, o in enumerate((-2, -1, 0, 1, 2)):
        q = (p + o) % n_phi; blk = Pc @ sp.diags(c[k]) @ M[o] @ Pc
        row[q] = blk if row[q] is None else row[q] + blk
    rows.append(row)
D = sp.bmat(rows, format='csr')
w = np.tile(np.where(comp, ctx.equilibrium.fields['jacobian']*ctx.equilibrium.fields['absB'], 1.0), n_phi)
Ds = 0.5*(D - sp.diags(1/w) @ D.T @ sp.diags(w))
ref = (Ds @ F.ravel()).reshape(n_phi, n_mesh); ref[:, ~comp] = 0.0
err = np.abs(DsF - ref)[:, comp].max()/np.abs(ref[:, comp]).max()
cmask = np.tile(comp, n_phi); Wc = sp.diags(w*cmask); Dc = sp.diags(cmask.astype(float)) @ Ds @ sp.diags(cmask.astype(float))
skew = sp.linalg.norm(Wc @ Dc + Dc.T @ Wc)/sp.linalg.norm(Wc @ Dc)
print(f"max rel. difference genejax vs D_s: {err:.2e};  antisymmetry defect of W D_s on computational points: {skew:.2e}")
# field-term path: same operator applied to a single field
phi_all = jnp.asarray(F)
ft = [np.asarray(so.prepare_field_terms_toroidal(phi_all, phi_all, phi_all, p,
      {"neighbor": {k: jnp.asarray(v, dtype=jnp.int32) for k, v in so._neighbor_accessor(ctx).items()},
       "maps": maps, "y_prefac": pref, "abs_b": jnp.asarray(ctx.equilibrium.fields['absB'])},
      {"prefac_cd_xz": 1.0, "prefac_h2": 0.0}, with_bpar=False, with_nlin_polarization=False)["dphidy"]) for p in range(n_phi)]
ft = np.stack(ft)
print(f"field path: max rel. difference vs D_s: {np.abs(ft - ref)[:, comp].max()/np.abs(ref[:, comp]).max():.2e}")
