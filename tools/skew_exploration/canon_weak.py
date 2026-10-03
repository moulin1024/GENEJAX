import sys, numpy as np, json
n_ref = float(sys.argv[1]); CASE = sys.argv[2] if len(sys.argv) > 2 else 'canon32'
DTS = [float(x) for x in (sys.argv[3].split(',') if len(sys.argv) > 3 else ['1.5e-4', '2e-4', '3e-4'])]
sys.argv = ['x', CASE, str(n_ref), '0.02']
exec(open('canon_pred.py').read().split("x = (1/np.sqrt(bhat))/xi")[0])
res = {'n_ref': n_ref, 'bhat': bhat}
for dt in DTS:
    g0 = ferk_growth(dt, 0.0); r0 = rk_growth(dt, 0.0)
    lo, hi = 0.0, 0.02
    for _ in range(14):
        mid = 0.5*(lo+hi); (lo, hi) = (lo, mid) if ferk_growth(dt, mid) <= 1e-7 else (mid, hi)
    res[f'dt={dt:.1e}'] = dict(FERK4_growth_hy0=float(g0), RK4_growth_hy0=float(r0), hy_min=float(hi), FERK4_growth_hy002=float(ferk_growth(dt, 0.02)))
print(json.dumps(res))
