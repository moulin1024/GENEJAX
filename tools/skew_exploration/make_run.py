import sys, re, csv, pathlib
base = pathlib.Path(__file__).resolve().parent.parent / 'canonL3'
row = next(r for r in csv.DictReader(open(pathlib.Path(__file__).parent / 'matrix.csv')) if r['id'] == sys.argv[1])
d = pathlib.Path(__file__).parent / row['id']; d.mkdir(exist_ok=True)
for f in ['mesh.nc', 'canonical_circular.nc', 'params_electrons.txt', 'params_ions.txt']:
    t = d / f
    if not t.exists(): t.symlink_to(base / f)
s = open(base / 'params_in.txt').read()
ov = {'n_ref': row['n_ref'], 'dt': row['dt'], 'hyp_y': row['hyp_y'], 'n_timesteps': row['steps'],
      'steps_diagnostics': '10', 'steps_checkpoint': row['steps'], 'time_stepping_scheme': f'"{row["scheme"]}"',
      'initial_perturbation': '"deterministic_noise"', 'noise_level': '1.0e-6', 'use_canonical_maxw': '.false.'}
for k, v in ov.items():
    s, n = re.subn(rf'(?m)^(\s*{k}\s*=\s*)[^!\n]*', lambda m: m.group(1) + v, s); assert n == 1, k
open(d / 'params_in.txt', 'w').write(s)
print(row['scheme'])
