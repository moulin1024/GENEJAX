"""Create a run directory from base/ with namelist overrides: python mkcase.py NAME key=value ..."""
import sys, re, shutil, pathlib
name, kv = sys.argv[1], dict(a.split('=', 1) for a in sys.argv[2:])
d = pathlib.Path(name); d.mkdir(parents=True, exist_ok=True)
for f in ['mesh.nc', 'TCV-X21.nc', 'params_electrons.txt', 'params_ions.txt']:
    t = d / f
    if not t.exists(): t.symlink_to(pathlib.Path('../base') / f if d.parent == pathlib.Path('.') else (pathlib.Path('base').resolve() / f))
s = open('base/params_in.txt').read()
for k, v in kv.items():
    s, n = re.subn(rf'(?m)^(\s*{k}\s*=\s*)[^!\n]*', lambda m: m.group(1) + v, s)
    assert n == 1, (k, n)
open(d / 'params_in.txt', 'w').write(s)
print(d)
