#!/bin/bash
# check.sh ID SCHEME N_REF DT HYP STEPS
cd "$(dirname "$0")"; source ../base/env4.sh
id=$1; mkdir -p checks; python3 - "$@" <<'PY'
import sys,re,pathlib
_,id,sch,nref,dt,hy,st=sys.argv
base=pathlib.Path('../canonL3').resolve(); d=pathlib.Path('checks')/id; d.mkdir(exist_ok=True)
for f in ['mesh.nc','canonical_circular.nc','params_electrons.txt','params_ions.txt']:
    t=d/f
    if not t.exists(): t.symlink_to(base/f)
s=open(base/'params_in.txt').read()
for k,v in {'n_ref':nref,'dt':dt,'hyp_y':hy,'n_timesteps':st,'steps_diagnostics':'10','steps_checkpoint':st,'time_stepping_scheme':f'"{sch}"','initial_perturbation':'"deterministic_noise"','noise_level':'1.0e-6','use_canonical_maxw':'.false.'}.items():
    s,n=re.subn(rf'(?m)^(\s*{k}\s*=\s*)[^!\n]*',lambda m:m.group(1)+v,s); assert n==1,k
open(d/'params_in.txt','w').write(s)
PY
cd checks/$id && /usr/bin/time -p python3 -m genejax run params_in.txt --field-solver gmg --time-stepping-scheme $2 --output-dir out > run.log 2>&1; echo "rc=$?" >> run.log
