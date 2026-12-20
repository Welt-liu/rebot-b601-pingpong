"""Lock both selections and run held-out evaluations, with final-epoch controls."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SEED = 809173
BASE = Path("deploy/policies/bounce_dm_v1_it9995.npz")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def plan(root):
    cfg = json.loads((root/'config.json').read_text())
    selected = json.loads((root/'selection.json').read_text())
    if not (root/'done').is_file():
        raise ValueError("Training is not complete")
    for name,digest in cfg['files'].items():
        if sha(HERE/name)!=digest:
            raise ValueError(f"Training source changed: {name}")
    policies = {'base':BASE}
    for name,source in selected.items():
        p=Path(source['path'])
        if sha(p)!=source['sha256']:
            raise ValueError(f"Selected model changed: {p}")
        policies[name]=p
    for name,source in selected.items():
        if source['epoch']!=cfg['updates']:
            policies[name+'_last']=root/f"u{cfg['updates']:04d}"/f'{name}.npz'
    # Secondary comparison only. Keep one strong low-demand alternative per
    # branch when screening finds one, without changing the primary selection.
    with (root/'screen.csv').open() as f:
        screen=list(csv.DictReader(f))
    for name in selected:
        soft=[r for r in screen if r['policy']==name and int(r['success'])>=.75*int(r['drops'])
              and all(float(r[f'ms{j}'])==0. for j in range(1,7))]
        if not soft:
            continue
        epoch=int(max(soft,key=lambda r:float(r['rank']))['epoch'])
        actor=root/f"u{epoch:04d}"/f"{name}.npz"
        if actor not in policies.values():
            val=json.loads((root/f"screen_{epoch:04d}"/'config.json').read_text())
            assert sha(actor)==val['actor_sha256'][name]
            policies[name+'_soft']=actor
    return policies,cfg


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--isaac-python",type=Path,required=True)
    p.add_argument("--balls",type=int,default=64)
    p.add_argument("--jobs",type=int,default=5)
    args=p.parse_args()
    root=args.root
    models,cfg=plan(root)
    dist={k:sha(v) for k,v in models.items()}
    manifest=dict(actors=dist,paths={k:str(v) for k,v in models.items()},seed=SEED,balls=args.balls,goal=cfg['target_cm'],
                  screen=sha(root/'screen.csv'),selection=sha(root/'selection.json'))
    path=root/'test_plan.json'
    if path.exists():
        assert json.loads(path.read_text())==manifest
    else:
        with path.open('x') as f: json.dump(manifest,f,indent=2)
    params=['--seed',str(SEED),'--target-cm',str(cfg['target_cm']),'--balls',str(args.balls),
            '--policies',*[f'{k}={p}' for k,p in models.items()]]
    tasks=[('isaac',args.isaac_python,'isaac_check.py',[]),
           ('mujoco',sys.executable,'holdout.py',['--jobs',str(args.jobs)])]
    running=[]
    for name,python,script,extra in tasks:
        out=root/name
        if (out/'config.json').is_file():
            meta=json.loads((out/'config.json').read_text())
            assert meta['actor_sha256']==dist and meta['seed']==SEED and meta['balls']==args.balls
            continue
        cmd=[str(python),'-Bu',str(HERE/script),'--output',str(out),*extra,*params]
        print(' '.join(cmd),flush=True)
        with (root/(name+'.log')).open('w') as f:
            running.append((name,subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)))
    codes={name:worker.wait() for name,worker in running}
    print('Test processes',codes,flush=True)
    if any(codes.values()):
        raise SystemExit(1)


if __name__=='__main__':
    main()
