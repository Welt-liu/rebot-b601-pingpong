"""CPU validation during training. Select once per branch before opening test data."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

NAMES = ("scratch", "transfer")
BASE = Path("deploy/policies/bounce_dm_v1_it9995.npz")
SEED = 270593
N = 16


def ranking(row):
    # 1 point per success, tie band ~1 trial for stability, load and height.
    # Peaks are uncapped PD requests. Short episodes still have to earn points.
    excess = max(0., *[float(row[f'p{j}'])/tau-1 for j,tau in enumerate([27,27,27,7,7,7],1)])
    duration = sum(float(row[f'ms{j}']) for j in range(1,7))
    err = float(row['mae_cm'] or 17)
    return (int(row['success']) + .4*float(row['seconds'])/12
            + .4*int(row['three'])/N - .5*min(err/10,2.)
            - 2*excess - .5*min(duration/100,2.))


def run(root, watch):
    cfg = json.loads((root/'config.json').read_text())
    rows = []
    for epoch in range(12, cfg['updates']+1, 12):
        d=root/f'screen_{epoch:04d}'
        checkpoint=root/f'u{epoch:04d}'
        deadline=time.monotonic()+600
        while not ((root/'latest').exists() and int((root/'latest').read_text().strip()[1:] or '0')>=epoch):
            if not watch or time.monotonic()>deadline:
                raise RuntimeError(f'Checkpoint {epoch} not ready')
            time.sleep(3)
        actors={name:checkpoint/(name+'.npz') for name in NAMES}
        if epoch==12:
            actors={'base':BASE,**actors}
        if not (d/'summary.csv').exists():
            proc=subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('holdout.py')),
                    '--output',str(d),'--balls',str(N),'--jobs','5','--target-cm',str(cfg['target_cm']),
                    '--seed',str(SEED),'--policies',*[f'{k}={v}' for k,v in actors.items()]],
                    check=True,stdout=subprocess.DEVNULL)
        validation=json.loads((d/'config.json').read_text())
        assert validation['seed']==SEED and validation['balls']==N
        assert validation['actor_sha256']=={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in actors.items()}
        with (d/'summary.csv').open() as f:
            for r in csv.DictReader(f):
                rows.append(dict(epoch=epoch if r['policy']!='base' else 0,rank=round(ranking(r),6),**r))
                print(epoch,r['policy'],r['success'],'of',N,'three',r['three'],'peak J3',r['p3'],
                      'J4',r['p4'],'height',r['apex_cm'],'rank',rows[-1]['rank'],flush=True)
        with (root/'screen.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    best={name:max((r for r in rows if r['policy']==name),key=lambda r:r['rank']) for name in NAMES}
    result={}
    for name,r in best.items():
        actor = root/f"u{r['epoch']:04d}"/(name+'.npz')
        result[name] = dict(epoch=r['epoch'],path=str(actor),sha256=hashlib.sha256(actor.read_bytes()).hexdigest(),
                            rank=r['rank'],success=int(r['success']))
    (root/'selection.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--watch',action='store_true')
    args=p.parse_args()
    run(args.root,args.watch)
