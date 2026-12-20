"""Paired offline PPO on Isaac Lab. Run from the DM repo, no device entry points."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from arena import Arena, COR, cl, spec
from task import Bounce, TIMEOUT, curriculum
from learner import Learner, BASE

NAMES = ('scratch','transfer')


def dump(x):
    return json.dumps(x,allow_nan=False,ensure_ascii=False)


def run(args):
    if spec.ARM != 'dm' or not 0 < args.envs or args.rollout < 12 or args.updates < 4:
        raise ValueError('Expected DM and a positive paired rollout budget')
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    group = [slice(i*args.envs,(i+1)*args.envs) for i in range(2)]
    agents = [Learner(name,args.seed+100) for name in NAMES]
    if args.resume:
        for a,name in zip(agents,NAMES):
            a.restore(args.resume/(name+'.pt'))
    begin = agents[0].iteration
    if agents[1].iteration != begin or begin>=args.updates:
        raise ValueError('Check resume epoch')
    sim = Arena(2*args.envs,args.seed)
    try:
        env = Bounce(sim,args.seed,args.target_cm*.01,curriculum(begin+1,args.updates))
        np.testing.assert_allclose(env.ball[group[0]],env.ball[group[1]])
        cfg = dict(seed=args.seed,envs_per_arm=args.envs,updates=args.updates,rollout=args.rollout,
                   start_update=begin+1,resume=str(args.resume),target_cm=args.target_cm,
                   cor=COR,training_spread=[.685,.815],step_hz=[2000,200,50],max_episode=TIMEOUT,
                   init=NAMES,transfer=cl.sha256(BASE),params=cl.sha256(cl.PARAM),
                   limits=sim.bounds[0].tolist(),window=cl.B.JOINT_LIMITS.tolist(),
                   pd=[sim.setup[k].tolist() for k in ('kp','kd')],
                   files={p.name:cl.sha256(p) for p in Path(__file__).parent.glob('*.py')})
        (out/'config.json').write_text(json.dumps(cfg,indent=2))
        start = time.monotonic()
        checkpoints={1,args.updates,*(range(args.save_every,args.updates+1,args.save_every))}
        with (out/'progress.jsonl').open('x') as log, (out/'episodes.jsonl').open('x') as episodes:
            for epoch in range(begin+1,args.updates+1):
                stage=curriculum(epoch,args.updates)
                history,rows=[],[]
                weak=np.zeros(env.n,int)
                for j in range(args.rollout):
                    obs=env.obs()
                    raw,lp,value=(np.concatenate(parts) for parts in zip(*[
                        a.act(obs[g]) for a,g in zip(agents,group)]))
                    reward,done,valid,timeout,end,stats,w=env.step(raw,stage)
                    boot=np.zeros(env.n,np.float32)
                    for a,g in zip(agents,group):
                        if timeout[g].any():
                            boot[g][timeout[g]]=a.value(end[g][timeout[g]])
                    weak+=w
                    history.append((obs,raw,lp,value,reward,done,valid,boot))
                    rows.extend(stats)
                for r in rows:
                    r['branch']=NAMES[r['lane']//args.envs]
                    r['update']=epoch
                    print(dump(r),file=episodes)
                episodes.flush()
                arrays=[np.stack(z) for z in zip(*history)]
                last=env.obs()
                for name,a,g in zip(NAMES,agents,group):
                    x=[d[:,g] for d in arrays]
                    m=a.update(*x[:6],last[g],x[6],x[7])
                    r=[e for e in rows if e['branch']==name and e['trigger']]
                    def avg(k):
                        v=[e[k] for e in r if e[k] is not None]
                        return round(float(np.mean(v)),5) if v else None
                    m.update(branch=name,stage=stage,finished=len(r),hits=avg('hits'),
                             strong=avg('strong'),seconds=avg('seconds'),height=avg('apex_cm'),
                             camera=avg('camera'),weak=int(weak[g].sum()),
                             elapsed_s=round(time.monotonic()-start,2))
                    print(dump(m),file=log,flush=True)
                    print(epoch,stage,name,'steps',m['valid_steps'],'hits',m['hits'],'height',
                          m['height'],'reward',round(m['reward_mean'],4),'std',round(m['std'],3),
                          'KL',round(m['kl'],4),'s',m['elapsed_s'],flush=True)
                if epoch in checkpoints:
                    for name,a in zip(NAMES,agents):
                        a.save(out/f'u{epoch:04d}'/name)
                    (out/'latest').write_text(f'u{epoch:04d}\n')
    finally:
        sim.close()
    (out/'done').write_text('Finished paired PPO updates\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--envs',type=int,default=768)
    p.add_argument('--updates',type=int,default=144)
    p.add_argument('--rollout',type=int,default=24)
    p.add_argument('--save-every',type=int,default=12)
    p.add_argument('--seed',type=int,default=636127)
    p.add_argument('--target-cm',type=int,choices=(15,17),default=17)
    p.add_argument('--resume',type=Path)
    p.add_argument('--output',type=Path,required=True)
    run(p.parse_args())
