"""Final paired Isaac Lab evaluation with native contacts and frozen model parameters."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

from arena import Arena, COR, cl, spec, ROOT, LO, HI
from camera import Camera
from task import ALPHA
sys.path.insert(0, str(ROOT/'tools'))
from dm_ppo.evaluate import score_lane, score


def simulate(arm,nets,seed,n):
    total = n*len(nets)
    s = arm.setup
    groups = [slice(j*n,(j+1)*n) for j in range(len(nets))]
    xyzh = np.tile(s['drop'][:n],(len(nets),1))
    ids = np.arange(total)
    q,v,link,_ = arm.reset_lanes(ids,xyzh,np.zeros_like(xyzh),np.zeros(total))
    # Identical exposure stream for all actors. Initial visibility has the same
    # two regimes as the CPU real-controller holdout. Keep lanes independent.
    opening = np.array([np.random.default_rng(np.random.SeedSequence(
        [seed,i,1]).spawn(5)[4]).uniform(.065,.110) if i%2 else 0. for i in range(n)])
    cam = Camera(total,seed+1,visibility_s=0.)
    for a in (cam.keys,cam.band_keys,cam.band,cam.shutter):
        for group in groups[1:]:
            a[group]=a[:n]
    cam.shutter += np.tile(opening,len(nets))
    actors = []
    for g,net in zip(groups,nets):
        policy=cl.Policy(q[g])
        policy.net=net
        actors.append(policy)
    sent = np.tile(cl.HOME,(total,1))
    target = sent.copy()
    dq = np.zeros_like(q)
    arm.history=torch.empty((total,cl.SUB,6),device=arm.sim.device)
    arm.ball_history=torch.empty_like(arm.history)
    wait,period = 200,2400
    path=np.empty(((wait+period)*cl.SUB+1,total,12),np.float32)
    path[0] = np.column_stack((xyzh,np.zeros_like(xyzh),link))
    start=np.full(total,-1,int)
    end=np.full(total,-1,int)
    reasons=np.full(total,'timeout',dtype='<U20')
    peak,over = np.zeros((2,total,6))
    lo,hi=q.copy(),q.copy()
    initial=np.zeros((total,2))
    outside,raw_sq=np.zeros((2,total))
    live = np.zeros(total,bool)
    pending = np.zeros(total,bool)
    for tick in range(1,wait+period+1):
        cap = cl.B.MAX_TARGET_RATE*cl.DT
        sent += np.clip(target-sent,-cap,cap)
        demand = np.abs(s['kp']*(sent-q)-s['kd']*v)
        peak = np.maximum(peak,demand*live[:,None])
        over += ((demand>spec.EFFORT_LIMIT)&live[:,None])*(1000*cl.DT)
        angles=arm.step(sent)
        interval=slice((tick-1)*cl.SUB+1,tick*cl.SUB+1)
        path[interval,:,:6] = arm.ball.transpose(1,0,2)
        path[interval,:,6:] = angles.transpose(1,0,2)
        outside += np.sum((angles[:,:,1]<LO[1])|(angles[:,:,1]>HI[1]),axis=1)*live*cl.H*1000
        prev=q
        q,v,link,_=arm.state()
        np.minimum(lo,q,out=lo,where=live[:,None])
        np.maximum(hi,q,out=hi,where=live[:,None])
        dq += ALPHA*((q-prev)/cl.DT-dq)
        est,ready,fresh=cam.step(arm.ball[:,-1],*cl.face(q),end<0,*cl.face(link))
        if tick%cl.DEC: continue
        center,_ = cl.face(q)
        low=est[:,2]-center[:,2]<-.05
        far=np.linalg.norm(est[:,:2]-cl.CENTER[:2],axis=1)>.25
        timed=live&(tick-start>=period)
        reasons[live & low]='below'
        reasons[live & far]='out'
        reasons[live & ~fresh]='camera'
        reasons[timed]='timeout'
        stop=live & (low|far|~fresh|timed)
        # Bouncer.episode samples while waiting, completes the current HOME
        # tick, then senses again before the first action. Allow exactly that
        # extra 20 ms in the held-out test, with no action on an invalid sample.
        waiting=(start<0)&(end<0)
        begin=waiting&pending&fresh&~low&~far&(tick<wait)
        missed=waiting&~begin&((tick>=wait)|pending)
        pending=waiting&ready&~begin&~missed
        end[stop|missed]=tick
        reasons[missed]='not triggered'
        start[begin]=tick
        initial[begin]=est[begin][:,[2,5]]
        lo[begin],hi[begin]=q[begin],q[begin]
        live=(start>=0)&(end<0)
        if not np.any(end<0): break
        for a,g in zip(actors,groups):
            # Waiting lanes are batched for inference only. Their discarded
            # outputs must never become the previous action on admission.
            reset=(~live[g])|begin[g]
            a.ema.prev_target[reset]=np.clip(q[g][reset],LO,HI)
            a.prev[reset]=0.
            last=a.prev
            obs,raw,goal=a.step(q[g],dq[g],est[g])
            assert not obs[begin[g],18:].any()
            raw_sq[g]+=np.mean((raw-last)**2,axis=1)*live[g]
            target[g]=np.clip(goal-s['offset'],*spec.URDF_JOINT_LIMITS.T)+s['offset']
        target[~live]=cl.HOME
        if tick%400==0: print(tick*cl.DT,'s, active',live.sum(),flush=True)
    assert np.all(end>=0)
    return locals_for_score(path,start,end,reasons,peak,over,hi,lo,initial,outside,raw_sq,opening,xyzh)


def locals_for_score(path,start,end,reasons,peak,over,hi,lo,initial,outside,raw_sq,opening,xyzh):
    return dict(path=path,start=start,end=end,reasons=reasons,peak=peak,over=over,
                rom=np.rad2deg(hi-lo),initial=initial,outside=outside,raw_sq=raw_sq,
                opening=opening,drop=xyzh)


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    paths = {k:Path(v) for k,v in (x.split('=',1) for x in args.policies)}
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    n=args.balls
    arm=Arena(n*len(paths),args.seed)
    try:
        r=simulate(arm,[cl.NumpyMLPPolicy(path) for path in paths.values()],args.seed,n)
    finally:
        arm.close()
    episodes,hits=[],[]
    for i,beg in enumerate(r['start']):
        end=r['end'][i]
        active=beg>=0
        beg=beg if active else end
        policy=list(paths)[i//n]
        trajectory=r['path'][beg*cl.SUB:end*cl.SUB+1,i].astype(float)
        key=dict(policy=policy,lane=i%n+1)
        row,h=score_lane(key,trajectory,r['reasons'][i],r['peak'][i],r['over'][i],
                         r['rom'][i],np.sqrt(r['raw_sq'][i]/max(1,(end-beg)//cl.DEC)),r['drop'][i])
        row.update(triggered=int(active),three=int(row['streak']>=3),
                   j2_outside_action_ms=r['outside'][i],sd_cm=row['apex_sd_cm'],
                   visible_after_ms=r['opening'][i%n]*1000,
                   first_z=r['initial'][i,0] if active else None,
                   first_vz=r['initial'][i,1] if active else None,
                   prepare_ms=h[0]['t_s']*1000 if h else None,
                   start_ms=beg*5 if active else None,
                   mae_cm=score.stats([abs(e['apex_cm']-args.target_cm) for e in h if e['apex_cm'] is not None]))
        for j in range(3):
            row[f'apex{j+1}_cm']=h[j]['apex_cm'] if len(h)>j else None
        hits.extend(h)
        episodes.append(row)
    score.write(out,'episodes',episodes)
    if hits: score.write(out,'hits',hits)
    config=dict(seed=args.seed,balls=n,target_cm=args.target_cm,cor=COR,wait_to_first_action_ms=20,
                actor_sha256={k:cl.sha256(v) for k,v in paths.items()},
                params_sha256=cl.PARAM_SHA,code_sha256=cl.sha256(Path(__file__)))
    (out/'config.json').write_text(json.dumps(config,indent=2))
    for p in paths:
        rows=[row for row in episodes if row['policy']==p]
        print(p,'started',sum(x['triggered'] for x in rows),'success',sum(x['success'] for x in rows),
              'mean hits',np.mean([x['hits'] for x in rows]))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--policies',nargs='+',required=True)
    parser.add_argument('--balls',type=int,default=64)
    parser.add_argument('--target-cm',type=int,default=17)
    parser.add_argument('--seed',type=int,default=809173)
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args())
