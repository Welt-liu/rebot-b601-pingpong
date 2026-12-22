"""Reduce completed sweeps and plots from logs only. No simulator needed."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

BRANCHES=('scratch','transfer')
COLORS={'scratch':'#006e68','transfer':'#a84424'}
LABELS={'scratch':'从零','transfer':'继承','base':'作者原版','scratch_last':'从零末轮','transfer_last':'继承末轮'}


def read(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def write(path, rows):
    with path.open('w') as out:
        w=csv.DictWriter(out,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def nums(rows,field):
    return np.array([float(r[field]) for r in rows if r[field]!=''])


def mean(rows,field):
    v=nums(rows,field)
    return float(np.mean(v)) if len(v) else None


def train_report(root):
    cfg=json.loads((root/'config.json').read_text())
    steps=[json.loads(line) for line in (root/'progress.jsonl').read_text().splitlines()]
    # Each new training process starts a fresh monotonic timer. Keep raw logs intact.
    for branch in BRANCHES:
        elapsed = offset = 0.
        for row in (s for s in steps if s['branch']==branch):
            if row['elapsed_s']+offset < elapsed:
                offset = elapsed
            elapsed = row['elapsed_s']+offset
            row['elapsed_s'] = round(elapsed,2)
    rows=read(root/'screen.csv')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.sans-serif':['Noto Sans CJK SC','DejaVu Sans'],'font.size':11,
                         'axes.unicode_minus':False,'text.color':'#172338','axes.labelcolor':'#172338',
                         'axes.titleweight':'bold','axes.titlecolor':'#172338','axes.titlesize':13})
    fig,grid=plt.subplots(2,2,figsize=(12,7.8),layout='constrained')
    fig.suptitle('B601-DM  /  Isaac Lab 双惯量训练与固定 16 球验证',fontsize=18,fontweight='bold')
    fields=['reward_mean','success','apex_cm','p3']
    titles=['训练中每步平均奖励','MuJoCo 验证 · 成功球数','每球平均顶点（cm）','J3 限幅前名义峰值（N·m）']
    for ax,k,title in zip(grid.ravel(),fields,titles):
        ax.set_title(title,loc='left',pad=10)
        ax.spines[['top','right','left']].set_visible(False)
        ax.spines['bottom'].set_color('#c3d0db')
        ax.grid(axis='y',lw=.7,color='#d6e0e9')
        ax.set_axisbelow(True)
        ax.set_xlim(0,cfg['updates']+3)
        ax.set_xticks(range(0,cfg['updates']+1,24))
        for q in (.25,.5,.75):
            ax.axvline(q*cfg['updates'],ls=':',lw=1,color='#92a7b5')
        if k!='reward_mean':
            ref={'apex_cm':cfg['target_cm'],'p3':27,'success':float(rows[0]['success'])}[k]
            ax.axhline(ref,ls='--',color='#4c5865',lw=1,label={'apex_cm':'目标高度','p3':'J3 参考值','success':'作者原版'}[k])
        if k=='success':
            ax.set_ylim(-.8,17)
            ax.set_yticks([0,4,8,12,16])
        for name in BRANCHES:
            if k=='reward_mean':
                a=[r for r in steps if r['branch']==name]
                x=nums(a,'iteration')
                y=nums(a,k)
                ax.plot(x,y,c=COLORS[name],alpha=.24,lw=1)
                if len(y)>=5:
                    y=np.convolve(y,np.ones(5)/5,mode='valid')
                    x=x[4:]
                marker=None
            else:
                a=[r for r in rows if r['policy']==name and r[k]!='']
                x,y=nums(a,'epoch'),nums(a,k)
                marker='o'
            ax.plot(x,y,lw=2,c=COLORS[name],label=LABELS[name],marker=marker,ms=5)
        ax.set_xlabel('PPO 更新轮次')
        ax.legend(ncol=3,frameon=False,loc='best',fontsize=9)
    fig.savefig(root/'curves.png',dpi=150)
    plt.close(fig)
    report=[]
    for name in BRANCHES:
        for phase in [1,2,3,4,0]:
            vs=[r for r in steps if r['branch']==name and (phase==0 or r['stage']==phase)]
            if not vs: continue
            report.append(dict(branch=name,stage=phase or 'all',updates=len(vs),
                        budget=len(vs)*cfg['rollout']*cfg['envs_per_arm'],
                        valid=sum(r['valid_steps'] for r in vs),weak_candidates=sum(r['weak'] for r in vs),
                        final_std=vs[-1]['std'],last_lr=vs[-1]['lr'],last_kl=vs[-1]['kl'],
                        end_elapsed_s=vs[-1]['elapsed_s']))
    write(root/'training_summary.csv',report)
    print([r for r in report if r['stage']=='all'])


def summarize(root):
    plan=json.loads((root/'test_plan.json').read_text())
    all_rows=[]
    paired=[]
    startup=[]
    drops=None
    opening=None
    for engine in ('mujoco','isaac'):
        dest=root/engine
        cfg=json.loads((dest/'config.json').read_text())
        assert cfg['seed']==plan['seed'] and cfg['actor_sha256']==plan['actors']
        data=read(dest/'episodes.csv')
        h=read(dest/'hits.csv') if (dest/'hits.csv').is_file() else []
        pairs={}
        for name in cfg['actor_sha256']:
            rows=sorted([r for r in data if r['policy']==name],key=lambda r:int(r['lane']))
            assert [int(r['lane']) for r in rows]==list(range(1,plan['balls']+1))
            coords=np.array([[float(r['drop_'+a]) for a in 'xyz'] for r in rows])
            if drops is None: drops=coords
            np.testing.assert_allclose(coords,drops,atol=1e-8)
            delays=nums(rows,'visible_after_ms')
            if opening is None: opening=delays
            np.testing.assert_allclose(delays,opening,atol=1e-6)
            for delayed in (False,True):
                subset=[r for r in rows if (float(r['visible_after_ms'])>0)==delayed]
                active=[r for r in subset if int(r['triggered'])]
                if not subset: continue
                startup.append(dict(engine=engine,policy=name,visibility='late' if delayed else 'early',
                                    drops=len(subset),active=len(active),success=int(nums(subset,'success').sum()),
                                    three=int(nums(active,'three').sum()),first_vz=mean(active,'first_vz'),
                                    start_ms=mean(active,'start_ms'),prepare_ms=mean(active,'prepare_ms'),
                                    apex1_cm=mean(active,'apex1_cm'),streak=mean(active,'streak'),
                                    seconds=mean(active,'seconds')))
            live=[r for r in rows if int(r['triggered'])]
            all_hits=[r for r in h if r['policy']==name]
            assert len(all_hits)==sum(int(r['hits']) for r in live)
            vals=nums(rows,'success')
            pairs[name]=vals
            time=nums(live,'seconds').sum()
            restitution=nums(all_hits,'measured_e')
            summary=dict(engine=engine,policy=name,drops=len(rows),active=len(live),success=int(vals.sum()),
                         three=int(nums(live,'three').sum()),median_e=float(np.median(restitution)) if len(restitution) else None,
                         total_seconds=time,j2_outside_action_ms=nums(live,'j2_outside_action_ms').sum())
            for field in ('seconds','hits','streak','apex_cm','mae_cm','sd_cm','radius_mm','prepare_ms','first_vz',
                          'apex1_cm','apex2_cm','apex3_cm'):
                summary[field]=mean(live,field)
            summary['rom_total_deg']=sum(mean(live,f'rom{j}') for j in range(1,7)) if live else None
            for j in range(1,7):
                peaks=nums(live,f'p{j}')
                summary[f'rom{j}']=mean(live,f'rom{j}')
                summary[f'p{j}']=float(max(peaks)) if len(peaks) else None
                summary[f'p95_{j}']=float(np.percentile(peaks,95)) if len(peaks) else None
                duration=nums(live,f'ms{j}')
                summary[f'ms{j}']=duration.sum()
                summary[f'over_balls{j}']=int(sum(duration>0))
                summary[f'ms{j}_per_s']=duration.sum()/time if time else None
            all_rows.append(summary)
            print(engine,name,summary['success'],len(live),*[round(summary[k],2) if summary[k] is not None else '-' for k in
                  ('seconds','streak','apex_cm','mae_cm','rom_total_deg','p2','p3','p4','ms3','ms4')])
        for name,base in [('scratch','base'),('transfer','base'),('transfer','scratch')]:
            diff=pairs[name]-pairs[base]
            paired.append(dict(engine=engine,candidate=name,reference=base,wins=sum(diff>0),
                               losses=sum(diff<0),both_success=sum((pairs[name]+pairs[base])==2),
                               both_failed=sum((pairs[name]+pairs[base])==0),delta_pp=100*np.mean(diff)))
    write(root/'comparison.csv',all_rows)
    write(root/'paired.csv',paired)
    write(root/'startup.csv',startup)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    opt=parser.parse_args()
    train_report(opt.root)
    if all((opt.root/x/'config.json').is_file() for x in ('mujoco','isaac')):
        summarize(opt.root)
