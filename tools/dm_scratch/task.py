"""Continuous episodes for paired B601-DM PPO. All quantities SI."""
import numpy as np

from arena import COR, HI, LO, cl, spec
from camera import Camera

STEP = cl.DT*cl.DEC
LIMIT = np.array(spec.EFFORT_LIMIT)
TIMEOUT = round(12./STEP)
ALPHA = cl.DT/(cl.DT+1/(2*np.pi*40.))


def dot(a,b):
    return np.einsum('ij,ij->i',a,b)


def curriculum(update, total):
    # New launches only. A rollout boundary never resets a live episode.
    p = (update-1)/total
    if p < .25: return 1
    if p < .50: return 2
    if p < .75: return 3
    return 4


class Bounce:
    def __init__(self, arm, seed, height, stage=1, evaluating=False):
        self.arm, self.seed, self.height = arm, seed, height
        self.n = n = arm.shape[0]
        self.eval = evaluating
        self.cam = Camera(n,seed+13)
        s = arm.setup
        self.offset, self.kp, self.kd = (s[k] for k in ('offset','kp','kd'))
        self.ep = np.zeros(n,dtype=np.int64)
        self.active = np.zeros(n,dtype=bool)
        self.epoch = np.zeros(n,dtype=int)
        self.age = np.zeros(n,dtype=int)
        self.elapsed = np.zeros(n,dtype=int)
        self.gate = np.zeros(n,dtype=int)
        self.use_camera = np.zeros(n,dtype=bool)
        self.cor = np.zeros(n)
        self.since = np.zeros(n,dtype=int)
        self.flying = np.zeros(n,dtype=bool)
        self.got_hit = np.zeros(n,dtype=bool)
        self.peak = np.zeros((n,6))
        self.over = np.zeros((n,6))
        self.hits = np.zeros(n,dtype=int)
        self.strong = np.zeros(n,dtype=int)
        self.start_v = np.zeros(n)
        self.first_ms = np.zeros(n)
        self.launch_delay = np.zeros(n)
        self.top_sum, self.top_sq, self.tops = np.zeros((3,n))
        self.qmin, self.qmax = np.zeros((2,n,6))
        self.q, self.v, self.link, self.dq, self.sent, self.ema, self.ball, self.estimate = np.zeros((8,n,6))
        self.center, self.normal = np.zeros((2,n,3))
        self.prev = np.zeros((n,6),dtype=np.float32)
        self.reset(np.arange(n),stage)

    def reset(self, ids, stage):
        if not len(ids): return
        self.ep[ids] += 1
        self.epoch[ids] = stage
        # Per-lane counter-based random draws, independent of neighboring resets.
        pair = ids % (self.n//2)
        key = (np.uint64(self.seed) + pair.astype(np.uint64)*np.uint64(0x94d049bb133111eb)
               + self.ep[ids].astype(np.uint64)*np.uint64(0x632be59bd9b4e019))
        def draw():
            key[:] += np.uint64(0x9e3779b97f4a7c15)
            z = (key ^ (key >> 30))*np.uint64(0xbf58476d1ce4e5b9)
            z = (z ^ (z >> 27))*np.uint64(0x94d049bb133111eb)
            return ((z ^ (z >> 31)) >> 11)*2.**-53
        u = np.array([draw() for _ in range(10)])
        wide = (stage>=2)
        # Release relative to the same measured rest pose as the previous trials.
        xy = (.03 if wide else .009)*(2*u[:2].T-1)
        z = (.15+.15*u[2] if wide else .195+.045*u[2])
        pos = self.arm.setup['reference']+np.column_stack((xy,z+cl.B.BALL_RADIUS))
        vel = np.zeros_like(pos)
        if wide and not self.eval:
            vel[:,:2] = .09*(2*u[3:5].T-1)
        self.gate[ids] = np.floor(3+5*u[5]).astype(int) if wide else 3
        self.use_camera[ids] = (stage==4) | ((stage==3) & (u[6]<.65))
        self.cam.reset(ids,self.ep[ids])
        mix = .5*u[7] if stage>=2 and not self.eval else u[7]*0
        self.cor[ids] = .685+.13*u[8] if stage>=2 and not self.eval else COR
        q,v,l,_ = self.arm.reset_lanes(ids,pos,vel,mix)
        self.center[ids],self.normal[ids] = cl.face(l)
        self.q[ids],self.v[ids],self.link[ids] = q,v,l
        self.qmin[ids],self.qmax[ids] = q,q
        self.sent[ids] = cl.HOME
        self.ema[ids] = np.clip(q,LO,HI)
        self.ball[ids] = np.column_stack((pos,vel))
        for a in (self.age,self.elapsed,self.hits,self.strong,self.start_v,self.first_ms,
                  self.top_sum,self.top_sq,self.tops,self.estimate,self.prev,self.dq,self.peak,self.over):
            a[ids] = 0
        self.since[ids] = 9999
        self.active[ids] = self.flying[ids] = self.got_hit[ids] = False

    def obs(self):
        return np.column_stack((self.q-cl.HOME,self.dq,self.estimate,self.prev)).astype(np.float32)

    def step(self,raw,stage):
        valid = self.active.copy()
        previous_action = self.prev.copy()
        self.age += 1
        self.elapsed += valid
        goal = LO + .5*(np.clip(raw.astype(float),-1.,1.)+1.)*(HI-LO)
        self.ema[valid] = np.clip(cl.B.EMA_ALPHA*goal+(1-cl.B.EMA_ALPHA)*self.ema,LO,HI)[valid]
        target = np.clip(self.ema-self.offset,*spec.URDF_JOINT_LIMITS.T)+self.offset
        target[~valid] = cl.HOME
        reward = np.zeros(self.n)
        observed = self.use_camera.any()
        weak = np.zeros(self.n,dtype=bool)
        for k in range(cl.DEC):
            delta = cl.B.MAX_TARGET_RATE*cl.DT
            self.sent += np.clip(target-self.sent,-delta,delta)
            demand = np.abs(self.kp*(self.sent-self.q)-self.kd*self.v)
            self.peak = np.maximum(self.peak,demand*valid[:,None])
            self.over += cl.DT*((demand>LIMIT)&valid[:,None])
            r = demand/LIMIT
            # Measure before clipping, retain physical saturation in TwoMass.
            reward -= .16*np.sum(np.maximum(r-.8,0.)**2+3*np.maximum(r-1.,0.)**2,axis=1)/cl.DEC
            q,v,link,_,ball = self.arm.tick(self.sent)
            self.dq += ALPHA*((q-self.q)/cl.DT-self.dq)
            self.q,self.v,self.link = q,v,link
            center,normal = cl.face(link)
            rel = ball[:,:3]-center
            h = dot(rel,normal)
            r2 = np.maximum(0.,dot(rel,rel)-h*h)
            cv = (center-self.center)/cl.DT
            vn = dot(ball[:,3:]-cv,normal) + dot(rel,(normal-self.normal)/cl.DT)
            self.since += 1
            contact = ((self.since>10)&(self.ball[:,5]<-.3)&(ball[:,5]>.3)&
                       (r2<.075**2)&(h>.012)&(h<.055)&(vn>0.))
            # Native Isaac contact at 0.75, plus small training-only scatter
            # in relative normal velocity. Leave native weak rebounds in place.
            ids = np.flatnonzero(contact & (self.cor!=COR))
            if len(ids):
                ball[ids,3:] += (vn[ids]*(self.cor[ids]/COR-1))[:,None]*normal[ids]
                self.arm.rebound_spread(ids,ball[ids,3:])
            weak |= valid & (self.ball[:,5]<-1.4) & (np.abs(ball[:,5])<.30) & (h<.04) & (r2<.075**2)
            hit = contact & valid
            self.since[contact] = 0
            first = hit & ~self.got_hit
            self.first_ms[first] = (self.elapsed[first]-1)*20+(k+1)*5
            self.got_hit |= hit
            self.hits += hit
            strong = hit & (ball[:,5]>1.4)
            self.strong += strong
            self.flying |= hit
            reward += strong*(.50+.25*np.exp(-r2/.04**2))
            apex = self.flying & (self.ball[:,5]>0.) & (ball[:,5]<=0.) & valid
            self.flying[apex] = False
            top = rel[:,2]-cl.B.BALL_RADIUS
            self.top_sum += apex*top
            self.top_sq += apex*top**2
            self.tops += apex
            reward += apex*np.exp(-((top-self.height)/.065)**2)
            if observed:
                enc,axis = cl.face(q)
                est,ready,fresh = self.cam.step(ball,enc,axis,self.use_camera,center,normal)
            self.center,self.normal,self.ball = center,normal,ball
            self.qmin = np.minimum(self.qmin,q)
            self.qmax = np.maximum(self.qmax,q)
        self.estimate[:] = self.ball
        admit = self.age>=self.gate
        stale = np.zeros(self.n,dtype=bool)
        if observed:
            c = self.use_camera
            self.estimate[c] = est[c]
            admit[c] = ready[c]&fresh[c]
            stale = c & ~fresh
        start = ~valid & admit
        self.start_v[start] = self.estimate[start,5]
        self.launch_delay[start] = self.age[start]*STEP
        self.ema[start] = np.clip(self.q[start],LO,HI)
        self.prev[valid] = raw[valid]
        self.active |= start
        radial = np.sum((self.ball[:,:2]-cl.CENTER[:2])**2,axis=1)
        miss = ((rel[:,2]<-.05) | (radial>.25**2) | stale |
                ((self.elapsed>45)&(self.since>180)))
        fail = valid & miss
        timeout = valid & ~fail & (self.elapsed>=TIMEOUT)
        no_start = ~valid & ~start & ((self.age>=50)|(rel[:,2]<-.05)|(radial>.25**2))
        done = fail | timeout
        # No points for holding a stationary ball or a reset. Height reward
        # is earned only at a real post-impact apex, not the initial drop.
        reward += (.018+.025*np.exp(-r2/.06**2))*(np.abs(self.ball[:,5])>.1)
        reward -= .015*np.mean((raw-previous_action)**2,axis=1)
        reward -= .02*np.mean(((self.q-cl.HOME)/(HI-LO))**2,axis=1)
        reward -= 2.*fail
        reward[~valid] = 0.
        final = self.obs()
        ids = np.flatnonzero(done|no_start)
        stats = []
        for i in ids:
            n = self.tops[i]
            mean = self.top_sum[i]/max(n,1)
            sd = np.sqrt(max(0.,self.top_sq[i]/max(n,1)-mean**2))
            stats.append(dict(lane=int(i),episode=int(self.ep[i]),stage=int(self.epoch[i]),
                              camera=bool(self.use_camera[i]),trigger=bool(valid[i]),
                              delay_ms=round(self.launch_delay[i]*1000,2) if valid[i] else None,
                              vz=self.start_v[i],first_ms=self.first_ms[i],hits=int(self.hits[i]),
                              strong=int(self.strong[i]),seconds=self.elapsed[i]*STEP,
                              success=bool(timeout[i] and self.hits[i]>=20),
                              apex_cm=100*mean if n else None,sd_cm=100*sd if n>1 else None,
                              peak=self.peak[i].tolist(),over_ms=(1000*self.over[i]).tolist(),
                              rom_deg=np.rad2deg(self.qmax[i]-self.qmin[i]).tolist()))
        self.reset(ids,stage)
        return reward.astype(np.float32),done,valid,timeout,final,stats,weak
