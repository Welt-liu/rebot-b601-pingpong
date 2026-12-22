"""CPU training camera and A estimator, one lane per Isaac Lab scene.

The compiled filter ports BallEKF with the current DM defaults (including
overlap, stereo ray covariance, three-reject reset, rolling, and midpoint
interpolation of encoder velocities). test_camera compares against the
deployment implementation. Only the simulated detector sees link truth.

Samples become available on completion of 5 ms ticks. Between snapshots use
linear interpolation to the shutter time and filter geometry at exposure.
No actuator, camera device or live UDP interface is involved.
"""
import hashlib
from pathlib import Path

import numpy as np
from numba import njit

PROFILE = Path(__file__).resolve().with_name('profile.npz')
if hashlib.sha256(PROFILE.read_bytes()).hexdigest() != '11c588599e9592c635cdc316a0bedb66dae4b1dd86534a1f012380d30cd54347':
    raise ValueError('Frozen vision distribution changed')
HOME = np.array([.40321553525532466, .0000026054156523010276, .35190183063687])
DT, DEC = .005, 4
FRAME = DT * DEC


@njit(cache=True)
def _pose(history, frame, t, out):
    """Bouncer._interpolate on a ring of the last 40 policy poses."""
    first = max(0, frame - 39)
    if t <= first * FRAME or t >= frame * FRAME:
        k = first if t <= first * FRAME else frame
        for j in range(9):
            out[j] = history[k % 40, j]
        return
    k = min(frame, max(first + 1, int(np.ceil(t / FRAME))))
    w = (t - (k - 1) * FRAME) / FRAME
    for j in range(6):
        out[j] = (1-w)*history[(k-1) % 40, j] + w*history[k % 40, j]
    d = np.sqrt(out[3]**2 + out[4]**2 + out[5]**2)
    a = k if w > .5 else k - 1
    u = (t - (a-.5)*FRAME) / FRAME
    for j in range(3):
        out[j+3] /= d
        if first < a < frame:
            v = history[a % 40, j+6]
            out[j+6] = v + u * (history[(a+1) % 40, j+6] - v)
        else:
            out[j+6] = history[k % 40, j+6]


@njit(cache=True)
def _predict(x, P, start, end, history, frame, rolling, impact, update_cov):
    count = max(1, int(np.ceil((end-start)/.002 - 1e-6)))
    dt = (end-start) / count
    pad = np.empty(9)
    for step in range(1, count+1):
        t = start + step*dt
        _pose(history, frame, t, pad)
        if rolling:
            vn = 0.
            for j in range(3):
                vn += (x[3+j] - pad[6+j])*pad[3+j]
            h = -.02
            for j in range(3):
                g = -9.59 if j == 2 else 0.
                x[3+j] += -vn*pad[3+j] + .6*(g + 9.59*pad[5]*pad[3+j])*dt
                x[j] += x[3+j]*dt
                h += (x[j]-pad[j])*pad[3+j]
            for j in range(3):
                x[j] -= h * pad[3+j]
        else:
            k = -.14 * np.sqrt(x[3]**2 + x[4]**2 + x[5]**2)
            for j in range(3):
                accel = k*x[3+j] - (9.59 if j==2 else 0.)
                x[j] += x[3+j]*dt + .5*accel*dt*dt
                x[3+j] += accel*dt

        if update_cov:
            # F @ P @ F.T + Q, using the position-velocity block structure.
            q = (1. if rolling else 16.) * dt**2
            for i in range(3):
                for j in range(3):
                    vv = P[i+3,j+3]
                    P[i,j] += dt*(P[i+3,j] + P[i,j+3] + dt*vv)
                    P[i,j+3] += dt*vv
                    P[i+3,j] += dt*vv
                P[i,i] += q * .25 * dt**2
                P[i,i+3] += q * .5 * dt
                P[i+3,i] += q * .5 * dt
                P[i+3,i+3] += q

        if not rolling:
            gap, vn, r2 = 0., 0., 0.
            for j in range(3):
                r = x[j]-pad[j]
                gap += r*pad[3+j]
                r2 += r*r
                vn += (x[j+3]-pad[j+6])*pad[3+j]
            h = gap-.02
            if -.04 <= h < 0 and vn < 0 and r2-gap*gap < .095**2:
                impact = t
                rolling = -.82*vn < .15
                for j in range(3):
                    x[j] -= h*pad[j+3]
                    x[j+3] -= (1. if rolling else 1.82)*vn*pad[j+3]
                    if update_cov:
                        P[j,j] += .003**2
                        P[j+3,j+3] += .8**2
    return rolling, impact


@njit(cache=True)
def _correct(x, P, z, R, relaxed):
    # Inverse of the positive definite 3x3 innovation covariance.
    S = P[:3,:3] + R
    inv = np.empty((3,3))
    for i in range(3):
        a,b = (i+1)%3,(i+2)%3
        for j in range(3):
            c,d = (j+1)%3,(j+2)%3
            inv[j,i] = S[a,c]*S[b,d] - S[b,c]*S[a,d]
    det = S[0,0]*inv[0,0] + S[0,1]*inv[1,0] + S[0,2]*inv[2,0]
    y = z - x[:3]
    m2 = 0.
    for i in range(3):
        for j in range(3):
            inv[i,j] /= det
            m2 += y[i]*inv[i,j]*y[j]
    if m2 > (400. if relaxed else 16.):
        return False
    top = P[:3,:].copy()
    for i in range(6):
        k0 = P[i,0]*inv[0,0] + P[i,1]*inv[1,0] + P[i,2]*inv[2,0]
        k1 = P[i,0]*inv[0,1] + P[i,1]*inv[1,1] + P[i,2]*inv[2,1]
        k2 = P[i,0]*inv[0,2] + P[i,1]*inv[1,2] + P[i,2]*inv[2,2]
        x[i] += k0*y[0] + k1*y[1] + k2*y[2]
        for j in range(6):
            P[i,j] -= k0*top[0,j] + k1*top[1,j] + k2*top[2,j]
    return True


# Filter metadata per lane.
TIME, LAST, ON, IMPACT, REJECT, LOW, N_ACCEPT, N_REJECT, N_RESET = range(9)


@njit(cache=True)
def _update(x, P, info, t, z, eye, history, frame):
    R = np.empty((3,3))
    ray = z-eye
    length = np.sqrt(ray[0]**2+ray[1]**2+ray[2]**2)
    for j in range(3):
        ray[j] = round(ray[j]/length, 4)
    for i in range(3):
        for j in range(3):
            R[i,j] = ray[i]*ray[j]*.020**2 + (.004**2 if i == j else 0.)
    reset = t-info[TIME] > 1.
    if not reset:
        on, imp = _predict(x, P, info[TIME], t, history, frame,
                           info[ON] > 0, info[IMPACT], True)
        info[TIME],info[ON],info[IMPACT] = t,on,imp
        if not _correct(x, P, z, R, t-imp <= .1):
            info[REJECT] += 1
            reset = t-info[LAST] > .15 or info[REJECT] >= 3
            if not reset:
                info[N_REJECT] += 1
                return False
        elif on:
            pad = np.empty(9)
            _pose(history, frame, t, pad)
            if ((z[0]-pad[0])*pad[3]+(z[1]-pad[1])*pad[4]+(z[2]-pad[2])*pad[5]) > .028:
                info[ON] = 0.
    if reset:
        x[:3], x[3:] = z, 0.
        P[:] = 0.
        P[:3,:3] = R
        for j in range(3):
            P[3+j,3+j] = 4.
        info[ON] = 0.
        info[N_RESET] += 1
    info[TIME], info[LAST], info[REJECT] = t,t,0.
    info[N_ACCEPT] += 1
    return True


@njit(cache=True)
def _poll(x, P, info, now, frame, history, packets, eye, recent, out, ready):
    for age in range(7,-1,-1):
        row = packets[(frame*DEC-age) % 8]
        t = row[0]
        if t <= info[LAST] or row[1] > now or t < 0.:
            continue
        row[0] = -1.
        if _update(x, P, info, t, row[2:5], eye, history, frame):
            recent[0],recent[1],recent[2],recent[3] = recent[1],recent[2],recent[3],now
    if now-info[TIME] > 1.:
        out[:] = 0.
        return ready, False
    out[:] = x
    _predict(out, P, info[TIME], now, history, frame, info[ON]>0, info[IMPACT], False)
    if not ready and now-recent[0] < .25 and now-info[LAST] < .1:
        pose = history[frame%40]
        over = (out[0]-pose[0])**2 + (out[1]-pose[1])**2 < .06**2
        h = out[2]-pose[2]
        falling = over and .02 < h < .6 and out[5] < -.4
        low = over and -.005 < h < .05
        low = low and ((out[3]-pose[6])**2+(out[4]-pose[7])**2+(out[5]-pose[8])**2 < .3**2)
        if not low:
            info[LOW] = -1.
        elif info[LOW] < 0.:
            info[LOW] = now
        ready = falling or (info[LOW] >= 0. and now-info[LOW] > .25)
    return ready, now-info[LAST] <= .30


@njit(cache=True)
def _draw(keys, i):
    # SplitMix64 counter per lane, independent of resets or lengths in other lanes.
    keys[i] += np.uint64(0x9e3779b97f4a7c15)
    x = keys[i]
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
    return x ^ (x >> np.uint64(31))


@njit(cache=True)
def _step(enabled, ball, center, normal, links, axes, tick, previous, shutter,
          keys, band_keys, period, noise, delay, bands, band, eye, packets, history, recent, x,
          P, info, ready, fresh, out, last_vz):
    for i in range(len(enabled)):
        if not enabled[i]:
            continue
        tick[i] += 1
        k = tick[i]
        now = k*DT
        prev = previous[i]
        if k==1:
            prev[:6] = ball[i]
            prev[6:9],prev[9:12] = center[i],normal[i]
            prev[12:15],prev[15:18] = links[i],axes[i]
            history[i,0,:6] = prev[6:12]
            history[i,0,6:] = 0.
        m = packets[i,k%8]
        m[0] = -1.
        if shutter[i] <= now:
            stamp = shutter[i]
            shutter[i] += period
            # Interpolate only after the sample interval has finished.
            w = (now-stamp)/DT
            p = (1-w)*ball[i,:3] + w*prev[:3]
            vz = (1-w)*ball[i,5] + w*prev[5]
            if last_vz[i] > 0. and vz <= 0.:
                band[i] = bands[_draw(band_keys,i) % len(bands)]
            last_vz[i] = vz
            blind = band[i,int(vz>0.)]
            err = noise[_draw(keys,i) % len(noise)]
            lag = delay[_draw(keys,i) % len(delay)]
            z = np.round(p + err,5)
            gap, h, r2 = -.020, 0., 0.
            for j in range(3):
                gap += (p[j] - ((1-w)*links[i,j]+w*prev[12+j]))*((1-w)*axes[i,j]+w*prev[15+j])
                r = z[j] - ((1-w)*center[i,j]+w*prev[6+j])
                h += r*((1-w)*normal[i,j]+w*prev[9+j])
                r2 += r*r
            radial2 = r2-h*h
            if (not (blind>0. and gap<blind) and abs(z[0]-HOME[0])<.2 and abs(z[1]-HOME[1])<.2
                    and -.05<z[2]-HOME[2]<.7 and h>=-.1 and radial2<=.35**2
                    and (h>=.05 or radial2<=.085**2)):
                m[0],m[1],m[2:] = stamp,stamp+lag,z
        prev[:6], prev[6:9], prev[9:12] = ball[i], center[i], normal[i]
        prev[12:15], prev[15:18] = links[i], axes[i]
        if k % DEC == 0:
            f = k//DEC
            pose = history[i,f%40]
            pose[:3],pose[3:6] = center[i],normal[i]
            pose[6:] = (center[i]-history[i,(f-1)%40,:3])/FRAME
            ready[i], fresh[i] = _poll(x[i], P[i], info[i], now, f, history[i], packets[i],
                                       eye, recent[i], out[i], ready[i])


class Camera:
    """Batched 90 Hz detector with empirical errors and a 50 Hz encoder EKF.

    The lead-in visibility lag is a curriculum randomization chosen to span
    observed late takeovers, not a measurement of camera transport latency.
    A paired lane has the same stream for a given episode id.
    """
    def __init__(self, n, seed, visibility_s=.1):
        self.n = n
        self.seed = np.uint64(seed)
        self.visibility_s = visibility_s
        with np.load(PROFILE) as d:
            self.period = float(d['period'])
            self.eye = d['eye']
            self.noise = d['err']
            self.delays = d['delay']
            self.bands = d['bands']
        self.keys = np.zeros(n, dtype=np.uint64)
        # Apex counts may differ between policies. Keep frame noise and
        # transport delays paired even when their flights diverge.
        self.band_keys = np.zeros(n, dtype=np.uint64)
        self.tick = np.zeros(n, dtype=np.int64)
        self.shutter = np.zeros(n)
        self.previous = np.zeros((n,18))
        self.last_vz = np.zeros(n)
        self.band = np.zeros((n,2))
        self.packets = np.zeros((n,8,5))
        self.history = np.zeros((n,40,9))
        self.recent = np.zeros((n,4))
        self.x = np.zeros((n,6))
        self.P = np.zeros((n,6,6))
        self.info = np.zeros((n,9))
        self.estimate = np.zeros((n,6))
        self.ready = np.zeros(n, dtype=bool)
        self.fresh = np.zeros(n, dtype=bool)
        self.reset(np.arange(n), np.zeros(n, dtype=int))

    def reset(self, ids, episode_ids):
        ids = np.asarray(ids, dtype=np.int64)
        ep = np.asarray(episode_ids, dtype=np.uint64)
        pair = (ids % max(self.n//2,1)).astype(np.uint64)
        self.keys[ids] = self.seed + ep*np.uint64(0xd1342543de82ef95) + pair*np.uint64(0x632be59bd9b4e019)
        self.band_keys[ids] = self.keys[ids] ^ np.uint64(0x739698b74d41092e)
        self.tick[ids] = 0
        self.last_vz[ids] = 0.
        self.packets[ids,:,0] = -1.
        self.recent[ids] = -1e9
        self.info[ids] = 0.
        self.info[ids, TIME] = self.info[ids,LAST] = self.info[ids,IMPACT] = -1e9
        self.info[ids,LOW] = -1.
        self.ready[ids] = self.fresh[ids] = False
        self.estimate[ids] = 0.
        uniform = []
        for _ in range(3):
            self.keys[ids] += np.uint64(0x9e3779b97f4a7c15)
            x = self.keys[ids]
            x = (x ^ (x >> 30))*np.uint64(0xbf58476d1ce4e5b9)
            x = (x ^ (x >> 27))*np.uint64(0x94d049bb133111eb)
            uniform.append(((x ^ (x >> 31)) >> 11)*(1./2**53))
        self.shutter[ids] = uniform[0]*self.period + uniform[1]*self.visibility_s
        self.band[ids] = self.bands[(uniform[2]*len(self.bands)).astype(int)]

    def step(self, ball, center, normal, enabled, link_center=None, link_normal=None):
        """Inputs at the end of each 5 ms tick. Returned arrays are borrowed."""
        _step(np.asarray(enabled, dtype=bool), np.asarray(ball, dtype=float),
              np.asarray(center, dtype=float), np.asarray(normal, dtype=float),
              np.asarray(center if link_center is None else link_center,dtype=float),
              np.asarray(normal if link_normal is None else link_normal,dtype=float),
              self.tick, self.previous, self.shutter, self.keys, self.band_keys, self.period,
              self.noise, self.delays, self.bands, self.band, self.eye,
              self.packets, self.history, self.recent, self.x, self.P, self.info,
              self.ready, self.fresh, self.estimate, self.last_vz)
        return self.estimate, self.ready, self.fresh
