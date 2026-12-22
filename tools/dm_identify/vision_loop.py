import numpy as np
from closed_loop import B, CENTER, CHAIN, SUB

FRAMES = np.dtype([('stamp','f8'),('arrival','f8'),('read','f8'),('truth','f8',3),
                   ('z','f8',3),('gap','f8'),('blind','f8'),('result','U18')])


class Camera:
    def capture(self, tick, balls, links):
        # The current 5 ms interval is complete. Never use a later substep.
        if self.steps[self.i] > (tick+1)*SUB:
            return
        k = self.steps[self.i]-tick*SUB-1
        if k<0:
            raise ValueError('Skipped exposure')
        p, vz = balls[k,:3], balls[k,5]
        T = CHAIN.fk(links[k])
        gap = (p-T[:3,3])@T[:3,2]-B.BALL_RADIUS
        if self.last_vz > 0 >= vz:
            self.flight += 1
        self.last_vz = vz
        blind = self.bands[self.flight, int(vz>0)]
        r = self.frames[self.i]
        r['truth'],r['gap'],r['blind'],r['read'] = p,gap,blind,np.nan
        z = p+self.error[self.i]
        # Same wrist38 workspace as ball_stream. Test the measured 3-D point.
        x,y,h = z-CENTER
        r['z'] = np.nan
        if blind>0 and gap < blind:
            r['result'] = 'near'
        elif abs(x)>=.20 or abs(y)>=.20 or not -.05<h<.70:
            r['result'] = 'volume'
        else:
            r['result'] = 'pending'
            r['z'] = np.round(z,5)
            self.pending.append(self.i)
        self.i += 1

    def messages(self, now):
        while self.pending and self.frames[self.pending[0]]['arrival']<=now:
            self.reading = self.pending.popleft()
            r = self.frames[self.reading]
            r['read'] = now
            ray = r['z']-self.eye
            yield dict(t=r['stamp'],ball_base=r['z'],ray=np.round(ray/np.linalg.norm(ray),4))

    def writerow(self, row):
        # Called by the unmodified estimator's existing raw-log hook.
        self.frames[self.reading]['result'] = row[-1]
