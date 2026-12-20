import csv
import numpy as np
from closed_loop import B, CENTER, CHAIN, H, face


def write(folder, name, rows):
    with (folder / (name+'.csv')).open('w', newline='') as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        for row in rows:
            out.writerow({k:round(float(v), 9) if isinstance(v, (float, np.floating)) else v
                          for k, v in row.items()})


def impacts(path):
    """Group native impulses less than 5 ms apart. Detect a completed rebound by
    incoming/outgoing vertical velocity, not by how many colliders fired."""
    p, v, q = path[:, :3], path[:, 3:6], path[:, 6:]
    vz = v[:, 2]
    free_residual = np.diff(vz)+H*(9.81+B.BALL_LINEAR_DAMPING*vz[:-1])
    contact = np.flatnonzero(free_residual > .005)
    if not contact.size:
        return []
    first = contact[np.r_[True, np.diff(contact) > 10]]
    last = contact[np.r_[np.diff(contact) > 10, True]]+1
    peaks = np.flatnonzero((vz[:-1] > 0) & (vz[1:] <= 0)) + 1
    centers, normals = face(q[first])
    rows = []
    for j, (i, end, c, n) in enumerate(zip(first, last, centers, normals)):
        rel = p[i]-c
        gap = rel@n - B.BALL_RADIUS
        radial = rel - (rel@n)*n
        r = np.linalg.norm(radial)
        if i == 0 or abs(gap) > .005 or r > .075 + .0001:
            continue
        # A material point on the moving playing face. Evaluate its 3D
        # velocity immediately before the first impulse, including rotation.
        pose = CHAIN.fk(q[i])
        prev = CHAIN.fk(q[i-1])
        point = pose[:3,:3].T@radial
        vc = (c+radial-prev[:3,3]-prev[:3,:3]@point)/H
        vn = vc@n
        incoming = v[i]@n - vn
        post_c, post_n = face(q[end])
        before = CHAIN.fk(q[end-1])
        out_vn = ((post_c-before[:3,3])@post_n - (p[end]-post_c)@(post_n-before[:3,2]))/H
        outgoing = v[end]@post_n-out_vn
        hit = vz[i] < -.3 and vz[end] > .3 and incoming < 0.
        strong = hit and vz[end] > B.HIT_MIN_UP_SPEED
        top = None
        k = np.searchsorted(peaks, end)
        if (hit and k < len(peaks) and (j+1 == len(first) or peaks[k] < first[j+1])):
            top = peaks[k]
        apex = rise = None
        if top is not None:
            ctop = CHAIN.fk(q[top])[:3,3]
            apex = 100*(p[top, 2]-ctop[2]-B.BALL_RADIUS)
            rise = 100*(p[top, 2]-p[i, 2])
        row = dict(t_s=i*H, step=int(i), last_step=int(end), hit_ok=int(hit), strong=int(strong),
                   apex_cm=apex, rise_cm=rise, apex_s=None if top is None else top*H,
                   radius_mm=r*1000, dx_mm=radial[0]*1000, dy_mm=radial[1]*1000,
                   home_dx_mm=(p[i,0]-CENTER[0])*1000, home_dy_mm=(p[i,1]-CENTER[1])*1000,
                   gap_mm=gap*1000, vn_m_s=vn, contact_speed_m_s=np.linalg.norm(vc),
                   relative_in=incoming, relative_out=outgoing,
                   measured_e=-outgoing/incoming if incoming < -.3 and end<len(path)-1 else None,
                   gap_per_step=gap/(-incoming*H) if incoming < -.3 else None)
        for prefix, data in (('ball', p[i]), ('center', c), ('normal', n), ('contact_v', vc),
                             ('vin', v[i]), ('vout', v[end])):
            row.update({prefix+'_'+ax:x for ax, x in zip('xyz', data)})
        rows.append(row)
    return rows


def longest(rows, key):
    best = current = 0
    for r in rows:
        current = current+1 if r[key] else 0
        best = max(current, best)
    return best


def stats(a):
    if len(a) == 0:
        return None
    return float(np.mean(a))
