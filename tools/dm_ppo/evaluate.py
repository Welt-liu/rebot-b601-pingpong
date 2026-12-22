import numpy as np
import closed_loop as cl
import closed_score as score


def score_lane(key, trajectory, reason, peak, over, rom, action_rms, drop):
    if not np.isfinite(trajectory).all():
        raise ValueError(f"Invalid trajectory {key}")
    events = score.impacts(trajectory)
    hits = [e for e in events if e["hit_ok"]]
    contacts = [dict(**key, hit=j+1, **e) for j, e in enumerate(hits)]
    heights = [e["apex_cm"] for e in hits if e["apex_cm"] is not None]
    seconds = (len(trajectory)-1)*cl.H
    row = dict(**key, seconds=seconds, hits=len(hits),
               success=int(seconds >= 12 and score.longest(events, "hit_ok") >= 20),
               streak=score.longest(events, "hit_ok"), strong=sum(e["strong"] for e in hits),
               action_rms=action_rms, reason=reason, apex_n=len(heights), apex_cm=score.stats(heights),
               apex_sd_cm=np.std(heights) if len(heights) > 1 else None,
               radius_mm=score.stats([e["radius_mm"] for e in hits]),
               vn_m_s=score.stats([e["vn_m_s"] for e in hits]))
    for name, arr in (("p", peak), ("ms", over), ("rom", rom)):
        row.update({f"{name}{j+1}": x for j, x in enumerate(arr)})
    row.update({"drop_"+a: x for a, x in zip("xyz", drop)})
    return row, contacts
