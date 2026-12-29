"""Pit data beside pitLane.centerline, worked out from the painted lines: the 40 km/h zone runs from the line across the
pit entry road to the one at the exit; track limits rest while the lane is off the road."""
import json, os
import numpy as np
import ground as G
from geo import *
p = os.environ.get('LC', os.path.expanduser('~/Documents/librecorsa')) + '/public/tracks/bathurst/track_data.json'; d = json.load(open(p)); off = np.array(d['metadata']['modelOffset']); L = np.array(d['pitLane']['centerline'], float) - off; xy = np.c_[L[:, 0], -L[:, 2]]; m = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
at = lambda x: float(np.interp(-x, -xy[(xy[:, 1] > 912) & (xy[:, 0] < 400)][:, 0], m[(xy[:, 1] > 912) & (xy[:, 0] < 400)])); a, b = at(369.7), at(26.4); dd = G.lap(xy)[2]; outm = m[dd > 0.0]
pl = d['pitLane']; pl.update(v=2, leaveM=round(float(outm[0]), 1), rejoinM=round(float(outm[-1]), 1), limitStartM=round(a), limitEndM=round(b), limitKmh=40)
bx = np.array(pl['boxes'])[:, :3] - off; bm = np.array([m[np.argmin(np.linalg.norm(xy - [q[0], -q[2]], axis=1))] for q in bx]); json.dump(d, open(p, 'w'), ensure_ascii=False, separators=(',', ':'))
print('lane %.0f m' % m[-1], {k: v for k, v in pl.items() if k not in ('centerline', 'boxes')}, 'boxes from %.0f to %.0f m along, zone %.0f m (official 354)' % (bm.min(), bm.max(), b - a), 'line gap start/end %.1f %.1f' % (dd[0], dd[-1]))
