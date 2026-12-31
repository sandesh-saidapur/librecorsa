"""Camera poses for the game: where the real onboard's camera was at each video time (roof height, looking down the road),
or named views. poses.py onboard t1 t2 ... | poses.py xyz name x y h tx ty th"""
import json, sys
import numpy as np
import ground as G
from geo import *
off = np.array(json.load(open(f'{__import__("os").path.expanduser("~")}/Documents/librecorsa/public/tracks/bathurst/track_data.json'))['metadata']['modelOffset'])
V = json.load(open(f'{ROOT}/refs/real/speed.json')); tt, ss = np.array(V['t']), np.array(V['s']); gl = lambda p, z: (np.array([p[0], z, -p[1]]) + off).tolist(); out = []
if sys.argv[1] == 'onboard':
    for t in map(float, sys.argv[2:]):
        s = np.interp(t, tt, ss) * .9952 - 280; i = G.s2(s % N1); j = (i + 22) % G.N; out.append({'name': f'g{t:g}', 'p': gl(G.P[i], G.Z[i] + 1.32), 't': gl(G.P[j], G.Z[j] + 1.0)})
else:
    a = sys.argv[2:]
    for k in range(0, len(a), 7): n, x, y, h, x2, y2, h2 = a[k], *map(float, a[k + 1:k + 7]); z = lambda x, y: G.Z[G.TREE.query([x, y])[1]]; out.append({'name': n, 'p': gl((x, y), z(x, y) + h), 't': gl((x2, y2), z(x, y) + h2)})
json.dump(out, open(f'{ROOT}/refs/game/poses.json', 'w')); print(len(out), out[0])
