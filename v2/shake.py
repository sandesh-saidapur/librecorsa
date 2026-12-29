"""How bumpy the lap is to drive: the vertical acceleration (g) the ground gives each wheel at a quick car's speed, on the
middle of the road and 2.5 m either side, and along the saved racing line. Bumps are the quick part (waves under about 80 m)"""
import json, os, pickle, sys
import numpy as np
from scipy.ndimage import gaussian_filter1d
import ground as G
from geo import lap_speed, ROOT
sys.modules['__main__'].Height = G.Height
H = pickle.load(open(f'{ROOT}/export/v2/ground.pkl', 'rb'))['H']; v = lap_speed(G.TR['k']); ro = np.array(json.load(open(f'{ROOT}/lines/gt3.json'))); ro = np.interp(np.arange(G.N), np.linspace(0, G.N, len(ro), endpoint=False), ro, period=G.N)
i0 = G.TREE.query(G.START_XY)[1]; ro = np.roll(ro, i0)
for name, o in (('2.5 m left', -2.5), ('middle', 0.0), ('2.5 m right', 2.5), ('racing line, left wheels', ro - .8), ('racing line, right wheels', ro + .8)):
    z = H(G.P + G.R * np.broadcast_to(np.clip(o, -G.HW + .1, G.HW - .1), G.N)[:, None]); a = (np.roll(z, -1) - 2 * z + np.roll(z, 1)) * v ** 2 / 9.81; q = a - gaussian_filter1d(a, 16, mode='wrap')
    print(f'{name:26s} all: p99 {np.percentile(abs(a), 99):.2f} max {abs(a).max():.2f} g at {abs(a).argmax()} m   bumps: rms {q.std():.3f} p99 {np.percentile(abs(q), 99):.3f} max {abs(q).max():.2f} g at {abs(q).argmax()} m')
