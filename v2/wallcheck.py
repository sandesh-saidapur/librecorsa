"""Ground height at and in front of each wall against the road beside it: finds walls standing on (or buried in) a mound"""
import sys, pickle
import numpy as np
import ground as G
TR = G.TR
sys.modules['__main__'].Height = G.Height
H = pickle.load(open(f'{G.ROOT}/export/v2/ground.pkl', 'rb'))['H']; W = G.barrier_lines()
for sg, w in ((1, W[0]), (-1, W[1])):
    w = np.asarray(w); s, o, d, z, bk, h = G.lap(w); s1 = TR['s1'][s.astype(int) % G.N]; r = np.sign(o); hw = H(w) - z; i = s.astype(int) % G.N; mid = np.array([(H(G.P[i] + G.R[i] * (r * (h + d * f))[:, None]) - z) for f in (.3, .6, .85)]).max(0)
    bump = mid - np.maximum(hw, 0); print('RL'[sg < 0], 'wall ground above road: p5 %.2f p50 %.2f p95 %.2f; hump in front max %.2f' % (*np.percentile(hw, (5, 50, 95)), bump.max()))
    for q in range(0, 6200, 50):
        m = (s1 >= q) & (s1 < q + 50)
        if m.any() and (np.abs(hw[m]).max() > 1.0 or bump[m].max() > .25): print(f'  s {q}: wall {d[m].mean():.1f} m out, ground {hw[m].min():+.2f}..{hw[m].max():+.2f}, hump {bump[m].max():.2f}')
