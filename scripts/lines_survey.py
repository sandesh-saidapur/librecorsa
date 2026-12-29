"""Trace the painted edge lines (the track limits) on the unrolled aerial strips, both sides, every metre.
Writes export/edges_v2.json: offsets (+ right) of the left and right line from the v1 centreline."""
import json, numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d
PPM, HALF, L, N = 10, 24, 200, None
d = json.load(open('export/track_v1.json')); N = len(d['x']); hw = np.array(d['half'])
full = np.concatenate([np.load(f'refs/strip/{s}.npy') for s in range(0, 6200, L)], axis=1)[:, :N * PPM]
W = full.astype(np.float32).min(2); W = uniform_filter1d(W, 5, axis=1)[:, 2::5]            # whiteness, 0.5 m columns
no, ns = W.shape; off = (np.arange(no) + .5) / PPM - HALF; s = (np.arange(ns) + .5) / 2
# where the line leaves the old model's edge: pit exit, pit entry (read off the sheets)
PRI = {-1: [(0, -4.9), (20, -5.9), (50, -5.6), (60, -4.3), (80, -3), (100, -3), (120, -3.3), (150, -3.7), (180, -3.7)],
       1: [(0, 6.8), (20, 5.7), (40, 4.1), (60, 5.7), (80, 6.4), (100, 6), (130, 5.1), (180, 4.2)]}
PRI5 = {-1: [(5425, -3.6), (5445, -3.1), (5500, -1.4), (5530, -1.55), (5560, -2.3), (5575, -3.1), (5600, -4.2), (5640, -4.4)], 1: []}
# places where a wall, tyres or a tree beside the line draws the trace away: readings off the sheets, held to 0.6 m
PIN = {-1: [[(1880, -4.3), (1905, -4), (1925, -3.6), (1937, -4.2)], [(2425, -3.9), (2440, -3), (2460, -1.75), (2480, -1.4), (2500, -2), (2515, -3), (2530, -3.9)],
            [(2950, -3.4), (2965, -3.1), (2980, -3.2), (2995, -2.75), (3005, -3.6), (3015, -4.4)], [(5275, -3.9), (5285, -2.5), (5300, -1.9), (5320, -1.6), (5335, -1.9), (5350, -2.25)],
            [(1085, -3.0), (1095, -2.8), (1120, -3.8), (1140, -3.1), (1160, -2.1), (1180, -2.3), (1200, -3.1), (1220, -3.4)],
            [(1700, -4.4), (1710, -4), (1730, -3.4), (1745, -3.4), (1760, -3.8)],
            [(3020, -4.4), (3035, -3.7), (3050, -2.7), (3060, -3), (3075, -4.3)],
            [(3130, -5), (3140, -3.8), (3150, -2.7), (3165, -3.3), (3180, -4.2)],
            [(3460, -4.2), (3480, -4.7), (3500, -4.9), (3510, -4.6), (3520, -3.9), (3530, -4.6), (3540, -6), (3555, -7.3)],
            [(5100, -5.3), (5110, -4.2), (5120, -3.1), (5130, -2.6), (5140, -3.6), (5150, -6), (5160, -6.9)]],
       1: [[(1955, 3.75), (1965, 3), (1980, 1.75), (2000, 2.5), (2020, 3), (2035, 3.6), (2045, 4.1)], [(2220, 3.9), (2240, 3.1), (2260, 2.9), (2275, 3.25), (2290, 4)], [(2920, 5.2), (2940, 5.5), (2960, 5.5)],
           [(2600, 4.3), (2620, 3.2), (2640, 3.2), (2660, 4.7)], [(5030, 2.8), (5040, 2.4), (5060, 2.1), (5080, 2.3), (5100, 4.4), (5110, 6.2), (5125, 8.5)],
           [(3530, 5.9), (3545, 4), (3560, 1.0), (3580, 0.9), (3600, 2.1), (3620, 4.2)]]}
def trace(sg):
    prior = np.interp(s, np.arange(N), hw) * sg
    for T in (PRI[sg], PRI5[sg]):
        if T:
            a = np.array(T); m = (s >= a[0, 0]) & (s <= a[-1, 0]); prior[m] = np.interp(s[m], a[:, 0], a[:, 1])
    win = np.full(ns, 2.2); m = ((s < 180) | ((s > 5425) & (s < 5640))); win[m] = 0.9
    for T in PIN[sg]:
        a = np.array(T, float); m = (s >= a[0, 0]) & (s <= a[-1, 0]); prior[m] = np.interp(s[m], a[:, 0], a[:, 1]); win[m] = 0.6
    A = W if sg > 0 else W[::-1]; o = off if sg > 0 else -off[::-1]; pr = prior * sg    # now outward = increasing
    inner = np.stack([np.roll(A, k, 0) for k in range(4, 13)]).max(0)
    inner_mean = np.stack([np.roll(A, k, 0) for k in range(4, 12)]).mean(0)
    sc = np.clip(A - inner_mean, 0, 90) - 0.7 * np.clip(inner - inner_mean - 25, 0, 90)
    sc[np.abs(o[:, None] - pr[None]) > win[None]] = -200
    sc -= 6 * np.abs(o[:, None] - pr[None])
    J = 3; cost = np.full((no, ns), -1e9); bk = np.zeros((no, ns), np.int8); cost[:, 0] = sc[:, 0]
    for i in range(1, ns):
        c = np.stack([np.roll(cost[:, i - 1], k) - 14 * abs(k) for k in range(-J, J + 1)]); b = c.argmax(0)
        bk[:, i] = b - J; cost[:, i] = c[b, np.arange(no)] + sc[:, i]
    p = np.zeros(ns, int); p[-1] = cost[:, -1].argmax()
    for i in range(ns - 1, 0, -1): p[i - 1] = p[i] - bk[p[i], i]
    seen = np.clip(A[p, np.arange(ns)] - inner_mean[p, np.arange(ns)], 0, None)
    # sub-pixel, then hold where the paint is hidden (trees): interpolate between seen parts
    v = o[p].astype(float); ok = seen > 22
    v = np.interp(s, s[ok], v[ok]); v = gaussian_filter1d(v, 2.5, mode='wrap')
    return v * sg, ok
Lf, okL = trace(-1); Rf, okR = trace(1)
g = np.arange(N); l = np.interp(g, s, Lf, period=N); r = np.interp(g, s, Rf, period=N)
json.dump({'left': l.round(3).tolist(), 'right': r.round(3).tolist()}, open('export/edges_v2.json', 'w'))
w = r - l; c = (r + l) / 2
print('seen L/R', okL.mean().round(2), okR.mean().round(2), 'width min/med/max', w.min().round(1), np.median(w).round(1), w.max().round(1), 'centre shift p50/p95/max', *np.percentile(np.abs(c), [50, 95, 100]).round(2))
for a in range(0, N, 310): print(a, 'L', l[a].round(2), 'R', r[a].round(2), 'w', w[a].round(2), '| old', (2 * hw[a]).round(2))
# overlay for checking
from PIL import Image
rows = []
for s0 in (1740, 1940, 2220, 2400, 2860, 3120, 3340, 5200):
    im = full[(HALF - 11) * PPM:(HALF + 11) * PPM, s0 * PPM:(s0 + 200) * PPM].copy()
    for x in range(im.shape[1]):
        for q in (l, r):
            y = int((np.interp(s0 + x / PPM, g, q) + 11) * PPM)
            if 0 <= y < im.shape[0] and x % 6 < 3: im[y, x] = (0, 255, 255)
    rows.append(np.array(Image.fromarray(im).resize((1600, 176), Image.LANCZOS)))
Image.fromarray(np.concatenate(rows)).save('refs/lines_check.jpg', quality=88)
