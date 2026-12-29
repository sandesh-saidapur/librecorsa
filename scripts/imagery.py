"""Measure road edges along the lap from NSW aerial imagery (measurement only: no image is shipped).

For every 2 m along export/centreline.json, sample the imagery across the road and find the run of asphalt
and painted line that holds the centreline. Writes export/edges.json with the left and right edge offsets
(m, left of the driving direction positive) and a QA contact sheet in reports/.
"""
import json, math, os, subprocess, sys
import numpy as np
from PIL import Image
from scipy.ndimage import median_filter, gaussian_filter1d

ROOT = __file__.rsplit('/scripts/', 1)[0]
sys.path.insert(0, f'{ROOT}/scripts')
import centreline as c

TILE_M, TILE_PX, STEP_TILE = 160.0, 800, 100
URL = 'https://maps.six.nsw.gov.au/arcgis/rest/services/public/NSW_Imagery/MapServer/export'


def tiles(X):
    import nswimg
    out = []
    for s_ in range(0, len(X), STEP_TILE):
        x, y = X[s_]
        x, y = round(x / 10) * 10, round(y / 10) * 10
        img, ext = nswimg.fetch(x - TILE_M / 2, x + TILE_M / 2, y - TILE_M / 2, y + TILE_M / 2, TILE_PX / TILE_M)
        out.append((x, y, img.astype(np.float32), ext))
    return out


def sample(tl, pts):
    """RGB at points (N,2), from the tile whose centre is nearest each point."""
    cx = np.array([t[0] for t in tl]); cy = np.array([t[1] for t in tl])
    out = np.zeros((len(pts), 3), np.float32); ok = np.zeros(len(pts), bool)
    d = np.maximum(np.abs(pts[:, None, 0] - cx[None]), np.abs(pts[:, None, 1] - cy[None]))
    best = np.argmin(d, axis=1)
    for k in np.unique(best):
        m = best == k
        x0, y0, img, (ax0, ax1, ay0, ay1) = tl[k]
        H, W = img.shape[:2]
        px = (pts[m, 0] - ax0) / (ax1 - ax0) * W
        py = (ay1 - pts[m, 1]) / (ay1 - ay0) * H
        inside = (px >= 0) & (px < W - 1) & (py >= 0) & (py < H - 1)
        pxi = np.clip(px.astype(int), 0, W - 1); pyi = np.clip(py.astype(int), 0, H - 1)
        out[m] = img[pyi, pxi]; ok[m] = inside
    return out, ok


def classify(rgb):
    mx = rgb.max(1); mn = rgb.min(1)
    sat = (mx - mn) / np.maximum(mx, 1)
    asphalt = (sat < 0.20) & (mx > 30) & (mx < 150)
    line = (mx > 165) & (sat < 0.22)
    return asphalt | line, asphalt


def main():
    d = json.load(open(f'{ROOT}/export/centreline.json'))
    X = np.c_[d['x'], d['y']]
    n = len(X)
    T = np.roll(X, -2, 0) - np.roll(X, 2, 0); T /= np.linalg.norm(T, axis=1)[:, None]
    N = np.c_[-T[:, 1], T[:, 0]]  # left normal
    tl = tiles(X)
    offs = np.arange(-17, 17.01, 0.2)
    S = np.arange(0, n, 2)
    eL = np.full(len(S), np.nan); eR = np.full(len(S), np.nan)
    for j, s in enumerate(S):
        pts = X[s] + offs[:, None] * N[s]
        rgb, ok = sample(tl, pts)
        road, asph = classify(rgb)
        road &= ok
        # close gaps up to 1.0 m (skid marks, shadows of poles, painted words)
        r = road.copy()
        gap = 0
        idx = np.where(r)[0]
        for a, b in zip(idx[:-1], idx[1:]):
            if 1 < b - a <= 5:
                r[a:b] = True
        c0 = len(offs) // 2
        if not r[c0]:
            near = np.where(r[c0 - 15:c0 + 16])[0]
            if len(near) == 0:
                continue
            c0 = c0 - 15 + near[np.argmin(np.abs(near - 15))]
        a = c0
        while a > 0 and r[a - 1]:
            a -= 1
        b = c0
        while b < len(r) - 1 and r[b + 1]:
            b += 1
        if a == 0 or b == len(r) - 1:
            continue  # ran off the sample: paved area, not a road edge
        eR[j], eL[j] = offs[a], offs[b]
    w = eL - eR
    bad = ~np.isfinite(w) | (w < 6) | (w > 22)
    eL[bad] = np.nan; eR[bad] = np.nan
    good = np.isfinite(eL)

    def fill(v):
        i = np.arange(len(v)); m = np.isfinite(v)
        return np.interp(i, i[m], v[m], period=len(v))

    eLf, eRf = fill(eL), fill(eR)
    eLs = gaussian_filter1d(median_filter(eLf, 9, mode='wrap'), 3, mode='wrap')
    eRs = gaussian_filter1d(median_filter(eRf, 9, mode='wrap'), 3, mode='wrap')
    out = {'s': S.tolist(), 'left': eLs.round(3).tolist(), 'right': eRs.round(3).tolist(),
           'measured': good.tolist(), 'leftRaw': np.nan_to_num(eL, nan=-99).round(2).tolist(),
           'rightRaw': np.nan_to_num(eR, nan=-99).round(2).tolist()}
    json.dump(out, open(f'{ROOT}/export/edges.json', 'w'))
    wid = eLs - eRs; ctr = (eLs + eRs) / 2
    print(f'measured {good.mean()*100:.0f}% of samples; width median {np.median(wid):.1f} m, p5 {np.percentile(wid,5):.1f}, p95 {np.percentile(wid,95):.1f}')
    print(f'centre shift median {np.median(np.abs(ctr)):.2f} m, p95 {np.percentile(np.abs(ctr),95):.2f}, max {np.abs(ctr).max():.2f}')


if __name__ == '__main__':
    main()
