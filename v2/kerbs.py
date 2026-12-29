"""Measure each kerb on the aerial strips: how far it reaches past the white line, metre by metre, and where its red and
white blocks change. Trees hide a few: those get the corner's own median. Writes export/v2/kerbs.json (v1 distances)."""
import json, os
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from geo import *
E = json.load(open(f'{ROOT}/export/edges_v2.json')); LN = {-1: np.array(E['left']), 1: np.array(E['right'])}
_c = {}


def px(s, o):
    """Imagery colour at strip coordinates (arrays)"""
    s = np.asarray(s, float) % N1; out = np.zeros((len(s), 3))
    for b in np.unique((s // 200).astype(int)):
        if b not in _c: _c[b] = np.load(f'{ROOT}/refs/strip/{b*200}.npy').astype(float)
        m = (s // 200).astype(int) == b; a = _c[b]
        i = np.clip(((np.asarray(o)[m] + 24) * 10).astype(int), 0, a.shape[0] - 1); j = np.clip(((s[m] - b * 200) * 10).astype(int), 0, a.shape[1] - 1)
        out[m] = a[i, j]
    return out


def main():
    out = []
    for sg, a, b, note in S.KERBS:
        s = np.arange(a, b, .1); line = np.interp(s % N1, np.arange(N1), LN[sg]); D = np.arange(0.1, 4.5, .1)
        G = np.stack([px(s, line + sg * d) for d in D], 1)                       # along x across x rgb
        red = (G[..., 0] - G[..., 1] > 38) & (G[..., 0] > 120); white = (G.min(-1) > 172)
        paint = red | white
        # reach: the furthest painted run that starts within 0.6 m of the line
        w = np.full(len(s), np.nan)
        for i in range(len(s)):
            p = np.where(paint[i])[0]
            if len(p) and p[0] <= 6:
                e = p[0]
                for q in p:
                    if q - e <= 2: e = q
                    else: break
                w[i] = D[e] + .05
        ok = np.isfinite(w); seen = ok.mean(); med = float(np.nanmedian(w)) if ok.any() else 1.0
        w = np.where(ok, w, med); w = gaussian_filter1d(median_filter(w, 41, mode='nearest'), 8, mode='nearest')
        # blocks: red or not along the middle of the kerb
        mid = np.clip((w * .55 / .1).astype(int), 0, len(D) - 1); c = np.stack([G[np.arange(len(s)), np.clip(mid + k, 0, len(D) - 1)] for k in (-2, 0, 2)], 1).mean(1)
        v = gaussian_filter1d(c[:, 0] - c[:, 1], 3); t = (np.percentile(v, 15) + np.percentile(v, 85)) / 2; r = v > t
        ch = np.where(np.diff(r.astype(int)) != 0)[0] + 1; run = np.diff(np.r_[0, ch, len(s)]) * .1
        good = run[(run > .9) & (run < 4.5)]; pitch = float(np.median(good)) if len(good) else 2.2
        cuts = [0.0]; col = [bool(r[0])]                          # drop slivers, split blocks that a shadow merged
        for k in ch * .1:
            if k - cuts[-1] < .55 * pitch: continue
            n = int(round((k - cuts[-1]) / pitch))
            if n >= 2: cuts += [cuts[-1] + (k - cuts[-1]) * q / n for q in range(1, n)]
            cuts.append(float(k))
        L = b - a; n = max(int(round((L - cuts[-1]) / pitch)), 1); last = cuts[-1]; cuts += [last + (L - last) * q / n for q in range(1, n + 1)]
        # parity: which colour the even blocks are, by majority
        m = np.array([v[int(p * 10):max(int(q * 10), int(p * 10) + 1)].mean() for p, q in zip(cuts, cuts[1:])]); even = m[::2].mean() > m[1::2].mean() if len(m) > 1 else True
        out.append({'side': sg, 'from': a, 'to': b, 'note': note, 'width': np.round(w[::10], 2).tolist(), 'cuts': np.round(cuts, 2).tolist(), 'firstRed': bool(even), 'seen': round(float(seen), 2)})
        print(f"{note[:28]:28s} {'L' if sg < 0 else 'R'} {a}-{b} seen {seen:.2f} width {np.percentile(w,10):.2f}/{np.median(w):.2f}/{np.percentile(w,95):.2f} blocks {len(cuts)-1} pitch {pitch:.2f} separation {m[::2].mean()-m[1::2].mean():+.0f}")
    os.makedirs(f'{ROOT}/export/v2', exist_ok=True); json.dump(out, open(f'{ROOT}/export/v2/kerbs.json', 'w'))


main()
