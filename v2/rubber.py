"""What the cars leave on the road: the rubbered-in line where they drive, skids into the braking zones, wheelspin on the
grid and in the pit boxes. Thin decals over the asphalt, drawn like the other circuits' (Paint_rubber, alpha blended)."""
import json
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from geo import ROOT
from ground import HW, N, P, R, lap
import ground as G
PATH = json.load(open(f'{ROOT}/lines/path.json')); U = {'line': (.004, .496), 'skid': (.508, .742), 'spin': (.758, .992)}


def texture():
    from tex import OUT, noise
    W, H = 512, 1024; a = np.zeros((H, W)); x = np.linspace(-1.6, 1.6, 256)[None]; tw = lambda c, s: np.exp(-((np.abs(x) - c) / s) ** 2); st = noise(H, 256, (90, 1.6), 201); big = noise(H, 256, (60, 40), 202)
    a[:, :256] = np.clip((.24 * tw(.78, .42) + .22 * np.exp(-(x / 1.15) ** 4)) * (1 + .28 * st + .22 * big), 0, .72) * np.clip((1.6 - np.abs(x)) / .35, 0, 1)
    x = np.linspace(-1, 1, 128)[None]; v = np.linspace(0, 1, H)[:, None]; edge = np.clip((.86 - np.abs(x)) / .12, 0, 1); rib = 1 - .35 * (np.abs(np.sin(x * 9.5)) < .18); s1 = noise(H, 128, (140, 1.3), 203)
    a[:, 256:384] = np.clip(.80 * edge * rib * (1 + .24 * s1) * np.clip(v / .30, 0, 1) ** 1.3 * np.clip((1 - v) / .05, 0, 1), 0, .92); a[:, 384:] = np.clip(.86 * edge * (1 + .3 * noise(H, 128, (40, 2), 204)) * np.clip(v / .02, 0, 1) * np.clip((1 - v) / .7, 0, 1), 0, .92)
    Image.fromarray(np.dstack([np.full((H, W), 24), np.full((H, W), 23), np.full((H, W), 23), a * 255]).astype(np.uint8), 'RGBA').save(f'{OUT}/rubber.png')


def ribbon(g, H, C, w, cell, v, cols=1, lift=.004, name='Paint.rubber'):
    """A strip of width w along C (n,2); v (n,) along the picture"""
    t = np.gradient(C, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1), 1e-6)[:, None]; r = np.c_[t[:, 1], -t[:, 0]]; u0, u1 = U[cell]; f = np.linspace(0, 1, cols + 1); X = [C + r * (q - .5) * w for q in f]; Z = [np.c_[q, H(q) + lift] for q in X]; n = len(C) - 1
    for k in range(cols):
        a, b = Z[k], Z[k + 1]; ua, ub = u0 + (u1 - u0) * f[k], u0 + (u1 - u0) * f[k + 1]
        g.quads(name, 'Paint_rubber', np.stack([b[:-1], b[1:], a[1:], a[:-1]], 1), np.stack([np.c_[np.full(n, ub), v[:-1]], np.c_[np.full(n, ub), v[1:]], np.c_[np.full(n, ua), v[1:]], np.c_[np.full(n, ua), v[:-1]]], 1))


def build(g, H, boxes, pit):
    r = np.random.default_rng(1000); g3 = np.array(PATH['gt3']); f1 = np.array(PATH['f1']); C = g3 * .6 + f1 * .4; C = np.c_[gaussian_filter1d(C[:, 0], 1.0, mode='wrap'), gaussian_filter1d(C[:, 1], 1.0, mode='wrap')]; n = len(C); q = np.r_[C, C[:1]]; d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; L = d[-1]
    at = lambda s: np.c_[np.interp(np.mod(s, L), d, q[:, 0]), np.interp(np.mod(s, L), d, q[:, 1])]; s = np.arange(0, L + 2.4, 2.5); s = s * L / s[-1]; ribbon(g, H, at(s), 3.6, 'line', s / 26, 6, .003)
    side = lambda s_, o: (lambda p, t: p + np.c_[t[:, 1], -t[:, 0]] / np.linalg.norm(t, axis=1)[:, None] * np.reshape(o, (-1, 1)))(at(s_), at(s_ + .5) - at(s_ - .5)); m = 0
    brk = np.array(PATH['brk']) > .8; v = np.array(PATH['v']); st = np.where(brk & ~np.roll(brk, 1))[0]; zones = []
    for a in st:
        b = a
        while brk[(b + 1) % n]: b += 1
        if v[a] - v[b % n] > 22: zones.append((a * L / n, b * L / n, v[a] - v[b % n]))
    for a, b, dv in zones:                                                     # heavy stops leave more
        for _ in range(int(np.clip(dv / 11, 3, 11))):
            l = r.uniform(14, 46); s0 = r.uniform(a - 45, max(b - l * .6, a - 20)); o = r.normal(0, .42); sq = np.arange(0, l + 1.4, 1.5); sq *= l / sq[-1]; pair = r.random() < .62; drift = r.normal(0, .25) * (sq / l) ** 2
            for e in ((-.80, .80) if pair else (r.choice((-.8, .8)),)):
                c = side(s0 + sq, o + e + drift); oo, dd = lap(c)[1:3]
                if (dd < .25).all() or dd.max() < .1: ribbon(g, H, c, .30, 'skid', sq / l, 1, .0045); m += 1
    t0 = lambda a, b: (b - a) / np.linalg.norm(b - a)
    for k, b in enumerate(boxes):                                              # the grid: two dark streaks out of each box
        b = np.array(b)[:, :2]; front, back = b[:2].mean(0), b[2:].mean(0); t = t0(back, front); rr = np.array([t[1], -t[0]]); l = r.uniform(5, 11); sq = np.linspace(0, l, 7)
        for e in (-.78, .78): ribbon(g, H, front - t * 3.6 + rr * e + t * sq[:, None] + rr * (r.normal(0, .12) * (sq / l) ** 2)[:, None], .32, 'spin', sq / l, 1, .0045); m += 1
    for p in pit:
        t = np.array([-.987, .16]); rr = np.array([t[1], -t[0]]); l = r.uniform(4, 8); sq = np.linspace(0, l, 5)
        for e in (-.78, .78): ribbon(g, H, np.array(p)[:2] - t * 1.4 + rr * e + t * sq[:, None], .32, 'spin', sq / l, 1, .0045); m += 1
    print('rubber:', len(zones), 'braking zones,', m, 'skids')


if __name__ == '__main__': texture()
