"""Frames: the v1 centreline the survey was read against, the v2 centreline (midway between the painted lines), and the
plan pictures' pixels; all in the local metre grid (x east, y north)."""
import json, os, sys
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import splprep, splev
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{ROOT}/scripts'); sys.path.insert(0, f'{ROOT}/v2')
import survey as S
Z0 = 700.0
START_XY = np.array([207.5, 968.5])
_d = json.load(open(f'{ROOT}/export/track_v1.json'))
P1 = np.c_[_d['x'], _d['y']]; Z1 = np.array(_d['z']) - Z0; N1 = len(P1)


def frame(P):
    T = np.roll(P, -1, 0) - np.roll(P, 1, 0); T /= np.linalg.norm(T, axis=1)[:, None]
    return T, np.c_[T[:, 1], -T[:, 0]]


T1, R1 = frame(P1)


def strip(s, o):
    """Strip coordinates (v1) -> xy"""
    s = np.atleast_1d(np.asarray(s, float)) % N1; o = np.broadcast_to(np.asarray(o, float), s.shape)
    g = np.arange(N1 + 1)
    w = lambda A: np.c_[np.interp(s, g, np.r_[A[:, 0], A[0, 0]]), np.interp(s, g, np.r_[A[:, 1], A[0, 1]])]
    r = w(R1); r /= np.linalg.norm(r, axis=1)[:, None]
    return w(P1) + r * o[:, None]


PLANS = {'hell': (-120, 70, 850, 1020, 7), 'murray': (330, 500, 740, 1000, 6), 'pits': (-20, 360, 890, 1040, 5), 'chase': (300, 520, 30, 330, 5),
         'mcph': (-760, -470, -900, -760, 6), 'sky': (-450, -240, -960, -820, 7), 'chase2': (370, 530, 320, 640, 4.2)}
_ext = {}


def plan(name, px):
    """Pixels of refs/plan_<name>.jpg -> xy"""
    if name not in _ext:
        _ext.update({k: tuple(v) for k, v in json.load(open(f'{ROOT}/sources/plans.json')).items()})               # picture size and extent
    (h, w, _), (x0, x1, y0, y1) = _ext[name]
    a = np.asarray(px, float)
    return np.c_[x0 + a[:, 0] / w * (x1 - x0), y1 - a[:, 1] / h * (y1 - y0)]


def dense(a, step=1.0, closed=False):
    a = np.asarray(a, float)
    if closed: a = np.vstack([a, a[:1]])
    c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]
    n = max(int(round(c[-1] / step)), 1); t = np.linspace(0, c[-1], n + 1)
    if closed: t = t[:-1]
    return np.c_[np.interp(t, c, a[:, 0]), np.interp(t, c, a[:, 1])]


def smooth(a, sigma=3.0, closed=False):
    """Round a hand-read chain (points 1 m apart) into a curve, its ends kept"""
    a = dense(a, 1.0, closed); m = 'wrap' if closed else 'nearest'
    b = np.c_[gaussian_filter1d(a[:, 0], sigma, mode=m), gaussian_filter1d(a[:, 1], sigma, mode=m)]
    if not closed:
        k = np.minimum(np.arange(len(a)), np.arange(len(a))[::-1]) / (2 * sigma); k = np.clip(k, 0, 1)[:, None]
        b = b * k + a * (1 - k)
    return b


def lap_speed(K):
    """A quick car's speed round the lap (m/s) from the bends alone: how fast each metre of road is driven"""
    n = len(K); v = np.minimum(80.0, np.sqrt(1.7 * 9.81 / np.maximum(np.abs(gaussian_filter1d(K, 6, mode='wrap')), 1e-5)))
    for i in range(1, 2 * n): v[i % n] = min(v[i % n], np.sqrt(v[(i - 1) % n] ** 2 + 10.0))
    for i in range(2 * n, 0, -1): v[(i - 1) % n] = min(v[(i - 1) % n], np.sqrt(v[i % n] ** 2 + 26.0))
    return v


def smooth_heights(z, K, sigma=.35, a0=.2, j0=.03):
    """The road's height between the 2 m contours is a guess, and its small kinks are bumps at speed. This is the gentlest
    profile that keeps to the contours: it trades distance from them (sigma, m) against the vertical acceleration a car
    feels at that place's speed (a0, g) and how suddenly it comes (j0, g/m)"""
    import scipy.sparse as sp, scipy.sparse.linalg as sl
    n = len(z); v = np.maximum(lap_speed(K), 28); S = sp.csr_matrix((np.ones(n), (np.arange(n), (np.arange(n) + 1) % n)), (n, n)); D2 = S - 2 * sp.identity(n) + S.T; D3 = S @ D2 - D2
    A = sp.identity(n) / (sigma ** 2 * 25); W = lambda q: sp.diags((v ** 2 / 9.81 / q) ** 2 / 25)
    return sl.spsolve((A + D2.T @ W(a0) @ D2 + D3.T @ W(j0 / 4) @ D3).tocsc(), A @ z)


def track():
    """The v2 circuit: centre midway between the painted edge lines, 1 m samples from Hell Corner's apex"""
    p = f'{ROOT}/export/track_v2.json'
    if os.path.exists(p) and os.path.getmtime(p) > max(os.path.getmtime(f'{ROOT}/export/edges_v2.json'), os.path.getmtime(__file__)):
        d = json.load(open(p)); return {k: np.array(v) for k, v in d.items()}
    e = json.load(open(f'{ROOT}/export/edges_v2.json')); l, r = np.array(e['left']), np.array(e['right'])
    A, B = P1 + R1 * l[:, None], P1 + R1 * r[:, None]; C = (A + B) / 2; w = np.linalg.norm(A - B, axis=1) / 2
    zmid = Z1.copy()
    tck, u = splprep(np.vstack([C, C[:1]]).T, s=N1 * 0.0025, per=1, k=3)
    uu = np.linspace(0, 1, 40001); q = np.array(splev(uu, tck)).T; c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    n = int(round(c[-1])); t = np.arange(n) * c[-1] / n; ui = np.interp(t, c, uu); P = np.array(splev(ui, tck)).T
    from scipy.spatial import cKDTree
    k = cKDTree(C).query(P)[1]; half = gaussian_filter1d(w[k], 3, mode='wrap'); z = zmid[k]
    T, R = frame(P); T2 = np.roll(T, -1, 0); K = gaussian_filter1d(T[:, 0] * T2[:, 1] - T[:, 1] * T2[:, 0], 3, mode='wrap')
    z = smooth_heights(z, K); bank = gaussian_filter1d(np.clip(gaussian_filter1d(K, 8, mode='wrap') * 2.2, -0.052, 0.052), 16, mode='wrap')
    off = np.einsum('ij,ij->i', P - P1[k], R1[k])
    d = {'x': P[:, 0], 'y': P[:, 1], 'z': z, 'half': half, 'bank': bank, 'k': K, 's1': k.astype(float), 'off1': off}
    json.dump({a: np.round(b, 7).tolist() for a, b in d.items()}, open(p, 'w'))
    print(f'track v2: {n} m, width {2*half.min():.1f}..{2*half.max():.1f}, tightest R {1/np.abs(K).max():.1f} m'); return d


if __name__ == '__main__':
    t = track(); print({k: v[:2] for k, v in t.items()})
