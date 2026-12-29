"""The ground as one surface: every drivable material is a piece of a single triangulation over a single height field, so
no two surfaces overlap, meet at a step or show through each other.

  regions: Road (rows between the painted lines), PitLane, Runoff (paving past the line), Kerb, Gravel, Grass, out to the
  barriers. heights: H(x, y) = the road's own plane on the road, easing over the verge to the land; the pit roads are laid
  into the same field, so they leave and join the road level with it.
Writes export/v2/ground.npz (per material: verts, faces) and what props.py needs (walls, height field sampler).
"""
import json, os, pickle, sys, time
import numpy as np
import shapely
from shapely import Polygon, LineString, MultiPolygon, unary_union
from scipy.ndimage import gaussian_filter1d, gaussian_filter
from scipy.spatial import cKDTree, Delaunay
from scipy.interpolate import RegularGridInterpolator
from geo import *
import centreline as c1

t0 = time.time()
TR = track(); P = np.c_[TR['x'], TR['y']]; Z = TR['z']; HW = TR['half']; BANK = TR['bank']; N = len(P); T, R = frame(P)
TREE = cKDTree(P)


def s2(s1):
    """v2 sample nearest a v1 distance"""
    return int(TREE.query(strip(s1, 0.0)[0])[1])


def _at(A, u):
    i = np.floor(u).astype(int); f = u - i; f = f[:, None] if A.ndim > 1 else f; return A[i % N] * (1 - f) + A[(i + 1) % N] * f


def lap(p):
    """Where a point stands on the lap: sample (with fraction), signed offset (+ right), distance past the painted line,
    height, bank and half width there. The foot of the perpendicular is found on the curve with its turning tangent, so it
    slides smoothly along inside a tight corner instead of jumping from metre to metre"""
    p = np.atleast_2d(p); u = TREE.query(p)[1].astype(float)
    for _ in range(4):
        c, t = _at(P, u), _at(T, u); t /= np.linalg.norm(t, axis=1)[:, None]; r = np.c_[t[:, 1], -t[:, 0]]; o = np.einsum('ij,ij->i', p - c, r); u = u + np.clip(np.einsum('ij,ij->i', p - c, t) / np.clip(1 + _at(TR['k'], u) * o, .35, 3), -1.5, 1.5)
    c, t = _at(P, u), _at(T, u); t /= np.linalg.norm(t, axis=1)[:, None]; r = np.c_[t[:, 1], -t[:, 0]]; o = np.einsum('ij,ij->i', p - c, r); far = np.linalg.norm(p - c, axis=1); o = np.where(np.abs(o) < .8 * far, np.sign(o) * far, o); h = _at(HW, u)
    return u % N, o, np.abs(o) - h, _at(Z, u), _at(BANK, u), h


# ---------------------------------------------------------------- barriers
def chain(*parts):
    out = []
    for q in parts:
        if isinstance(q, tuple): out.append(plan(*q))
        else:      # follow the lap between readings, not the chord
            a = np.array(q, float); t = np.arange(a[0, 0], a[-1, 0] + .5); out.append(strip(t, np.interp(t, a[:, 0], a[:, 1])))
    return np.vstack(out)


def clear(W, sg, gap=0.45):
    """Hold a barrier at least `gap` behind the painted line (readings are good to a few tenths)"""
    s, o, d, *_ = lap(W); near = (np.abs(d) < 3) & (o * sg > 0) & (d < gap)
    W = W.copy(); j = s[near].astype(int) % N; W[near] += R[j] * (sg * (gap - d[near]))[:, None]
    return W


def barrier_lines():
    """Closed chains, one either side of the lap, in driving order; and the pit complex's own"""
    right = chain(S.WALL_R, S.WALL_R_MCPH, S.WALL_R2, S.WALL_R_CHASE, S.WALL_R3, S.WALL_R_MURRAY, S.WALL_R4, S.WALL_R_HELL)
    left = chain(S.WALL_L, S.WALL_L_SKY, S.WALL_L2, *S.WALL_L_CHASE, S.WALL_L3, S.WALL_L_PITIN)
    return clear(smooth(right, 1.6, closed=True), 1), clear(smooth(left, 1.6), -1)


# ---------------------------------------------------------------- pit roads
def pit_chain():
    """Edges of the asphalt in and out, the straight between them, and the lane's middle (entry to exit)"""
    iL, iR = smooth(plan(*S.PIT_IN_L), 4), smooth(plan(*S.PIT_IN_R), 4)
    oL, oR = smooth(plan(*S.PIT_OUT_L), 4), smooth(plan(*S.PIT_OUT_R), 4)
    mid = lambda a, b: np.array([(p + b[cKDTree(b).query(p)[1]]) / 2 for p in a])
    def between(A, B, n):       # paired by share of length
        f = lambda a: np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]
        g = lambda a, t: np.c_[np.interp(t, f(a) / f(a)[-1], a[:, 0]), np.interp(t, f(a) / f(a)[-1], a[:, 1])]
        t = np.linspace(0, 1, n); return (g(A, t) + g(B, t)) / 2
    cin = mid(iL, iR); cin = cin[cin[:, 0] > 372]
    # before the painted wedge the lane is the strip between the lap's dashed line and the outer line
    a = s2(5405); b = s2(5560); lead = np.array([P[i] - R[i] * (HW[i] + np.interp(i, [a, s2(5425), s2(5472)], [-1.9, -1.7, 2.2])) for i in range(a, b, 4)])
    cout = mid(oL[oL[:, 0] < 22], oR); cout = cout[(cout[:, 1] > 948)]
    tail = np.array([P[i] - R[i] * (HW[i] + np.interp(i, [s2(112), s2(158)], [1.7, -1.8])) for i in range(s2(84), s2(178), 4)])
    i0, i1 = s2(5800), s2(6150)
    straight = np.array([P[i] - R[i] * 12.6 for i in range(i0 + 22, i1 - 20, 4)])
    ch = np.vstack([lead, cin[cin[:, 1] > lead[-1, 1] + 14], straight, cout, tail])
    return smooth(ch, 7.0), (iL, iR, oL, oR)


def band(i0, i1, sg, inner, outer):
    """Polygon beside the road between two offsets past the painted line (arrays or numbers) for samples i0..i1"""
    idx = np.arange(i0, i1 + 1) % N if i1 >= i0 else np.arange(i0, i1 + N + 1) % N
    a = P[idx] + R[idx] * sg * (HW[idx] + inner)[:, None]; b = P[idx] + R[idx] * sg * (HW[idx] + outer)[:, None]
    q = [Polygon([a[k], a[k + 1], b[k + 1], b[k]]) for k in range(len(idx) - 1)]
    return unary_union([x if x.is_valid else x.buffer(0) for x in q if x.area > 1e-4])


def rounded(poly, r=1.0):
    return poly.buffer(r, quad_segs=6).buffer(-2 * r, quad_segs=6).buffer(r, quad_segs=6)


# ---------------------------------------------------------------- the plan: who owns which square metre
BOUNDS = (-1150.0, -1420.0, 754.0, 1212.0)       # the far terrain has a hole here
FRONT = [(372, 921.2), (340, 926.6), (168, 954), (44.4, 978.4), (20, 983.3)]      # front of the pit building


def band_s1(sg, pts, inner=0.0):
    """Paving past the line, its outer edge given in strip coordinates"""
    a = np.array(pts, float); t = np.arange(a[0, 0], a[-1, 0] + .5); xy = strip(t, np.interp(t, a[:, 0], a[:, 1])); s, o, d, *_ = lap(xy)
    i0, i1 = int(round(s[0])), int(round(s[-1])); n = (i1 - i0) % N; idx = (i0 + np.arange(n + 1)); u = np.unwrap(s, period=N); u += round((i0 - u[0]) / N) * N
    w = np.interp(idx, u, np.maximum(d, .05)); w[0] = min(w[0], .4); w[-1] = min(w[-1], .4)
    return band(i0, i0 + n, sg, np.full(n + 1, inner), np.maximum(w, inner + .02))


def kerb_specs():
    out = []
    for k in json.load(open(f'{ROOT}/export/v2/kerbs.json')):
        a, b = s2(k['from']), s2(k['to']); n = (b - a) % N; w = np.interp(np.linspace(0, 1, n + 1), np.linspace(0, 1, len(k['width'])), k['width'])
        w = np.clip(w, .5, 1.7); e = np.minimum(np.arange(n + 1), np.arange(n + 1)[::-1]); w = np.minimum(w, .12 + e * .35)       # ends come to a point
        c = np.array(k['cuts']) / k['cuts'][-1] * n
        out.append({'side': k['side'], 'i0': a, 'n': n, 'w': w, 'cuts': c, 'firstRed': k['firstRed'], 'note': k['note'], 'poly': band(a, a + n, k['side'], np.zeros(n + 1), w)})
    return out


def fine(poly): return poly.buffer(0)


def osm(): return json.load(open(f'{ROOT}/sources/osm_area.json'))['elements']


PADDOCK = [(0, 957), (44, 957.7), (168, 935), (340, 907.5), (372, 907), (392, 893), (409, 886), (403, 826), (398, 745), (330, 745), (60, 797), (-6, 815), (-12, 880)]
WIDTHS = {'tertiary': 7, 'residential': 6.5, 'unclassified': 6, 'living_street': 5, 'service': 4.2, 'track': 3}


def byroads():
    """Roads and tracks round the site: (line, width, sealed)"""
    out = []
    for e in osm():
        t = e.get('tags', {}); h = t.get('highway'); g = e.get('geometry')
        if h not in WIDTHS or not g or t.get('surface') == 'grass' or t.get('area') == 'yes': continue
        q = np.array([c1.xy(p['lon'], p['lat']) for p in g]); q = dense(q, 3.0)
        if (np.abs(lap(q)[1]) < 8).mean() > .5: continue
        out.append((q, WIDTHS[h], not (h == 'track' or t.get('surface') in ('unpaved', 'dirt', 'gravel', 'sand', 'ground'))))
    return out


def regions():
    rows = [Polygon([P[i] - R[i] * HW[i], P[(i + 1) % N] - R[(i + 1) % N] * HW[(i + 1) % N], P[(i + 1) % N] + R[(i + 1) % N] * HW[(i + 1) % N], P[i] + R[i] * HW[i]]) for i in range(N)]
    road = unary_union(rows)
    lane, (iL, iR, oL, oR) = pit_chain()
    pw = np.array(S.PIT_WALL, float); t = np.arange(pw[0, 0], pw[-1, 0] + .5); wall = strip(t, np.interp(t, pw[:, 0], pw[:, 1]) + .15)
    straight = Polygon(np.vstack([wall, dense(FRONT, 1.0)[::-1]])).buffer(0)
    pin, pout = fine(Polygon(np.vstack([iL, iR[::-1]]))), fine(Polygon(np.vstack([oL, oR[::-1]])))
    pit = unary_union([pin, pout, straight, band_s1(*S.PIT_STRIP)]).buffer(.6, quad_segs=4).buffer(-.6, quad_segs=4)
    pit = pit.difference(road.buffer(.0))
    ks = kerb_specs(); kerb = unary_union([k['poly'] for k in ks])
    full = np.arange(N + 1)
    paved = [band(0, N, sg, np.zeros(N + 1), np.full(N + 1, .35)) for sg in (-1, 1)] + [band_s1(sg, q) for sg, q in S.PAVED]
    for sg, s, reach, w in S.MOUTHS:
        i = s2(s); a = P[i] + R[i] * sg * (HW[i] - .1); b = P[i] + R[i] * sg * (HW[i] + reach); t = T[i] * w / 2
        paved.append(Polygon([a - t * 1.7, b - t, b + t, a + t * 1.7]))
    for q in (S.SKY_ESCAPE, S.ESCAPE_HELL, S.ESCAPE_MURRAY, S.PAVED_MURRAY_L, S.PIT_APRON): paved.append(fine(Polygon(smooth(plan(*q), 1.5, closed=True))))
    wedge = fine(Polygon(plan(*S.PIT_WEDGE))); paved.append(wedge)
    paved = unary_union(paved).buffer(.5, quad_segs=4).buffer(-.5, quad_segs=4)
    gravel = unary_union([fine(Polygon(smooth(plan(*q), 2.2, closed=True))) for q in S.GRAVEL])
    pit = pit.difference(kerb); paved = paved.difference(unary_union([road, pit, kerb]))
    keep = lambda g, a: unary_union([p for p in getattr(g, 'geoms', [g]) if p.geom_type == 'Polygon' and p.area > a])
    paved = keep(paved, .3); gravel = keep(gravel.difference(unary_union([road, pit, kerb, paved]).buffer(.05)), 5)
    near = LineString(np.vstack([P, P[:1]])).buffer(55, quad_segs=3); taken = unary_union([road, pit, kerb, paved, gravel])
    svc = unary_union([Polygon(PADDOCK).buffer(0)] + [LineString(q).buffer(w / 2, cap_style='flat', quad_segs=2) for q, w, sealed in byroads() if sealed]).buffer(1.5, quad_segs=2).buffer(-1.5, quad_segs=2)
    svc = keep(svc.intersection(unary_union([near, Polygon(PADDOCK).buffer(4)])).difference(taken.buffer(.05)).simplify(.25), 12)
    apron = Polygon(np.vstack([dense(FRONT, 1.0), (dense(FRONT, 1.0) + np.array([.16, .987]) * 5.6)[::-1]])).buffer(0).intersection(pit)
    return {'road': road, 'pit': keep(pit.difference(apron), 1), 'apron': apron, 'kerb': kerb, 'paved': paved, 'gravel': gravel, 'svc': svc}, ks, lane, wedge


# ---------------------------------------------------------------- one height for every point
class Height:
    STEP = 2.0

    def __init__(self, reg, lane):
        x0, y0, x1, y1 = BOUNDS; pad = 40; self.x = np.arange(x0 - pad, x1 + pad, self.STEP); self.y = np.arange(y0 - pad, y1 + pad, self.STEP)
        f, _, _ = c1.contour_interp(); cx, cy = np.arange(x0 - pad - 8, x1 + pad + 16, 8.0), np.arange(y0 - pad - 8, y1 + pad + 16, 8.0)
        g = f(*np.meshgrid(cx, cy)) - Z0; bad = ~np.isfinite(g)
        if bad.any():
            from scipy.ndimage import distance_transform_edt
            g = g[tuple(distance_transform_edt(bad, return_distances=False, return_indices=True))]
        from scipy.ndimage import zoom, map_coordinates
        g = gaussian_filter(g, .8); X, Y = np.meshgrid(self.x, self.y)
        land = map_coordinates(g, [(Y - cy[0]) / 8, (X - cx[0]) / 8], order=3, mode='nearest')
        q = np.c_[X.ravel(), Y.ravel()]; bogus = (X > 345) & (X < 585) & (Y > 75) & (Y < 610)              # the contours hold a false hill here (26 m by a flat run-off): filled from the road and the land round it
        k0 = np.where(bogus.ravel())[0]; dd0, ii0 = TREE.query(q[k0], distance_upper_bound=4.0); fill = land.copy().ravel(); fill[k0] = np.where(np.isfinite(dd0), Z[np.minimum(ii0, N - 1)], np.nan); land = gaussian_filter(self._solve(fill.reshape(X.shape)), 3) * bogus + land * ~bogus
        dist = TREE.query(q, distance_upper_bound=60)[0]; near = np.where(dist < 60)[0]
        s, o, d, z, bk, h = lap(q[near]); self.lane = lane; self._lane_profile(land)
        fix = np.full(len(q), np.nan); r = d < 1.2; fix[near[r]] = self.verge(o[r], d[r], z[r], bk[r], h[r])
        pitall = unary_union([reg['pit'], reg['apron']]); box = Polygon([(372, 921), (372, 900), (340, 905), (168, 932.5), (44, 955), (20, 960), (20, 983)]); wide = unary_union([pitall.buffer(1.0), box])
        # the walls hold the hillside back: up to a wall's foot the ground is the road's verge, the land meets it behind
        W2 = barrier_lines(); c = np.where((d >= 1.2) & (d < 9))[0]; dw = np.full(len(c), -9.0)
        for sg, w in ((1, W2[0]), (-1, W2[1])):
            k = np.sign(o[c]) == sg; w = np.asarray(w); dist_, e = cKDTree(w).query(q[near[c[k]]]); dw[k] = np.where(dist_ < 12, lap(w[e])[2], -9)
        c = c[(d[c] < dw + .8) & ~shapely.contains_xy(wide, q[near[c], 0], q[near[c], 1])]; fix[near[c]] = self.verge(o[c], d[c], z[c], bk[c], h[c])
        m = shapely.contains_xy(wide, q[:, 0], q[:, 1]) & ~np.isfinite(fix); li = cKDTree(lane).query(q[m])[1]; lt = np.gradient(lane, axis=0); lt /= np.linalg.norm(lt, axis=1)[:, None]; fix[np.where(m)[0]] = np.interp(li + np.clip(np.einsum('ij,ij->i', q[m] - lane[li], lt[li]), -1, 1), np.arange(len(lane)), self.zl)
        dp = np.full(len(q), 1e3); mm = near; dp[mm] = np.maximum(d, 0)
        k = shapely.distance(shapely.points(q[mm]), wide); dp[mm] = np.minimum(dp[mm], k)
        lz = land.ravel(); u = np.where(np.isfinite(fix), fix - lz, np.where(dp > 26, 0.0, np.nan)); u = self._solve(u.reshape(X.shape))
        H = u + land; near2 = (np.minimum(dp, 40).reshape(X.shape) < 8); H = np.where(gaussian_filter(near2.astype(float), 2) > .5, gaussian_filter(H, 1.3), H); H += self._banks(q, near, s, o, d).reshape(X.shape); self.H = H; self.land = land
        from scipy.ndimage import spline_filter
        self.c = spline_filter(H, order=3)
        print(f'height field {X.shape}, road above land p5/p50/p95 {np.nanpercentile((fix-lz)[np.isfinite(fix)],[5,50,95]).round(1)}')

    @staticmethod
    def verge(o, d, z, bk, h):
        """The road's plane, its bank easing out past the line, falling 1.5 % to drain"""
        dd = np.maximum(d, 0); e = np.minimum(np.abs(o), h) + 3.0 * (1 - np.exp(-dd / 3.0)); return z + np.sign(o) * e * bk - .015 * dd

    def _lane_profile(self, land):
        s, o, d, z, bk, h = lap(self.lane); g = np.full(len(self.lane), np.nan); near = d < 9.5; g[near] = self.verge(o, np.minimum(d, 7), z, bk * np.clip(1 - d / 6, 0, 1), h)[near]
        i = np.arange(len(g)); ok = np.isfinite(g); from scipy.interpolate import PchipInterpolator
        self.zl = PchipInterpolator(i[ok], g[ok])(i); w = np.clip((d - 1.0) / 4, 0, 1); sm = gaussian_filter1d(self.zl, 14, mode='nearest'); self.zl = self.zl * (1 - w) + sm * w

    def _solve(self, u):
        import scipy.sparse as sp, scipy.sparse.linalg as sl
        free = np.isnan(u); idx = -np.ones(u.shape, int); idx[free] = np.arange(free.sum()); jj, ii = np.where(free); n = len(jj); rows, cols, vals = [np.arange(n)], [np.arange(n)], [np.full(n, 4.0)]; b = np.zeros(n)
        for dj, di in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            a, c = np.clip(jj + dj, 0, u.shape[0] - 1), np.clip(ii + di, 0, u.shape[1] - 1); k = idx[a, c]; f = k >= 0
            rows.append(np.where(f)[0]); cols.append(k[f]); vals.append(np.full(f.sum(), -1.0)); b[~f] += u[a, c][~f]
        A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (n, n)); u = u.copy(); u[free] = sl.spsolve(A, b); return u

    def _banks(self, q, near, s, o, d):
        """Cuttings and mounds behind the walls: a steep broken face, a crest that wanders, then easing into the land"""
        out = np.zeros(len(q)); s1 = TR['s1'][s.astype(int) % N]; walls = barrier_lines(); xy = q[near]
        wave = lambda L, k: np.sin(xy[:, 0] / L + 1.9 * np.sin(xy[:, 1] / (1.7 * L) + k) + k) * np.sin(xy[:, 1] / (.8 * L) + 1.6 * np.sin(xy[:, 0] / (1.4 * L) + 2 * k))
        big, mid, fine = wave(9.0, .7), wave(3.6, 2.1), wave(1.7, 4.4)
        for sg, a, b, hgt, kind in S.BANKS:
            m = (np.sign(o) == sg) & (s1 >= a - 25) & (s1 <= b + 25); W = walls[0 if sg > 0 else 1]; e = cKDTree(W).query(xy[m])[1]; dw = d[m] - lap(W[e])[2]
            along = np.clip(np.minimum(s1[m] - (a - 25), (b + 25) - s1[m]) / 25, 0, 1); along = along * along * (3 - 2 * along); steep = .75 if kind == 'rock' else 1.5
            t = np.clip((dw - 1.2 - .5 * mid[m]) / (steep * hgt), 0, 1); crest = hgt * (1 + .22 * big[m] + .10 * mid[m]); fall = np.clip((42 - dw) / 34, 0, 1); fall = fall * fall * (3 - 2 * fall)
            out[near[m]] = np.maximum(out[near[m]], along * fall * (crest * t ** .75 + np.clip(dw / 3, 0, 1) * (.22 * mid[m] + .16 * fine[m]) * (.4 + .6 * t)))
        return out

    def grid(self, p):
        from scipy.ndimage import map_coordinates
        return map_coordinates(self.c, [(p[:, 1] - self.y[0]) / self.STEP, (p[:, 0] - self.x[0]) / self.STEP], order=3, prefilter=False, mode='nearest')

    def __call__(self, p):
        p = np.atleast_2d(np.asarray(p, float)); s, o, d, z, bk, h = lap(p); f = self.verge(o, d, z, bk, h); t = np.clip((d - .8) / 4.2, 0, 1); t = t * t * (3 - 2 * t); return f * (1 - t) + self.grid(p) * t

    def normal(self, p, e=.35):
        p = np.atleast_2d(p); dx = (self(p + [e, 0]) - self(p - [e, 0])) / (2 * e); dy = (self(p + [0, e]) - self(p - [0, e])) / (2 * e); n = np.c_[-dx, -dy, np.ones(len(p))]; return n / np.linalg.norm(n, axis=1)[:, None]


# ---------------------------------------------------------------- triangles
def triangulate(reg):
    EL, ER = P - R * HW[:, None], P + R * HW[:, None]; roadpts = np.vstack([EL, ER]); pts = [roadpts]
    lines = unary_union([reg[k].boundary for k in ('kerb', 'pit', 'apron', 'paved', 'gravel')])
    lines = shapely.segmentize(shapely.line_merge(lines) if lines.geom_type == 'MultiLineString' else lines, 1.15); c = np.vstack([shapely.get_coordinates(lines), shapely.get_coordinates(shapely.segmentize(reg['svc'].boundary, 2.4))])
    rb = reg['road'].boundary; shapely.prepare(rb); c = c[shapely.distance(shapely.points(c), rb) > .1]
    # the foot of every wall and the strip behind it are points of the ground, so no triangle cuts through a wall
    for w in barrier_lines():
        w = np.asarray(w); q = np.r_[0, np.cumsum(np.linalg.norm(np.diff(w, axis=0), axis=1))]; t = np.arange(0, q[-1], 1.6); w = np.c_[np.interp(t, q, w[:, 0]), np.interp(t, q, w[:, 1])]; u, o, d, *_ = lap(w); r = R[u.astype(int) % N] * np.sign(o)[:, None]
        for off in (0.0, .65, 1.9): e = w + r * off; e = e[(d < 14) & (shapely.distance(shapely.points(e), lines) > .75) & ~shapely.contains_xy(reg['road'], e[:, 0], e[:, 1])]; c = np.vstack([c, e])
    key = np.unique(np.round(c / .02).astype(np.int64), axis=0, return_index=True)[1]; c = c[np.sort(key)]
    tr = cKDTree(c); drop = set()                         # thin out near-duplicates
    for a, b in tr.query_pairs(.14):
        if a not in drop: drop.add(b)
    c = np.delete(c, sorted(drop), 0); pts.append(c); hard = np.vstack(pts); HT = cKDTree(hard)
    x0, y0, x1, y1 = BOUNDS; rng = np.random.default_rng(7)
    def grid(step, lo, hi, jit=.18):
        X, Y = np.meshgrid(np.arange(x0 + step / 2, x1, step), np.arange(y0 + step / 2, y1, step * .87)); X[1::2] += step / 2; g = np.c_[X.ravel(), Y.ravel()]; g = g[g[:, 0] < x1 - step * .2]
        g += rng.uniform(-jit, jit, g.shape) * step; d = np.minimum(TREE.query(g)[0] - 6, HT.query(g)[0]); return g[(d >= max(lo, step * .55)) & (d < hi)]
    a = grid(2.4, 0, 9); b = grid(5.0, 9, 45); far = grid(14.0, 45, 1e9)
    a = a[~shapely.contains_xy(reg['road'], a[:, 0], a[:, 1])]
    edge = [np.c_[np.arange(x0, x1 + 1, 14.0), np.full(len(np.arange(x0, x1 + 1, 14.0)), y)] for y in (y0, y1)] + [np.c_[np.full(len(np.arange(y0, y1 + 1, 14.0)), x), np.arange(y0, y1 + 1, 14.0)] for x in (x0, x1)]
    V = np.vstack([hard, a, b, far, *edge]); tri = Delaunay(V).simplices; A = V[tri]; ar = .5 * ((A[:, 1, 0] - A[:, 0, 0]) * (A[:, 2, 1] - A[:, 0, 1]) - (A[:, 1, 1] - A[:, 0, 1]) * (A[:, 2, 0] - A[:, 0, 0]))
    tri[ar < 0] = tri[ar < 0][:, ::-1]; keep = np.abs(ar) > 1e-4; tri = tri[keep]; ar = np.abs(ar[keep]); cen = V[tri].mean(1); who = np.full(len(tri), 'grass', dtype=object)
    for k in ('svc', 'gravel', 'paved', 'apron', 'pit', 'kerb', 'road'): who[shapely.contains_xy(reg[k], cen[:, 0], cen[:, 1])] = k
    rep = {k: (round(float(ar[who == k].sum())), round(reg[k].area)) for k in ('road', 'kerb', 'pit', 'apron', 'paved', 'gravel', 'svc')}
    return V, tri, who, rep


def main():
    reg, ks, lane, wedge = regions(); print('regions', {k: (g.geom_type, round(g.area)) for k, g in reg.items()}, f'{time.time()-t0:.0f}s')
    H = Height(reg, lane); print(f'{time.time()-t0:.0f}s'); V, tri, who, rep = triangulate(reg); print('area got/wanted', rep, 'points', len(V), 'triangles', len(tri), f'{time.time()-t0:.0f}s')
    z = H(V); nrm = H.normal(V); r, l = barrier_lines()
    os.makedirs(f'{ROOT}/export/v2', exist_ok=True)
    np.savez(f'{ROOT}/export/v2/ground.npz', V=np.c_[V, z], N=nrm, tri=tri, who=who.astype('U8'), lane=np.c_[lane, H(lane)], wallR=np.c_[r, H(r)], wallL=np.c_[l, H(l)])
    pickle.dump({'H': H, 'reg': reg, 'ks': ks, 'wedge': wedge}, open(f'{ROOT}/export/v2/ground.pkl', 'wb')); print(f'saved {time.time()-t0:.0f}s'); return H, reg, V, tri, who


if __name__ == '__main__':
    import ground; ground.main()
