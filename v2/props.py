"""What stands round the circuit: the pit complex, bridges and gantries, hoardings, marshal huts, lamps, power lines,
grandstands, the hotel, houses and sheds from their mapped footprints, the hillside letters, boards and signs."""
import json
import numpy as np
import shapely
from shapely.ops import split
from geo import *
import ground as G
from ground import P, R, T, Z, HW, N, TR, lap, s2, TREE
import model as M
BD = json.load(open(f'{M.TEX}/boards.json')); rng = np.random.default_rng(77)
z_of = lambda H, p: float(H(np.array([p]))[0])


def wallquad(a, b, z0, z1): return [[*a, z0], [*b, z0], [*b, z1], [*a, z1]]


def panel(g, key, c, right, w, h, z0, mat=None, back=True, frame=True):
    """A flat board: centre of its foot line, unit vector to the reader's right"""
    r = np.array([*right, 0.0]) * w / 2; c = np.array([*c, z0]); u = np.array([0, 0, h]); mt, x0, y0, x1, y1 = BD[key]; g.quads('Boards', mat or mt, [[c - r, c + r, c + r + u, c - r + u]], [[(x0, y1), (x1, y1), (x1, y0), (x0, y0)]])
    if back: n = np.cross(r, u); n = n / np.linalg.norm(n) * .08; g.quads('BoardBack', 'PlainDark', [[c + r - n, c - r - n, c - r + u - n, c + r + u - n]], np.zeros((1, 4, 2)))


def bar3(g, name, mat, a, b, w=.1):
    """A square bar between two points"""
    a, b = np.array(a, float), np.array(b, float); d = b - a; L = np.linalg.norm(d); d /= L; s = np.cross(d, [0, 0, 1.0]); s = np.array([1.0, 0, 0]) if np.linalg.norm(s) < 1e-3 else s / np.linalg.norm(s); u = np.cross(s, d); c = [a + (s * i + u * j) * w / 2 for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; e = [p + d * L for p in c]
    g.quads(name, mat, [[c[k], c[(k + 1) % 4], e[(k + 1) % 4], e[k]] for k in range(4)], [[(0, 0), (1, 0), (1, 1), (0, 1)]] * 4)


def hoarding(g, H, key, c, n, h, base):
    """A billboard, 2:1: printed vinyl in an aluminium frame on steel uprights with raking struts, a walkway and lamps on
    the big ones; n = unit vector towards the reader"""
    w = 2 * h; right = np.array([-n[1], n[0]]); z = z_of(H, c) + base; g3 = lambda o, b, zz: [*(c + right * o + n * b), zz]; panel(g, 'big ' + key, c, right, w, h, z); f = .11 + .012 * h
    for a, b in ((g3(-w / 2 - f, .0, z - f / 2), g3(w / 2 + f, .0, z - f / 2)), (g3(-w / 2 - f, .0, z + h + f / 2), g3(w / 2 + f, .0, z + h + f / 2)), (g3(-w / 2 - f / 2, .0, z), g3(-w / 2 - f / 2, .0, z + h)), (g3(w / 2 + f / 2, .0, z), g3(w / 2 + f / 2, .0, z + h))): bar3(g, 'Frame', 'FrameAlu', a, b, f)
    m = max(int(round(w / 3)), 2)
    for o in np.linspace(-w / 2 + .5, w / 2 - .5, m):
        q = c + right * o - n * .28; zg = z_of(H, q); bar3(g, 'Posts', 'SteelPost', [*q, zg - .5], [*q, z + h - .1], .17); r = q - n * (1.1 + .32 * h); bar3(g, 'Posts', 'SteelPost', [*r, z_of(H, r) - .4], [*(q - n * .05), z + h * .72], .11)
    for zz in (.18, .5, .82): bar3(g, 'Posts', 'SteelPost', g3(-w / 2, -.16, z + h * zz), g3(w / 2, -.16, z + h * zz), .08)
    if h > 3.5:
        M.box(g, 'Posts', 'SteelPost', g3(0, .62, z - .30), (w, .8, .05), right); [bar3(g, 'Rail', 'SteelPost', g3(-w / 2, 1.0, z - .28 + q), g3(w / 2, 1.0, z - .28 + q), .035) for q in ()]
        for o in np.linspace(-w / 2 + 1, w / 2 - 1, max(int(w / 2.6), 2)): bar3(g, 'Posts', 'SteelPost', g3(o, .1, z + h + f), g3(o, 1.3, z + h + .42), .05); M.box(g, 'Lamps', 'LampGlow', g3(o, 1.35, z + h + .32), (.42, .2, .09), right)


def truss(g, name, mat, a, b, w=.7, h=1.0, bar=.09, step=1.4):
    """A lattice beam from a to b"""
    a, b = np.array(a, float), np.array(b, float); d = b - a; L = np.linalg.norm(d); d /= L; up_ = np.array([0, 0, 1.0]) if abs(d[2]) < .9 else np.array([1.0, 0, 0]); s = np.cross(d, up_); s /= np.linalg.norm(s); u = np.cross(s, d); ch = [s * i * w / 2 + u * j * h / 2 for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    for q in ch: bar3(g, name, mat, a + q, b + q, bar)
    n = max(int(round(L / step)), 1)
    for k in range(n):
        p0, p1 = a + d * L * k / n, a + d * L * (k + 1) / n
        for j in range(4): e, f = (ch[j], ch[(j + 1) % 4]) if (k + j) % 2 else (ch[(j + 1) % 4], ch[j]); bar3(g, name, mat, p0 + e, p1 + f, bar * .62)


def extrude(g, H, poly, h, mat, bay, vh, u0=0.0, u1=1.0, base=None, name='Building', v0=0.0, v1=1.0, flip=False):
    """Walls of a footprint, bays of `bay` metres of texture"""
    q = np.array(shapely.geometry.polygon.orient(poly, 1.0).exterior.coords)[:, :2]; zb = float(H(q).min()) - .3 if base is None else base; zt = (float(H(q).max()) if base is None else base) + h; Q, UV = [], []
    for a, b in zip(q[:-1], q[1:]):
        L = np.linalg.norm(b - a)
        if L < .05: continue
        n = max(int(round(L / bay)), 1); fl = max(int(round(h / vh)), 1); zz = np.linspace(zt - h, zt, fl + 1); zz[0] = zb if base is None else zz[0]
        for i in range(n):
            p, r = a + (b - a) * i / n, a + (b - a) * (i + 1) / n
            for k in range(fl): Q.append(wallquad(p, r, zz[k], zz[k + 1])); UV.append([(u0, v1), (u1, v1), (u1, v0), (u0, v0)])
    g.quads(name, mat, Q, UV); return zt


def cap(g, poly, z, mat, name='Roof', uv=4.0):
    for t in getattr(shapely.constrained_delaunay_triangles(poly), 'geoms', []):
        q = np.array(shapely.geometry.polygon.orient(t, 1.0).exterior.coords)[:3, :2]; g.add(name, mat, np.c_[q, np.full(3, z)], [[0, 1, 2]], q / uv)


def gable(g, poly, z, mat, pitch=.42, over=.45, hip=True, name='Roof'):
    """A hipped or gabled roof over the footprint's best rectangle, with eaves"""
    r = shapely.minimum_rotated_rectangle(poly).buffer(over, join_style='mitre'); q = np.array(shapely.geometry.polygon.orient(r, 1.0).exterior.coords)[:4, :2]; l = np.linalg.norm(np.diff(np.vstack([q, q[:1]]), axis=0), axis=1)
    if l[0] < l[1]: q = np.roll(q, -1, 0); l = np.roll(l, -1)
    a, b, c, d = q; W = l[1]; h = W / 2 * pitch; ax = (b - a) / l[0]; e = min(W / 2 * (1 if hip else 0), l[0] * .45); m0, m1 = (a + d) / 2 + ax * e, (b + c) / 2 - ax * e; s = np.hypot(W / 2, h); V3 = lambda p, zz: [*p, zz]
    A, B, C, D, E, F = V3(a, z), V3(b, z), V3(c, z), V3(d, z), V3(m0, z + h), V3(m1, z + h); u = l[0] / 3; k = s / 3
    g.quads(name, mat, [[A, B, F, E], [C, D, E, F]], [[(0, k), (u, k), (u - e / 3, 0), (e / 3, 0)]] * 2); g.add(name, mat, [D, A, E, B, C, F], [[0, 1, 2], [3, 4, 5]], [[0, k], [W / 3, k], [W / 6, 0]] * 2); g.quads(name, 'PlainDark', [[B, A, D, C]], np.zeros((1, 4, 2)))


def garages(g, H, f, back):
    """36 garages of 8.2 m: open ones showing the room behind, a few with the roller door down, a white frame round each"""
    c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(f, axis=0), axis=1))]; n = 36; t = np.linspace(0, c[-1], n + 1); e = np.c_[np.interp(t, c, f[:, 0]), np.interp(t, c, f[:, 1])]; r = np.random.default_rng(36)
    for i in range(n):
        a, b = e[i], e[i + 1]; d = (b - a) / np.linalg.norm(b - a); za = z_of(H, (a + b) / 2 - back); a1, b1 = a + d * .3, b - d * .3; k = 3 if r.random() < .22 else int(r.integers(0, 3)); y0, y1 = k / 4 + .002, (k + 1) / 4 - .002; g.quads('Building', 'Garages', [wallquad(b1, a1, za, za + 3.35)], [[(0, y1), (1, y1), (1, y0), (0, y0)]])
        g.quads('Building', 'PlainWhite', [wallquad(b, a, za + 3.35, za + 3.65), wallquad(b, b1, za - .3, za + 3.35), wallquad(a1, a, za - .3, za + 3.35), wallquad(b1, a1, za - .4, za)], [[(0, 1), (1, 1), (1, 0), (0, 0)]] * 4)


def pits(g, H):
    """Three storeys on Pit Straight: garages, a glazed floor with a terrace, a white roof over the western half; control
    tower, stair towers, the wide red footbridge"""
    f = G.dense(G.FRONT, 1.0)[::-1]; f = f[(f[:, 0] >= 44.4) & (f[:, 0] <= 340)]; back = np.array([-.16, -.987]); c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(f, axis=0), axis=1))]; n = int(c[-1] // 4); t = np.linspace(0, c[-1], n + 1); f = np.c_[np.interp(t, c, f[:, 0]), np.interp(t, c, f[:, 1])]; z = H(f + (-back) * 1.0); Q = {k: [] for k in 'ABCDEFG'}
    dep = lambda p, a: p + back * a; g3 = lambda p, zz: [*p, zz]
    for i in range(n):                         # walls seen from the north face up the +normal: order runs east to west
        a, b = f[i], f[i + 1]; za = min(z[i], z[i + 1]); w = a[0] < 168
        Q['A'].append([g3(b, za - .3), g3(a, za - .3), g3(a, za + 3.6), g3(b, za + 3.6)]); Q['B'].append([g3(dep(b, 2.2), za + 3.6), g3(dep(a, 2.2), za + 3.6), g3(dep(a, 2.2), za + 6.8), g3(dep(b, 2.2), za + 6.8)]); Q['C'].append([g3(b, za + 3.62), g3(a, za + 3.62), g3(dep(a, 2.4), za + 3.62), g3(dep(b, 2.4), za + 3.62)])
        top = 10.2 if w else 6.8
        if w: Q['B'].append([g3(dep(b, 2.8), za + 6.8), g3(dep(a, 2.8), za + 6.8), g3(dep(a, 2.8), za + 10.0), g3(dep(b, 2.8), za + 10.0)])
        o = -1.6 if w else .4; Q['D'].append([g3(dep(b, o), za + top + .1), g3(dep(a, o), za + top + .1), g3(dep(a, 19), za + top + .5), g3(dep(b, 19), za + top + .5)]); Q['E'].append([g3(dep(b, o), za + top - .35), g3(dep(a, o), za + top - .35), g3(dep(a, o), za + top + .1), g3(dep(b, o), za + top + .1)]); Q['F'].append([g3(dep(a, o), za + top - .35), g3(dep(b, o), za + top - .35), g3(dep(b, 2.8), za + top - .35), g3(dep(a, 2.8), za + top - .35)])
        Q['G'].append([g3(dep(a, 18.6), za - .4), g3(dep(b, 18.6), za - .4), g3(dep(b, 18.6), za + top + .3), g3(dep(a, 18.6), za + top + .3)])
        for zz in ([za + 3.62] if not w else [za + 3.62, za + 6.8]): e = .05 if zz < za + 4 else 1.4; M.box(g, 'Rail', 'SteelPost', [*((dep(a, e) + dep(b, e)) / 2), zz + .95], (np.linalg.norm(b - a), .05, .05), b - a)
    uvA, uvB = [(0, 1), (1 / 3, 1), (1 / 3, 0), (0, 0)], [(1 / 3 + .003, 1), (2 / 3 - .003, 1), (2 / 3 - .003, .03), (1 / 3 + .003, .03)]; put = lambda k, m, uv, nm='Building': g.quads(nm, m, Q[k], [uv] * len(Q[k])); q0 = [(0, 1), (1, 1), (1, 0), (0, 0)]
    garages(g, H, f, back); put('B', 'Facade', uvB); put('C', 'BarrierCap', q0); put('D', 'RoofIron', [(0, 6), (1.3, 6), (1.3, 0), (0, 0)], 'Roof'); put('E', 'PlainRed', q0); put('F', 'PlainWhite', q0); put('G', 'Facade', [(2 / 3 + .01, 1), (.99, 1), (.99, .02), (2 / 3 + .01, .02)])
    for p in (f[0], f[-1]): za = z_of(H, p); hh = 10.2 if p[0] < 168 else 6.8; q = dep(p, 18.8); a, b = (q, p) if p[0] < 168 else (p, q); g.quads('Building', 'PlainWhite', [wallquad(a, b, za - .4, za + hh + .2)], [[(0, 1), (4, 1), (4, 0), (0, 0)]])
    g.quads('Wall', 'PlainWhite', [[g3(b + (-back) * .1, H(np.array([b]))[0]), g3(a + (-back) * .1, H(np.array([a]))[0]), g3(a + (-back) * .1, H(np.array([a]))[0] + .25), g3(b + (-back) * .1, H(np.array([b]))[0] + .25)] for a, b in zip(f[:-1], f[1:])], np.zeros((n, 4, 2)))
    c = np.array([177.0, 941.0]); za = z_of(H, c); M.box(g, 'Building', 'PlainWhite', [*c, za], (5, 5.4, 21), back); [M.box(g, 'Building', 'PlainWhite', [*c, za + 17.6 + k * .7], (5.4 + k * 1.6, 5.8 + k * 1.6, .7), back) for k in range(4)]; M.box(g, 'Building', 'Glass', [*c, za + 20.4], (10.4, 11, 2.5), back); M.box(g, 'Roof', 'PlainWhite', [*c, za + 22.9], (11.8, 12.4, .6), back); M.box(g, 'Mast', 'SteelPost', [*c, za + 23.5], (.2, .2, 6), back)        # race control: a slim tower with a wide glazed cab
    c = np.array([350.0, 913.5]); za = z_of(H, c); M.box(g, 'Building', 'PlainWhite', [*c, za - .5], (13, 12, 10.8), back); [panel(g, k, c - np.array(d) * o, r, 11, 2.75, za + hh, back=False) for k, d, o, r, hh in (('MOUNT PANORAMA', back, 6.6, (-.987, .16), 6.6), ('MOUNT PANORAMA', (-.987, .16), 6.1, (-.16, -.987), 6.6))]
    for x in (107, 240, 306): q = f[np.abs(f[:, 0] - x).argmin()] + back * 21; M.box(g, 'Building', 'PlainWhite', [*q, z_of(H, q) - .4], (5, 7, 10.5 if x < 168 else 8), back)
    for i, x in enumerate((60, 84, 108, 132, 156)): q = f[np.abs(f[:, 0] - x).argmin()]; panel(g, 'AJBNQ'[i], q - back * 1.66, (-.987, .16), 7.2, 1.8, z_of(H, q) + 10.3)


def overhead(g, H):
    for s, kind, col, sp in S.BRIDGES:
        i = s2(s); t, r = T[i], R[i]; W = {1: 11.5, -1: 11.5}; lo, hi = -HW[i] - 5.2, HW[i] + 5.2
        if kind == 'pit': lo, hi = -34.0, HW[i] + 9
        zr = z_of(H, P[i]); clear = 5.6; mid = P[i] + r * (lo + hi) / 2; L = hi - lo; mat = {'orange': 'PlainRed', 'whiteplain': 'PlainWhite', 'red': 'PlainRed'}.get(col, 'PlainDark')
        if kind in ('foot', 'pit', 'arch'):
            w = {'foot': 2.6, 'pit': 7.0, 'arch': 3.2}[kind]; M.box(g, 'Bridge', mat, [*mid, zr + clear], (L, w, .45), r); h = {'foot': 1.7, 'pit': 3.2, 'arch': 1.6}[kind]
            for e in (-1, 1): c = mid + t * e * w / 2; M.box(g, 'Bridge', mat, [*c, zr + clear + .4], (L, .12, h), r); [panel(g, sp if sp in BD else 'BATHURST', P[i] + r * o + t * e * (w / 2 + .1), r * -e, 4 * min(h + .2, 2.2), min(h + .2, 2.2), zr + clear + .2, back=False) for o in ((0,) if kind != 'pit' else (-2.5, 7))]
            if kind == 'pit': M.box(g, 'Roof', 'PlainWhite', [*mid, zr + clear + 3.6], (L + 1, w + 1.2, .3), r)
            for o in (lo + .6, hi - .6): q = P[i] + r * o; [M.box(g, 'Bridge', 'PlainWhite' if kind == 'pit' else 'SteelPost', [*(q + t * e * (w / 2 - .3)), z_of(H, q) - .5], (.4, .4, zr + clear - z_of(H, q) + .6), r) for e in (-1, 1)]
        else:
            for o in (lo, hi): q = P[i] + r * o; truss(g, 'Bridge', 'FrameAlu', [*q, z_of(H, q) - .3], [*q, zr + clear + 1.7], .62, .62, .08, 1.0); M.box(g, 'Bridge', 'BarrierCap', [*q, z_of(H, q) - .6], (1.3, 1.3, .8), r)
            truss(g, 'Bridge', 'FrameAlu', [*(P[i] + r * lo), zr + clear + .85], [*(P[i] + r * hi), zr + clear + .85], .7, 1.5, .09, 1.5)
            for e in (-1, 1): M.box(g, 'Bridge', mat, [*(P[i] + t * e * .42), zr + clear + .05], (7.0, .05, 1.76), r); panel(g, sp if sp in BD else 'MOUNTAIN', P[i] + t * e * .46, r * -e, 6.8, 1.7, zr + clear + .08, back=False)


def trackside(g, H, W):
    for sg, s, off, w, h, base, col, sp in S.HOARDINGS:
        c = strip(s, sg * off)[0]; i = TREE.query(c)[1]; t = T[i]; z = z_of(H, c); n = P[(i - 28) % N] - c; n /= np.linalg.norm(n); n0 = n; hoarding(g, H, sp, c, n, h, base)                                 # turned to meet the cars
    for sg, s, word in S.SIGNS: c = strip(s, sg * 9.5)[0]; i = TREE.query(c)[1]; z = z_of(H, c); n = P[(i - 25) % N] - c; n /= np.linalg.norm(n); right = np.array([-n[1], n[0]]); panel(g, word, c, right, 5.6, 1.4, z + 1.7); [M.box(g, 'Posts', 'SteelPost', [*(c + right * o - n * .1), z - .4], (.09, .09, 3.4), n) for o in (-2, 2)]
    for sg, s, marks in S.BOARDS:                                                # distance boards stand just behind the wall
        i0 = s2(s)
        for m in marks: i = (i0 - m) % N; Wl = W[sg][0]; c = Wl[np.argmin(np.linalg.norm(Wl - P[i] - R[i] * sg * 6, axis=1))] + R[i] * sg * .7; z = z_of(H, c); n = -T[i]; right = np.array([-n[1], n[0]]); panel(g, f'#{m}', c, right, 1.1, 1.1, z + 1.15); M.box(g, 'Posts', 'SteelPost', [*(c - n * .1), z - .3], (.07, .07, 1.6), n)
    for s, off in S.LIGHTS: c = strip(s, off)[0]; i = TREE.query(c)[1]; z = z_of(H, c); M.box(g, 'Posts', 'SteelPost', [*c, z - .4], (.16, .16, 9.4), R[i]); a = c - R[i] * 2.2; M.box(g, 'Posts', 'SteelPost', [*a, z + 8.9], (4.4, .09, .09), R[i]); M.box(g, 'Lamps', 'LampGlow', [*(c - R[i] * 4.4), z + 8.82], (.8, .3, .12), R[i])


def letters(g, H):
    d = np.array(S.LETTER_DIR); up = np.array([d[1], -d[0]]); up = up if up[1] < 0 else -up                       # tops uphill, to the south
    seg = {'M': [((0, 0), (0, 1)), ((0, 1), (.5, .35)), ((.5, .35), (1, 1)), ((1, 1), (1, 0))], 'O': [((0, 0), (0, 1)), ((0, 1), (1, 1)), ((1, 1), (1, 0)), ((1, 0), (0, 0))], 'U': [((0, 1), (0, 0)), ((0, 0), (1, 0)), ((1, 0), (1, 1))], 'N': [((0, 0), (0, 1)), ((0, 1), (1, 0)), ((1, 0), (1, 1))], 'T': [((0, 1), (1, 1)), ((.5, 1), (.5, 0))],
           'P': [((0, 0), (0, 1)), ((0, 1), (1, 1)), ((1, 1), (1, .5)), ((1, .5), (0, .5))], 'A': [((0, 0), (.5, 1)), ((.5, 1), (1, 0)), ((.22, .38), (.78, .38))], 'R': [((0, 0), (0, 1)), ((0, 1), (1, 1)), ((1, 1), (1, .5)), ((1, .5), (0, .5)), ((.45, .5), (1, 0))]}
    for word, cs in S.LETTERS:
        for ch, c in zip(word, cs):
            c = np.array(c, float); q = lambda p: c + d * (p[0] - .5) * 12.5 + up * (p[1] - .5) * 16
            for a, b in seg[ch]: a, b = q(a), q(b); e = (b - a) / np.linalg.norm(b - a) * 1.7; M.paint(g, H, 'LettersWhite', G.dense([a - e, b + e], 2.0), 3.6, .10, 'Letters')


def stand(g, H, poly, rows=9):
    r = shapely.minimum_rotated_rectangle(poly); q = np.array(shapely.geometry.polygon.orient(r, 1.0).exterior.coords)[:4, :2]; i = TREE.query(q.mean(0))[1]; look = P[i] - q.mean(0); e = [(q[k], q[(k + 1) % 4]) for k in range(4)]; k = max(range(4), key=lambda k: np.dot((e[k][0] + e[k][1]) / 2 - q.mean(0), look) + (0 if np.linalg.norm(e[k][1] - e[k][0]) > 6 else -1e3)); a, b = e[k]; back = e[(k + 1) % 4][1] - e[(k + 1) % 4][0]; D = np.linalg.norm(back); back /= D; z = z_of(H, (a + b) / 2) + .6; L = np.linalg.norm(b - a); rows = max(int(D / .85), 3); Q, UV, Q2 = [], [], []
    for n in range(rows): p, s, zz = a + back * n * D / rows, b + back * n * D / rows, z + n * .42; p2, s2_ = p + back * D / rows, s + back * D / rows; Q.append([[*p, zz], [*s, zz], [*s, zz + .42], [*p, zz + .42]]); Q2.append([[*p, zz + .42], [*s, zz + .42], [*s2_, zz + .42], [*p2, zz + .42]]); UV.append([(0, .125), (L / 8, .125), (L / 8, 0), (0, 0)])
    g.quads('Stand', 'SeatStand', Q + Q2, UV + UV); top = z + rows * .42; c = a + back * D, b + back * D; g.quads('Stand', 'PlainDark', [wallquad(c[1], c[0], z - 1.2, top + 1.0), wallquad(a, b, z - 1.4, z)], np.zeros((2, 4, 2)))
    for p0, p1, z0, z1 in ((a, b, z, z), (a, c[0], z + .4, top), (b, c[1], z + .4, top), (c[0], c[1], top, top)):
        L_ = np.linalg.norm(p1 - p0); m = max(int(L_ / 2.2), 1); [bar3(g, 'Rail', 'SteelPost', [*p0, z0 + q], [*p1, z1 + q], .045) for q in (.55, 1.05)]; [bar3(g, 'Rail', 'SteelPost', [*(p0 + (p1 - p0) * k / m), z0 + (z1 - z0) * k / m], [*(p0 + (p1 - p0) * k / m), z0 + (z1 - z0) * k / m + 1.05], .045) for k in range(m + 1)]
    for u, v in ((a, c[0]), (c[1], b)): g.add('Stand', 'PlainDark', [[*u, z - 1.2], [*v, z - 1.2], [*v, top if u is a else z], [*u, z if u is a else top]], [[0, 1, 2], [0, 2, 3], [2, 1, 0], [3, 2, 0]], np.zeros((4, 2)))


def marshals(c):
    """Where the game stands a hut's two marshals (crowds.ts: 2 m towards the lap, 1.1 m either side), and how far each is
    behind the nearest wall"""
    f = P[TREE.query(c)[1]] - c; f /= np.linalg.norm(f); m = np.array([c + f * 2 + np.array([f[1], -f[0]]) * 1.1 * k for k in (-1, 1)]); _, o, d, *_ = lap(m); walls = G.barrier_lines(); back = []
    for q, sg, dd in zip(m, np.sign(o), d): w = np.asarray(walls[0 if sg > 0 else 1]); e = w[np.argmin(np.hypot(*(w - q).T))]; back.append(dd - lap(e)[2][0] if np.hypot(*(e - q)) < 12 else 9.0)
    return f, m, np.array(back)


def hut(g, H, c):
    """A marshal hut at its mapped place, set back until its marshals stand behind the wall, on a level pad"""
    c0 = c.copy(); f, m, back = marshals(c)
    while back.min() < 1.1 and np.hypot(*(c - c0)) < 9: c = c - f * .2; f, m, back = marshals(c)
    z = float(H(m).max()); M.box(g, 'Hut', 'BarrierCap', [*(c + f * .5), z - 2.6], (4.4, 3.4, 2.6), f); M.box(g, 'Hut', 'Marshal_Hut', [*c, z], (2.3, 2.6, 2.6), f, (1, 1)); M.box(g, 'Hut', 'PlainDark', [*(c + f * 1.1), z + 1.25], (.12, 2.2, .9), f); M.box(g, 'Roof', 'RoofIron', [*c, z + 2.6], (3.0, 3.2, .12), f)
    return [round(float(v), 2) for v in (*c, np.hypot(*(c - c0)), back.min(), z - H(m).min())]


def mapped(g, H, k):
    """Buildings from OpenStreetMap footprints: houses with hipped roofs, sheds, tanks, huts, grandstands, the hotel"""
    huts = []
    n = {}; keepout = shapely.unary_union([k['reg'][q] for q in ('road', 'pit', 'apron', 'paved', 'gravel')]).buffer(1.5); shapely.prepare(keepout); pitb = shapely.Polygon([(40, 985), (172, 960), (345, 932), (372, 930), (376, 898), (340, 903), (168, 930), (40, 953)]); x0, y0, x1, y1 = G.BOUNDS
    for e in G.osm():
        t = e.get('tags', {}); gm = e.get('geometry')
        if 'building' not in t or not gm or len(gm) < 4: continue
        q = np.array([c1xy(p) for p in gm]); poly = shapely.Polygon(q).buffer(0)
        if poly.geom_type != 'Polygon' or poly.area < 3: continue
        c = np.array(poly.centroid.coords[0])
        if not (x0 + 20 < c[0] < x1 - 20 and y0 + 20 < c[1] < y1 - 20) or pitb.intersects(poly): continue
        nm = t.get('name', ''); a = poly.area; d = float(lap(c)[2][0]); kind = 'house'
        if nm.startswith('Marsh'):
            huts.append(hut(g, H, c)); n['hut'] = n.get('hut', 0) + 1; continue
        if keepout.intersects(poly):
            poly = poly.difference(keepout); 
            if poly.geom_type != 'Polygon' or poly.area < .5 * a: continue
        if t.get('building') == 'grandstand': stand(g, H, poly); n['stand'] = n.get('stand', 0) + 1; continue
        if t.get('man_made') == 'storage_tank': r = np.sqrt(a / np.pi); poly = shapely.Point(*c).buffer(r, quad_segs=4); z = extrude(g, H, poly, 3.2 if r > 2 else 2.2, 'RoofIronGreen', 3, 9); cap(g, poly, z, 'RoofIronGreen'); n['tank'] = n.get('tank', 0) + 1; continue
        if t.get('man_made') == 'tower': z = z_of(H, c); [M.box(g, 'Mast', 'SteelPost', [*(c + np.array(o)), z - 1], (.25, .25, 38), (1, 0)) for o in ((0, 0), (1.4, 0), (.7, 1.2))]; [M.box(g, 'Mast', 'SteelPost', [*(c + [.7, .4]), z + h], (2.2, 2.2, .15)) for h in range(3, 38, 4)]; n['mast'] = n.get('mast', 0) + 1; continue
        rect = a / shapely.minimum_rotated_rectangle(poly).area; lv = t.get('building:levels'); r = rng.random()
        if 'Rydges' in nm: z = extrude(g, H, poly, 13.6, 'Facade', 3.6, 3.4, 2 / 3 + .004, .996, v0=.01, v1=.99); cap(g, poly, z - .3, 'PlainWhite'); kind = 'hotel'
        elif a < 14 or 'Toilet' in nm or 'Shower' in nm: z = extrude(g, H, poly, 2.5, 'RoofIronGreen' if r < .5 else 'RoofIron', 3, 3); gable(g, poly, z, 'RoofIron', .2, .2, False); kind = 'shed'
        elif a > 420 or t.get('building') in ('roof', 'service', 'industrial', 'shed', 'warehouse') or (c[1] > 560 and c[0] < 420 and c[0] > -30):
            hh = 5.6 if a > 420 else 3.6; z = extrude(g, H, poly, hh, ['RoofIron', 'PlainWhite', 'RoofIronDark', 'RoofIronGreen'][int(r * 4)], 3, 3.2); (gable(g, poly, z, 'RoofIron' if r < .6 else 'RoofIronDark', .2, .5, False) if rect > .8 else cap(g, poly.buffer(.4, join_style='mitre'), z, 'RoofIron')); kind = 'big shed'
        else:
            w = int(r * 3); hh = 3.0 * (2 if lv == '2' or rng.random() < .12 else 1); z = extrude(g, H, poly, hh, 'HouseWallsLit' if rng.random() < .45 else 'HouseWalls', 3.4, 3.0, w / 3 + .004, (w + 1) / 3 - .004); mat = ['RoofTiles', 'RoofIronDark', 'RoofTiles', 'RoofIron', 'RoofIronGreen'][int(rng.random() * 5)]
            if rect > .72: gable(g, poly, z, mat, .46, .55, rng.random() < .75)
            else:                                                             # an L or T: a hip over each wing
                br = shapely.minimum_rotated_rectangle(poly); q4 = np.array(br.exterior.coords)[:4]; m = (q4[0] + q4[2]) / 2; ax = q4[1] - q4[0]; ax /= np.linalg.norm(ax); cut = shapely.LineString([m - ax * 60, m + ax * 60]); done = 0
                for piece in split(poly, cut).geoms:
                    if piece.area > 12: gable(g, piece, z, mat, .46, .5, True); done += 1
                if not done: cap(g, poly, z, mat)
        n[kind] = n.get(kind, 0) + 1
    poles = np.array([c1xy({'lon': e['lon'], 'lat': e['lat']}) for e in G.osm() if e.get('tags', {}).get('power') == 'pole']); d = lap(poles)[2]; poles = poles[(d > 1.2) & (poles[:, 0] > x0) & (poles[:, 0] < x1) & (poles[:, 1] > y0) & (poles[:, 1] < y1)]; zz = H(poles)
    for p, z in zip(poles, zz): M.box(g, 'PolesTimber', 'TimberPole', [*p, z - .5], (.28, .28, 10.5), (1, .3)); M.box(g, 'PolesTimber', 'TimberPole', [*p, z + 9.2], (2.0, .1, .12), (1, .3))
    n['poles'] = len(poles)
    scr = [c1xy({'lon': e['lon'], 'lat': e['lat']}) for e in G.osm() if e.get('tags', {}).get('man_made') == 'video_wall']
    for i, c in enumerate(scr):
        c = np.array(c); 
        if lap(c)[2][0] < 9: continue
        i_ = TREE.query(c)[1]; f = P[i_] - c; f /= np.linalg.norm(f); right = np.array([-f[1], f[0]]); z = z_of(H, c); M.box(g, 'Screen', 'PlainDark', [*c, z + 2.4], (.5, 9.2, 4.9), f); panel(g, 'big ' + 'OJSAKBLG'[i % 8], c + f * .27, right, 8.8, 4.4, z + 2.65, mat='Screens', back=False); [M.box(g, 'Posts', 'SteelPost', [*(c + right * o), z - .4], (.3, .3, 3), f) for o in (-3, 3)]
    c = strip(5992, 21.0)[0]; i = TREE.query(c)[1]; f = P[i] - c; f /= np.linalg.norm(f); right = np.array([-f[1], f[0]]); z = z_of(H, c)            # Sada's Bakery: a stall behind the fence on Pit Straight
    M.box(g, 'Building', 'PlainWhite', [*c, z - .3], (4, 8, 3.3), f); M.box(g, 'Building', 'PlainDark', [*(c + f * 1.98), z + 1.1], (.1, 5.6, 1.2), f); M.box(g, 'Roof', 'RoofTiles', [*(c + f * .9), z + 2.95], (6.4, 8.8, .16), f, (2, 3)); panel(g, 'J', c + f * 2.1, right, 7.6, 1.9, z + 3.1)
    json.dump(huts, open(f'{ROOT}/export/v2/huts.json', 'w')); h = np.array(huts); print('huts: moved back %.1f m at most (%d of %d), marshals at least %.1f m behind the wall' % (h[:, 2].max(), (h[:, 2] > 0).sum(), len(h), h[:, 3].min()), 'worst ground step', h[:, 4].max(), [q for q in huts if q[3] < 1.1]); return n


import centreline as _c
c1xy = lambda p: np.array(_c.xy(p['lon'], p['lat']))


def startlights(g, H):
    """A mast and arm where the game hangs its five start lamps (14 m past the line, 2.2 m right of the centre, 5.75 m up)"""
    i = TREE.query(START_XY + T[TREE.query(START_XY)[1]] * 12.65)[1]; c, r, f = P[i], R[i], T[i]; z = Z[i]; q = c + r * 8.7; zq = z_of(H, q)
    M.box(g, 'Posts', 'SteelPost', [*q, zq - .4], (.28, .28, z - zq + 7.0), f); [M.box(g, 'Posts', 'SteelPost', [*(c + r * 4.6), z + h], (.14, 8.4, .14), f) for h in (6.18, 6.46)]
    M.box(g, 'Posts', 'PlainDark', [*(c + r * 2.2), z + 5.38], (.5, 3.4, .74), f)


def build(g, H, W, k):
    startlights(g, H); pits(g, H); overhead(g, H); trackside(g, H, W); letters(g, H); print('buildings', mapped(g, H, k))
