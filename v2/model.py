"""The circuit as one GLB for LibreCorsa's importer: ground, paint, kerbs and barriers here; buildings and furniture in
props.py. Everything stands on ground.Height, so nothing floats or sinks."""
import json, os, pickle, sys, time
import numpy as np
import shapely
from geo import *
import ground as G
from ground import P, R, T, Z, HW, N, TR, lap, s2, TREE
from glb import Glb
t0 = time.time(); TEX = f'{ROOT}/export/v2/tex'
W_ROW = json.load(open(f'{TEX}/walls.json')); NR = 16
up = lambda V, h: np.c_[V[:, :2], V[:, 2] + h]


def load():
    d = np.load(f'{ROOT}/export/v2/ground.npz'); sys.modules['__main__'].Height = G.Height; k = pickle.load(open(f'{ROOT}/export/v2/ground.pkl', 'rb')); return d, k


def materials(g):
    mean = json.load(open(f'{TEX}/grass.json'))['mean']
    g.material('AsphaltRoad', 'asphalt_road.jpg', rough=.93); g.material('AsphaltSide', 'asphalt_side.jpg', rough=.94); g.material('AsphaltPit', 'asphalt_side.jpg', (.86, .86, .87), .93); g.material('ConcreteApron', 'render.jpg', (.80, .79, .76), .9)
    g.material('KerbPaint', 'kerb.jpg', rough=.62, nor='kerb_nor.jpg'); g.material('Paint_rubber', 'rubber.png', rough=.78, blend=.98, extras={'depthOffset': -1}); g.material('GravelSand', 'sand.jpg', rough=.98, nor='sand_nor.jpg'); g.material('GrassSite', 'grass_site.jpg', rough=1.0, detail='grass_detail.jpg', extras={'groundDetail': {'tileM': 3.2, 'mean': mean}})
    g.material('TerrainFarGrass', 'grass_far.jpg', rough=1.0); g.material('GroundRock', 'cliff.jpg', rough=1.0, nor='cliff_nor.jpg'); g.material('PaintWhite', color=(.80, .80, .77), rough=.6, extras={'depthOffset': -2}); g.material('PaintYellow', color=(.80, .58, .07), rough=.6, extras={'depthOffset': -2}); g.material('PaintRed', color=(.50, .05, .04), rough=.65, extras={'depthOffset': -2})
    g.material('BarrierPanelsA', 'walls_a.jpg', rough=.66, nor='walls_nor.jpg'); g.material('BarrierPanelsB', 'walls_b.jpg', rough=.66, nor='walls_nor.jpg'); g.material('BarrierCap', 'render.jpg', (.74, .73, .70), .92, nor='render_nor.jpg'); g.material('ArmcoSteel', 'armco.jpg', (.80, .82, .84), .5, .6); g.material('FrameAlu', color=(.62, .64, .66), rough=.42, metal=.6); g.material('SteelPost', color=(.42, .44, .46), rough=.55, metal=.6)
    g.material('FenceMesh', 'fence.png', rough=.6, metal=.4, alpha=.35, double=True); g.material('TyreStack', 'tyres.jpg', rough=.9, nor='tyres_nor.jpg'); g.material('BeltWhite', color=(.78, .78, .75), rough=.7); g.material('BeltBlue', color=(.05, .14, .42), rough=.7)
    g.material('Boards', 'boards.jpg', rough=.55, nor='vinyl_nor.jpg'); g.material('Hoardings', 'hoardings.jpg', rough=.5, nor='vinyl_nor.jpg', glow=('hoardings.jpg', .02, .55)); g.material('Screens', 'hoardings.jpg', rough=.35, glow=('hoardings.jpg', .55, 1.5)); g.material('Garages', 'garages.jpg', (.62, .62, .62), .6, glow=('garages.jpg', .22, 1.0)); g.material('Facade', 'facade.jpg', rough=.45, glow=('facade_lit.jpg', 0, .9)); g.material('PlainWhite', 'render.jpg', (1, 1, 1), .8, nor='render_nor.jpg'); g.material('PlainDark', color=(.045, .047, .052), rough=.7); g.material('PlainRed', color=(.50, .03, .03), rough=.6); g.material('PlainGreen', color=(.42, .50, .42), rough=.8)
    g.material('Glass', color=(.05, .08, .10), rough=.12, metal=.3); g.material('HouseWalls', 'house.png', rough=.85); g.material('HouseWallsLit', 'house.png', rough=.85, glow=('house_lit.jpg', 0, 1.3)); g.material('RoofTiles', 'tiles.jpg', rough=.85, nor='tiles_nor.jpg'); g.material('RoofIron', 'iron.jpg', rough=.55, metal=.25, nor='iron_nor.jpg'); g.material('RoofIronDark', 'iron.jpg', (.34, .37, .40), .55, .25); g.material('RoofIronGreen', 'iron.jpg', (.42, .54, .46), .6, .2)
    g.material('SeatStand', 'seats.png', rough=.8); g.material('TimberPole', 'bark.jpg', (.62, .54, .46), .95); g.material('LampGlow', color=(.9, .9, .85), rough=.4, glow=(None, .1, 6, (1, .95, .86))); g.material('Marshal_Hut', 'iron.jpg', (.60, .70, .62), .7); g.material('MarshalOrange', color=(.85, .27, .03), rough=.7); g.material('LettersWhite', color=(.86, .86, .82), rough=.95, extras={'depthOffset': -2})


def ground(g, d, H, ks):
    V, Nn, tri, who = d['V'], d['N'], d['tri'], d['who']; x0, y0, x1, y1 = G.BOUNDS; xy = V[:, :2]; site = np.c_[(xy[:, 0] - x0) / (x1 - x0), (y1 - xy[:, 1]) / (y1 - y0)]
    cen = V[tri].mean(1); s, o, dd, *_ = lap(cen[:, :2]); up_ = Nn[tri].mean(1)[:, 2]; s1 = TR['s1'][s.astype(int) % N]
    zone = np.zeros(len(tri), bool)
    for sg, a, b, h, kind in S.BANKS:
        if kind == 'rock': zone |= (who == 'grass') & (np.sign(o) == sg) & (s1 > a - 15) & (s1 < b + 15) & (dd < 24)
    near = dd < 42
    for m, name, mat, uv in ((who == 'pit', 'PitLane', 'AsphaltPit', xy / 5.0), (who == 'apron', 'PitLane.900', 'ConcreteApron', xy / 4.0), (who == 'paved', 'Runoff', 'AsphaltSide', xy / 5.0), (who == 'svc', 'Byroad', 'AsphaltSide', xy / 5.0), (who == 'gravel', 'Gravel', 'GravelSand', xy / 4.0),
                             ((who == 'grass') & near & ~zone, 'Grass', 'GrassSite', site), ((who == 'grass') & ~near & ~zone, 'Terrain', 'GrassSite', site)):
        g.add(name, mat, V, tri[m], uv, Nn)
    # the cut banks: each triangle in small pieces on the same plane, rock where the slope is steep, so the edge between rock
    # and grass wanders instead of following the triangles
    t = tri[zone]; K = 4; ij = [(a, b) for a in range(K + 1) for b in range(K + 1 - a)]; at = {q: n for n, q in enumerate(ij)}; bc = np.array([(K - a - b, a, b) for a, b in ij]) / K; mix = lambda A: np.einsum('pk,tkc->tpc', bc, A[t]); Vs, Ns = mix(V), mix(Nn); Ns /= np.linalg.norm(Ns, axis=2, keepdims=True)
    F1 = np.array([(at[a, b], at[a + 1, b], at[a, b + 1]) for a in range(K) for b in range(K - a)] + [(at[a + 1, b], at[a + 1, b + 1], at[a, b + 1]) for a in range(K) for b in range(K - 1 - a)]); M = len(ij); Vs, Ns = Vs.reshape(-1, 3), Ns.reshape(-1, 3); F2 = (F1[None] + np.arange(len(t))[:, None, None] * M).reshape(-1, 3); c = Vs[F2].mean(1); up2 = Ns[F2].mean(1)[:, 2]; ddv = lap(Vs[:, :2]); wob = .5 * np.sin(c[:, 0] * .55 + 2.1 * np.sin(c[:, 1] * .31)) + .3 * np.sin(c[:, 1] * 1.3 + 1.7 * np.sin(c[:, 0] * .9)) + .2 * np.sin(c[:, 0] * 3.1 + c[:, 1] * 2.3)
    rock = (up2 < .885 + .035 * wob) & (ddv[2][F2].mean(1) < 19); s2_ = np.c_[(Vs[:, 0] - x0) / (x1 - x0), (y1 - Vs[:, 1]) / (y1 - y0)]; g.add('Grass', 'GrassSite', Vs, F2[~rock], s2_, Ns); g.add('Grass.900', 'GroundRock', Vs, F2[rock], np.c_[ddv[0] / 7.5, Vs[:, 2] / 6 + ddv[2] / 14], Ns); print('banks:', len(t), 'triangles in', len(F2), 'pieces,', int(rock.sum()), 'rock')
    # the road: 1 m rows between the painted lines, its edges the same points the ground uses
    C = 7; u = np.linspace(-1, 1, C); i = np.arange(N + 1) % N; Q = P[i][:, None] + R[i][:, None] * (HW[i][:, None] * u)[..., None]; flat = Q.reshape(-1, 2); z = H(flat); nn = H.normal(flat)
    k = np.arange(N)[:, None] * C + np.arange(C - 1); F = np.concatenate([np.stack([k, k + 1, k + C + 1], -1).reshape(-1, 3), np.stack([k, k + C + 1, k + C], -1).reshape(-1, 3)])
    g.add('Road', 'AsphaltRoad', np.c_[flat, z], F, np.c_[np.tile((u + 1) / 2, N + 1), np.repeat(np.arange(N + 1) / N * round(N / 48), C)], nn)
    # kerbs: a shallow ramp, blocks where the photos have them
    for q in ks:
        t = np.unique(np.r_[np.arange(q['n'] + 1), q['cuts']].round(3)); i0 = np.floor(t).astype(int); f = (t - i0)[:, None]; a = (q['i0'] + i0) % N; b = (a + 1) % N; lerp = lambda A: A[a] * (1 - f) + A[b] * f
        p, r, h = lerp(P), lerp(R), lerp(HW[:, None])[:, 0]; w = np.interp(t, np.arange(q['n'] + 1), q['w']); sg = q['side']; prof = [(0, 0), (.45, .022), (.93, .042), (1.0, .040), (1.0, -.08)]
        rows = []; 
        for fr, hh in prof: e = p + r * (sg * (h + w * fr))[:, None]; rows.append(np.c_[e, H(e) + hh * np.clip(w / .7, .15, 1)])
        X = np.stack(rows, 1); blk = np.interp(t, q['cuts'], np.arange(len(q['cuts']))) + (0 if q['firstRed'] else 1); vv = [.02, .45, .93, .97, .99]; uv = np.stack([np.c_[blk / 8, np.full(len(t), v)] for v in vv], 1); M = len(prof); k = np.arange(len(t) - 1)[:, None] * M + np.arange(M - 1); A, B, Cc, D = k, k + 1, k + M + 1, k + M
        F = np.concatenate([np.stack([A, B, Cc], -1).reshape(-1, 3), np.stack([A, Cc, D], -1).reshape(-1, 3)]); F = F if sg > 0 else F[:, ::-1]; g.add('Kerb', 'KerbPaint', X.reshape(-1, 3), F, uv.reshape(-1, 2))


def paint(g, H, mat, line, w, lift=.006, name='Paint'):
    """A painted line of width w along points (n,2), laid on the ground"""
    line = np.asarray(line, float); t = np.gradient(line, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; r = np.c_[t[:, 1], -t[:, 0]] * w / 2; a, b = line - r, line + r; A, B = np.c_[a, H(a) + lift], np.c_[b, H(b) + lift]
    g.quads(name, mat, np.stack([A[:-1], B[:-1], B[1:], A[1:]], 1), np.zeros((len(line) - 1, 4, 2)))


def lines(g, H, d):
    skip = [(sg, s2(a), s2(b)) for sg, a, b in S.PAINT_YELLOW + S.PAINT_DASH]; W = .13
    for sg in (-1, 1):
        e = P + R * (sg * (HW - W / 2))[:, None]; mask = np.ones(N, bool)
        for g_, a, b in skip:
            if g_ == sg: mask[a:b] = False
        run = np.where(mask)[0]
        for q in np.split(run, np.where(np.diff(run) > 1)[0] + 1): paint(g, H, 'PaintWhite', e[np.r_[q, (q[-1] + 1) % N]], W)
    for sg, a, b in S.PAINT_YELLOW: i = np.arange(s2(a), s2(b) + 1); paint(g, H, 'PaintYellow', P[i] + R[i] * (sg * (HW[i] - W / 2))[:, None], W)
    for sg, a, b in S.PAINT_DASH:
        for k in np.arange(s2(a), s2(b) - 2, 4): i = np.arange(k, k + 3); paint(g, H, 'PaintWhite', P[i] + R[i] * (sg * (HW[i] - W / 2))[:, None], W)
    for s, kind in S.LINES_X: i = s2(s); u = np.linspace(-HW[i], HW[i], 12)[:, None]; paint(g, H, 'PaintWhite', P[i] + R[i] * u, .30 if kind == 'start' else .2)
    boxes = []                                                                  # the grid: brackets two abreast every 12 m
    for k in range(31):
        i = s2(5963.2 - 12.0 * k)
        for o in (-3.1 - TR['off1'][i], 2.5 - TR['off1'][i]):
            c = P[i] + R[i] * o; t, r = T[i], R[i]; x = lambda a, b: np.array([c + t * a[0] + r * a[1], c + t * b[0] + r * b[1]])
            paint(g, H, 'PaintWhite', x((0, -1.15), (0, 1.15)), .13); [paint(g, H, 'PaintWhite', x((.06, q), (-.75, q)), .13) for q in (-1.1, 1.1)]
            if k < 14: boxes.append([[*(c + t * a + r * b), 0] for a, b in ((0, -1.15), (0, 1.15), (-5, 1.15), (-5, -1.15))])
    lane = d['lane'][:, :2]; fr = G.dense(G.FRONT, 1.0); n = np.array([.16, .987]); fr = fr[(fr[:, 0] > 44) & (fr[:, 0] < 366)]
    paint(g, H, 'PaintWhite', fr + n * 4.6, .12); paint(g, H, 'PaintYellow', fr + n * 8.4, .12)
    pit = []                                                                    # 28 garages: box lines square to the building
    for x in np.linspace(352, 62, 28):
        q = fr[np.abs(fr[:, 0] - x).argmin()]; t = np.array([-.987, .16]); pit.append((q + n * 3.0).tolist())
        for e in (-3.2, 3.2): paint(g, H, 'PaintWhite', np.array([q + t * e + n * .6, q + t * e + n * 4.6]), .1)
    for x in (369.7, 26.4):
        j = np.abs(lane[:, 0] - x) + (lane[:, 1] < 915) * 99; j = j.argmin(); t = lane[j + 1] - lane[j - 1]; t /= np.linalg.norm(t); r = np.array([t[1], -t[0]]); paint(g, H, 'PaintWhite', np.array([lane[j] - r * 4, lane[j], lane[j] + r * 4]), .25)
    for edge, lo in ((S.PIT_IN_L, 372), (S.PIT_IN_R, 380), (S.PIT_OUT_L, None), (S.PIT_OUT_R, None)):
        q = smooth(plan(*edge), 4); q = q[q[:, 0] > lo] if lo else q[(q[:, 0] < 30)]; dd = lap(q)[2]; q = q[dd > .45]
        if len(q) > 3: paint(g, H, 'PaintWhite', q, .12)
    q = np.array(S.PIT_STRIP[1]); t = np.arange(q[0, 0], q[-1, 0] + 1, 1.0); q = strip(t, np.interp(t, q[:, 0], q[:, 1]) + .25); paint(g, H, 'PaintWhite', q[lap(q)[2] > .15], .13)
    # the painted wedge between Conrod and the pit entry
    w = plan(*S.PIT_WEDGE); 
    for k in range(5):
        a, b = k / 5, (k + 1) / 5; q = np.array([w[0] * (1 - f) + w[3] * f for f in (a, b)] + [w[0] * 0 + (w[1] * (1 - f) + w[2] * f) * 0 for f in (b, a)])
    L, Rr = G.dense(w[:2], 1.0), G.dense(w[[3, 2]], 1.0); m = min(len(L), len(Rr)); L, Rr = L[np.linspace(0, len(L) - 1, 41).astype(int)], Rr[np.linspace(0, len(Rr) - 1, 41).astype(int)]
    for k in range(8): j = np.arange(k * 5, k * 5 + 6); A, B = L[j], Rr[j]; A3, B3 = np.c_[A, H(A) + .006], np.c_[B, H(B) + .006]; q = np.stack([A3[:-1], B3[:-1], B3[1:], A3[1:]], 1); c = np.cross(q[0, 1] - q[0, 0], q[0, 3] - q[0, 0])[2]; g.quads('Paint', 'PaintRed' if k % 2 == 0 else 'PaintWhite', q if c > 0 else q[:, ::-1], np.zeros((len(q), 4, 2)))
    for q in (((446.7, 869.8), (449.7, 860.8)), ((423.3, 893.6), (430, 884.7)), ((438.3, 882.7), (446.7, 877)), ((394, 914.5), (402.5, 908.5))):        # the pit road's own small kerbs
        a = G.dense(q, 2.0); [paint(g, H, 'PaintRed' if k % 2 else 'PaintWhite', a[k:k + 2], .55, .02) for k in range(len(a) - 1)]
    return boxes, pit


# ---------------------------------------------------------------- barriers
def tops(H, W): return H(W)


def ribbon(g, H, W, inward, keys, h=.98, thick=.36, sgn=1, name='Wall'):
    """A concrete barrier along W (points about 1 m apart); inward (n,2) = unit vectors towards the track; keys = panel
    row per segment; sgn turns the lettering so it reads from the track"""
    z = H(W); zb = np.minimum(z, H(W - inward * thick)) - .25; c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(W, axis=0), axis=1))] / 8 * sgn; A = W; B = W + inward * -.06; Cc = W - inward * thick
    top = z + h; q = lambda p, zz: np.c_[p, zz]; f0, f1 = q(A, z - .12), q(B, top); b1, b0 = q(Cc, top), q(Cc, zb); tab = np.array([W_ROW[k] for k in keys]); row = tab[:, 1]; v1, v0 = (row + .985) / NR, (row + .012) / NR
    Q = np.stack([f0[:-1], f0[1:], f1[1:], f1[:-1]], 1); UV = np.stack([np.c_[c[:-1], v1], np.c_[c[1:], v1], np.c_[c[1:], v0], np.c_[c[:-1], v0]], 1); face = np.cross(Q[:, 1] - Q[:, 0], Q[:, 3] - Q[:, 0])[:, :2]; bad = np.einsum('ij,ij->i', face, inward[:-1]) < 0
    Q[bad] = Q[bad][:, [1, 0, 3, 2]]; UV[bad] = UV[bad][:, [1, 0, 3, 2]]; [g.quads(name, 'BarrierPanels' + 'AB'[q_], Q[tab[:, 0] == q_], UV[tab[:, 0] == q_]) for q_ in (0, 1) if (tab[:, 0] == q_).any()]
    for a, b in ((f1, b1), (b1, b0)):
        Q = np.stack([a[:-1], a[1:], b[1:], b[:-1]], 1); nz = np.cross(Q[:, 1] - Q[:, 0], Q[:, 3] - Q[:, 0]); want = np.c_[-inward[:-1], np.full(len(Q), 2.0 if a is f1 else 0)]; bad = np.einsum('ij,ij->i', nz, want) < 0; Q[bad] = Q[bad][:, [1, 0, 3, 2]]; u = np.abs(c) * 2
        g.quads(name, 'BarrierCap', Q, np.stack([np.c_[u[:-1], 0 * v1], np.c_[u[1:], 0 * v1], np.c_[u[1:], 0 * v1 + .3], np.c_[u[:-1], 0 * v1 + .3]], 1))


def inward_of(W, side=None):
    t = np.gradient(W, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1), 1e-6)[:, None]; r = np.c_[t[:, 1], -t[:, 0]]
    if side is None: q = P[TREE.query(W)[1]] - W; side = np.where(np.einsum('ij,ij->i', q, r) > 0, 1, -1)
    return r * np.reshape(side, (-1, 1)) if np.ndim(side) else r * side


def panel_keys(sg, s1):
    k = np.full(len(s1), 'grey', dtype=object)
    for side, a, b, bg, sp in S.PANELS:
        if side == sg: k[(s1 >= a) & (s1 < b)] = sp or bg
    return k


def armco(g, H, W, inward, name='Wall'):
    """Two W-beams on posts"""
    z = H(W); c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(W, axis=0), axis=1))] / 2
    for b in (.32, .72):
        prof = [(0, 0), (.07, .08), (0, .155), (.07, .23), (0, .31)]; pts = [np.c_[W + inward * a, z + b + h] for a, h in prof]
        for k, (a, bb) in enumerate(zip(pts, pts[1:])):
            Q = np.stack([a[:-1], a[1:], bb[1:], bb[:-1]], 1); n = np.cross(Q[:, 1] - Q[:, 0], Q[:, 3] - Q[:, 0])[:, :2]; bad = np.einsum('ij,ij->i', n, inward[:-1]) < 0; Q[bad] = Q[bad][:, [1, 0, 3, 2]]; g.quads(name, 'ArmcoSteel', Q, np.stack([np.c_[c[:-1], c[1:] * 0 + (k + 1) / 4], np.c_[c[1:], c[1:] * 0 + (k + 1) / 4], np.c_[c[1:], c[1:] * 0 + k / 4], np.c_[c[:-1], c[1:] * 0 + k / 4]], 1))
    for k in range(0, len(W), 2): box(g, 'Posts', 'SteelPost', [*(W[k] - inward[k] * .08), z[k] - .3], (.1, .1, 1.4), inward[k])


def box(g, name, mat, base, size, fwd=(1, 0), uv=(1, 1), top=True):
    """A box on its base centre: size (along fwd, across, up)"""
    f = np.array([fwd[0], fwd[1], 0.0]); f /= np.linalg.norm(f); s = np.array([f[1], -f[0], 0]); u = np.array([0, 0, 1.0]); b = np.array(base, float); l, w, h = size; c = lambda i, j, k: b + f * l / 2 * i + s * w / 2 * j + u * h * k
    Q = [[c(1, 1, 0), c(1, -1, 0), c(1, -1, 1), c(1, 1, 1)], [c(-1, -1, 0), c(-1, 1, 0), c(-1, 1, 1), c(-1, -1, 1)], [c(-1, 1, 0), c(1, 1, 0), c(1, 1, 1), c(-1, 1, 1)], [c(1, -1, 0), c(-1, -1, 0), c(-1, -1, 1), c(1, -1, 1)]]
    if top: Q += [[c(-1, 1, 1), c(1, 1, 1), c(1, -1, 1), c(-1, -1, 1)], [c(1, 1, 0), c(-1, 1, 0), c(-1, -1, 0), c(1, -1, 0)]]
    g.quads(name, mat, Q, [[(0, uv[1]), (uv[0], uv[1]), (uv[0], 0), (0, 0)]] * len(Q))


def tyre_row(g, H, W, inward, belt='', name='Wall.tyres'):
    """Stacks of five tyres side by side (0.62 m wide, 1.05 m high), faced as half drums"""
    W = G.dense(W, .62); inward = inward_of(W, None) if inward is None else inward; z = H(W); t = np.gradient(W, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; A = np.linspace(0, np.pi, 6); Q, UV = [], []; h = 1.05; ring = [W + t * (.31 * np.cos(a)) + inward * (.31 * np.sin(a)) for a in A]
    for k in range(5):
        a, b = ring[k], ring[k + 1]; q = np.stack([np.c_[a, z - .05], np.c_[b, z - .05], np.c_[b, z + h], np.c_[a, z + h]], 1); n = np.cross(q[:, 1] - q[:, 0], q[:, 3] - q[:, 0])[:, :2]; bad = np.einsum('ij,ij->i', n, inward) < 0; q[bad] = q[bad][:, [1, 0, 3, 2]]; Q.append(q); UV.append(np.tile([[k / 5, 1], [(k + 1) / 5, 1], [(k + 1) / 5, 0], [k / 5, 0]], (len(W), 1, 1)))
    c = np.c_[W, z + h - .02]; e = np.c_[W - inward * .3, z + h - .02]
    for k in range(5): a, b = np.c_[ring[k], z + h], np.c_[ring[k + 1], z + h]; q = np.stack([c, a, b, c], 1); n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])[:, 2] < 0; q[n] = q[n][:, [0, 2, 1, 3]]; Q.append(q); UV.append(np.tile([[.5, .3], [.1, .1], [.2, .1], [.5, .3]], (len(W), 1, 1)))
    g.quads(name, 'TyreStack', np.concatenate(Q), np.concatenate(UV))
    if belt:
        a = W + inward * .335; q = np.stack([np.c_[a[:-1], z[:-1] + .40], np.c_[a[1:], z[1:] + .40], np.c_[a[1:], z[1:] + .72], np.c_[a[:-1], z[:-1] + .72]], 1); n = np.cross(q[:, 1] - q[:, 0], q[:, 3] - q[:, 0])[:, :2]; bad = np.einsum('ij,ij->i', n, inward[:-1]) < 0; q[bad] = q[bad][:, [1, 0, 3, 2]]; g.quads(name, 'BeltWhite' if belt == 'w' else 'BeltBlue', q, np.zeros((len(q), 4, 2)))


def fence(g, H, W, inward, h=2.6, back=.55, base=0.0):
    F = W - inward * back; z = H(F) + base; c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(F, axis=0), axis=1))]; a = np.c_[F, z + .1]; b = np.c_[F + inward * .0, z + h]; g.quads('Fence', 'FenceMesh', np.stack([a[:-1], a[1:], b[1:], b[:-1]], 1), np.stack([np.c_[c[:-1], 0 * c[1:] + h], np.c_[c[1:], 0 * c[1:] + h], np.c_[c[1:], 0 * c[1:]], np.c_[c[:-1], 0 * c[1:]]], 1) / .8)
    for k in range(0, len(F), 4): box(g, 'Posts', 'SteelPost', [*F[k], z[k] - .4], (.07, .07, h + .45), inward[k])


def barriers(g, H, d):
    out = {}
    for sg, W in ((1, d['wallR'][:, :2]), (-1, d['wallL'][:, :2])):
        s, o, dd, *_ = lap(W); s1 = TR['s1'][s.astype(int) % N]; inw = inward_of(W, None)
        i = s.astype(int) % N; close = dd < 7; inw[close] = -R[i[close]] * sg; keys = panel_keys(sg, s1); gate = np.zeros(len(W), bool)
        for q, sm, reach, w in S.MOUTHS:
            if q == sg: gate |= (np.abs(s1 - sm) < w / 2 + .8) & (dd < 16)
        out[sg] = (W, inw, s1, dd); seg = np.arange(len(W) - 1) if sg < 0 else np.arange(len(W)); cl = np.r_[np.arange(len(W)), 0] if sg > 0 else np.arange(len(W)); gg = gate[cl[:-1]] & gate[cl[1:]]
        for val in (False, True):
            run = np.where(gg == val)[0]
            for q in np.split(run, np.where(np.diff(run) > 1)[0] + 1):
                if not len(q): continue
                j = cl[np.r_[q, q[-1] + 1]]
                if val: armco(g, H, W[j], inw[j])
                else: ribbon(g, H, W[j], inw[j], keys[j[:-1]], sgn=-sg)
        for q, a, b, kind in S.FENCES:
            if q != sg: continue
            m = np.where((s1 >= a) & (s1 <= b) & (dd < 20))[0]
            for r in np.split(m, np.where(np.diff(m) > 1)[0] + 1):
                if len(r) > 4: fence(g, H, W[r], inw[r], 3.4 if kind == 'high' else 2.8)
        for q, a, b, belt in S.TYRES:
            if q != sg: continue
            m = np.where((s1 >= a) & (s1 <= b) & (dd < 20))[0]
            if len(m) > 2: tyre_row(g, H, W[m] + inw[m] * .40, None, belt)
    pw = np.array(S.PIT_WALL, float); t = np.arange(pw[0, 0], pw[-1, 0] + .5); W = strip(t, np.interp(t, pw[:, 0], pw[:, 1])); W = G.clear(W, -1, .5); W = np.vstack([W, smooth(plan(*S.PIT_WALL_END), 2)[2:]]); inw = inward_of(W, None); s1 = TR['s1'][lap(W)[0].astype(int) % N]
    ribbon(g, H, W, inw, panel_keys(-1, s1)[:-1], h=1.05, sgn=1); fence(g, H, W[14:-30], inw[14:-30], 2.7, .3)
    W = smooth(plan(*S.PIT_EXIT_BANK), 2); c = np.array([5.0, 985.0]); ribbon(g, H, W, inward_of(W, None), ['V'] * (len(W) - 1), h=.8)
    for name, q in S.TYRES_PLAN: W = smooth(plan(name, q), 1.2); inw = inward_of(W, None); tyre_row(g, H, W + inw * .42, None, 'b' if name == 'hell' else ('w' if name == 'murray' else ''))
    return out


def helpers(g, H, d):
    g.lines('Track_Centreline', np.c_[P, Z + .5], True); g.lines('Track_PitLane', up(d['lane'], .3), False); i = s2(5974.5); t = T[i]; f = np.array([t[0], 0, -t[1]]); u = np.array([0, 1.0, 0]); x = np.cross(f, u); p = [P[i, 0], Z[i] + 1, -P[i, 1]]
    g.node(name='Track_Start', matrix=[*map(float, x), 0, *map(float, f), 0, *map(float, np.cross(x, f)), 0, *map(float, p), 1])


def far(g):
    """The land out to the horizon (scripts/farterrain.py), cut away under the detailed ground"""
    t = json.load(open(f'{ROOT}/export/farterrain.json')); nx, ny, st = t['nx'], t['ny'], t['step']; z = np.array(t['z']); X, Y = np.meshgrid(t['x0'] + np.arange(nx) * st, t['y0'] + np.arange(ny) * st); a, b, c, e = G.BOUNDS; inn = (X > a + st * .5) & (X < c - st * .5) & (Y > b + st * .5) & (Y < e - st * .5); i = np.arange(nx * ny).reshape(ny, nx); q = np.c_[i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()]
    cov = (inn[:-1, :-1] & inn[:-1, 1:] & inn[1:, 1:] & inn[1:, :-1]).ravel(); q = q[~cov]; g.add('TerrainFar', 'TerrainFarGrass', np.c_[X.ravel(), Y.ravel(), z - .6], np.vstack([q[:, :3], q[:, [0, 2, 3]]]), np.c_[X.ravel(), Y.ravel()] / 900, tile=4000.0)


def main():
    d, k = load(); H = k['H']; g = Glb(TEX); materials(g); ground(g, d, H, k['ks']); boxes, pit = lines(g, H, d); import rubber; rubber.build(g, H, boxes, pit); W = barriers(g, H, d); print(f'track {time.time()-t0:.0f}s')
    far(g); import props; props.build(g, H, W, k); print(f'props {time.time()-t0:.0f}s'); helpers(g, H, d)
    o = f'{ROOT}/export/v2/bathurst.glb'; g.write(o); json.dump({'gridBoxes': [[[float(p[0]), float(H(np.array([p[:2]]))[0]), -float(p[1])] for p in b] for b in boxes], 'pitBoxes': [[p[0], float(H(np.array([p]))[0]), -p[1]] for p in pit]}, open(f'{ROOT}/export/v2/boxes.json', 'w')); print(f'done {time.time()-t0:.0f}s')


if __name__ == '__main__': main()
