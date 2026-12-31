"""Trees: gums, box trees, pines and scrub grown by rule, standing where the aerial imagery shows a canopy.
Writes the game's instanced scenery file (public/tracks/bathurst/scenery/foliage.glb): one node per 250 m tile, model
and level of detail."""
import io, json, os, sys, time
import numpy as np, shapely
from PIL import Image, ImageDraw, ImageFilter
from geo import *
import ground as G, model as M
from glb import Glb, gl
OUTT = f'{ROOT}/export/v2/tex'; LC = os.environ.get('LC', os.path.expanduser('~/Documents/librecorsa')) + '/public/tracks/bathurst'; t0 = time.time()


# ---------------------------------------------------------------- leaf cards: 4 cells of 512 px (gum, box, pine, scrub)
def leaf_cell(kind, seed, n=512):
    r = np.random.default_rng(seed); K = 2; im = Image.new('RGBA', (n * K, n * K), (0, 0, 0, 0)); d = ImageDraw.Draw(im); q = lambda *a: tuple(v * n * K for v in a)
    cols = {'gum': ((82, 80, 52), (106, 100, 68), (64, 64, 43), (122, 108, 76)), 'box': ((66, 72, 44), (86, 88, 56), (52, 58, 36)), 'pine': ((34, 46, 32), (46, 58, 38), (26, 36, 26)), 'scrub': ((78, 80, 52), (104, 98, 66), (62, 68, 44), (116, 102, 72))}[kind]
    def leaf(x, y, a, L, w, c):
        t = np.linspace(0, 1, 9); bend = .55 * r.choice((-1, 1)); ang = a + bend * t; dx = np.cumsum(np.cos(ang)) * L / 9; dy = np.cumsum(np.sin(ang)) * L / 9; wd = w * np.sin(np.pi * np.clip(t * .93 + .05, 0, 1)) ** .8; nx, ny = -np.sin(ang), np.cos(ang)
        p = [(x + a_ + n_ * v, y + b_ + m_ * v) for a_, b_, n_, m_, v in zip(dx, dy, nx, ny, wd)] + [(x + a_ - n_ * v, y + b_ - m_ * v) for a_, b_, n_, m_, v in reversed(list(zip(dx, dy, nx, ny, wd)))]; d.polygon([q(*v) for v in p], fill=(*c, 255)); d.line([q(x + a_, y + b_) for a_, b_ in zip(dx, dy)], fill=tuple(int(v * 1.16) for v in c) + (255,), width=2)
    if kind == 'pine':
        for k in range(26):
            x, y = r.uniform(.12, .88), r.uniform(.10, .82); a = r.uniform(.2, np.pi - .2); L = r.uniform(.10, .20); d.line([q(x, y), q(x + np.cos(a) * L, y + np.sin(a) * L)], fill=(70, 58, 44, 255), width=5)
            for s in np.linspace(0, 1, 13): [d.line([q(x + np.cos(a) * L * s, y + np.sin(a) * L * s), q(x + np.cos(a) * L * s + np.cos(a + e) * .058, y + np.sin(a) * L * s + np.sin(a + e) * .058)], fill=(*cols[r.integers(len(cols))], 255), width=5) for e in (-.75, .75, -.35, .35)]
    else:
        for k in range({'gum': 15, 'box': 20, 'scrub': 17}[kind]):                   # twigs from the middle outwards, leaves hanging off them
            a = r.uniform(0, 2 * np.pi); L = r.uniform(.16, .40); x, y = .5 + r.normal(0, .07), .44 + r.normal(0, .07); m = 7; px = [(x, y)]
            for s in range(m): a += r.normal(0, .16) + .10 * np.cos(a); x += np.cos(a) * L / m; y += np.sin(a) * L / m; px.append((x, y))
            d.line([q(*v) for v in px], fill=(98, 84, 64, 255), width=5)
            for (x, y) in px[1:]:
                for _ in range({'gum': 4, 'box': 5, 'scrub': 5}[kind]):
                    b = (np.pi / 2 + r.normal(0, .55)) if kind == 'gum' else r.uniform(0, 2 * np.pi); leaf(x + r.normal(0, .018), y + r.normal(0, .018), b, r.uniform(.085, .135) if kind == 'gum' else r.uniform(.05, .08), .0125 if kind == 'gum' else .017, cols[r.integers(len(cols))])
    im = im.resize((n, n), Image.LANCZOS); a = np.asarray(im).astype(float); al = a[..., 3:]; a[..., 3] *= (np.hypot(*(np.mgrid[0:n, 0:n] / n - .5)) < .495); fill = np.array(cols).mean(0); a[..., :3] = np.where(al > 8, a[..., :3], fill); return a.astype(np.uint8)


KINDS = ['gum', 'box', 'pine', 'scrub']


def leaves(): a = np.concatenate([leaf_cell(k, 10 + i) for i, k in enumerate(KINDS)], 1); Image.fromarray(a, 'RGBA').save(f'{OUTT}/leaves.webp', quality=88, alpha_quality=95); return a


# ---------------------------------------------------------------- growing
class Tree:
    def __init__(self): self.v, self.n, self.uv, self.f = [], [], [], []; self.cards = []          # wood; cards = (centre, right, up, normal, cell, shade)

    def tube(self, pts, r0, r1, k=6):
        pts = np.asarray(pts, float); m = len(pts); rad = np.linspace(r0, r1, m); t = np.gradient(pts, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; a = np.cross(t, [1.0, .02, .03]); a /= np.linalg.norm(a, axis=1)[:, None]; b = np.cross(t, a); th = np.linspace(0, 2 * np.pi, k + 1); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]; base = sum(map(len, self.v)); nn = a[:, None] * np.cos(th)[None, :, None] + b[:, None] * np.sin(th)[None, :, None]
        self.v.append((pts[:, None] + nn * rad[:, None, None]).reshape(-1, 3)); self.n.append(nn.reshape(-1, 3)); self.uv.append(np.stack(np.broadcast_arrays(th[None] / (2 * np.pi) * max(round(r0 * 5), 1), -L[:, None] / 2.2), -1).reshape(-1, 2)); i = (np.arange(m - 1)[:, None] * (k + 1) + np.arange(k)).ravel() + base; self.f.append(np.concatenate([np.c_[i, i + k + 2, i + 1], np.c_[i, i + k + 1, i + k + 2]]))

    def clump(self, r, c, rad, n, size, cell, crown, flat=.7, up=.35):
        for _ in range(n):
            q = r.normal(size=3); q /= np.linalg.norm(q); q *= rad * r.uniform(.35, 1.0); q[2] *= flat; p = c + q; nr = q / rad * .8 + r.normal(0, .55, 3) + [0, 0, .15]; nr /= np.linalg.norm(nr); rt = np.cross(nr, [0, 0, 1.0]); rt /= max(np.linalg.norm(rt), 1e-6); u = np.cross(rt, nr); s = size * r.uniform(.8, 1.25); sh = (p - crown); sh = sh / np.linalg.norm(sh) + [0, 0, up]; sh /= np.linalg.norm(sh); self.cards.append((p, rt * s / 2 * r.choice((-1, 1)), u * s / 2, sh, cell))


def limb(r, p, d, L, bend, n=6, lift=.12):
    out = [np.array(p, float)]; d = np.array(d, float); d /= np.linalg.norm(d)
    for _ in range(n): d = d + r.normal(0, bend, 3) + [0, 0, lift]; d /= np.linalg.norm(d); out.append(out[-1] + d * L / n)
    return np.array(out), d


def gum(seed, H=14.0, spread=1.0, dense=1.0):
    r = np.random.default_rng(seed); t = Tree(); tr, d = limb(r, (0, 0, -.4), (r.normal(0, .10), r.normal(0, .10), 1), H * r.uniform(.34, .46), .07, 6, .05); w = .021 * H; t.tube(tr, w * 1.35, w * .8, 8); crown = np.array([tr[-1][0], tr[-1][1], H * .62]); az = r.uniform(0, 6.28)
    for k in range(r.integers(4, 6)):
        az += 2 * np.pi / 4.6 + r.normal(0, .25); el = r.uniform(.55, 1.15); L = H * r.uniform(.30, .46); s = tr[-1 - r.integers(0, 3)]; b, e = limb(r, s, (np.cos(az) * np.cos(el) * spread, np.sin(az) * np.cos(el) * spread, np.sin(el)), L, .15, 6); t.tube(b, w * .62, w * .22, 6)
        for q in range(3):
            a2 = az + r.normal(0, .8); c, _ = limb(r, b[-1 - r.integers(0, 3)], (np.cos(a2), np.sin(a2), r.uniform(.15, .9)), H * r.uniform(.11, .2), .2, 4); t.tube(c, w * .22, w * .06, 4); t.clump(r, c[-1] + [0, 0, .1], H * r.uniform(.10, .14), int(9 * dense), H * .13, 0, crown)
        t.clump(r, b[-1] + [0, 0, .2], H * r.uniform(.11, .15), int(11 * dense), H * .135, 0, crown); t.clump(r, b[-3] + r.normal(0, .5, 3) + [0, 0, H * .06], H * .11, int(7 * dense), H * .13, 0, crown)
    return t


def boxtree(seed, H=10.0):
    r = np.random.default_rng(seed); t = Tree(); tr, _ = limb(r, (0, 0, -.4), (0, 0, 1), H * .4, .05, 4, .05); t.tube(tr, H * .026, H * .016, 7); crown = np.array([0, 0, H * .5])
    for k in range(9): a = k * 2.4; rr = H * .26 * np.sqrt((k + .5) / 9); c = np.array([np.cos(a) * rr, np.sin(a) * rr, H * (.80 - .34 * (rr / (H * .26)) ** 2 - .12 * (k % 2))]); t.tube(np.linspace(tr[-1], c, 4), H * .009, H * .003, 4); t.clump(r, c, H * .16, 15, H * .15, 1, crown, .85)
    return t


def pine(seed, H=16.0):
    r = np.random.default_rng(seed); t = Tree(); t.tube(np.array([[0, 0, -.4], [0, 0, H * .5], [0, 0, H * .97]]), H * .018, H * .003, 7)
    for z in np.linspace(.12, .96, 17):
        rad = H * .21 * (1 - z) ** .75 + .25
        for a in np.linspace(0, 6.28, max(int(10 * (1 - z)) + 4, 4), endpoint=False) + r.uniform(0, 3):
            o = np.array([np.cos(a), np.sin(a), 0]); p = o * rad * r.uniform(.5, .8) + [0, 0, z * H]; nr = o * .55 + [0, 0, .8] + r.normal(0, .15, 3); nr /= np.linalg.norm(nr); u = -(o - nr * np.dot(o, nr)); u /= np.linalg.norm(u); rt = np.cross(u, nr); s = rad * 1.35 + .5; sh = o + [0, 0, .5]; t.cards.append((p, rt * s / 2, u * s / 2, sh / np.linalg.norm(sh), 2))
    return t


def scrub(seed):
    r = np.random.default_rng(seed); t = Tree(); [t.clump(r, np.array([r.normal(0, .45), r.normal(0, .45), .55 + r.uniform(0, .5)]), .7, 6, 1.25, 3, np.array([0, 0, -.2]), .7, .6) for _ in range(3)]; t.tube(np.array([[0, 0, -.2], [.05, 0, .3], [.1, .05, .8]]), .05, .02, 4); return t


MODELS = {'gumA': (gum(3), 14, 0), 'gumB': (gum(8, 14, 1.25), 14, 0), 'gumC': (gum(21, 14, .8, 1.15), 14, 0), 'gumD': (gum(34, 14, 1.05, .8), 14, 0), 'box': (boxtree(5), 10, 1), 'pine': (pine(2), 16, 2), 'scrub': (scrub(4), 1.8, 3)}


def card_mesh(cards, scale=1.0):
    p, rt, u, sh = (np.array([c[k] for c in cards]) for k in range(4)); cell = np.array([c[4] for c in cards]); rt, u = rt * scale, u * scale; V = np.stack([p - rt - u, p + rt - u, p + rt + u, p - rt + u], 1).reshape(-1, 3); N_ = np.repeat(sh, 4, 0); uv = np.stack([np.stack([(cell + a) / 4, np.full(len(cell), float(b))], -1) for a, b in ((.004, 1), (.996, 1), (.996, 0), (.004, 0))], 1).reshape(-1, 2); i = np.arange(len(cards))[:, None] * 4; return V, N_, uv, np.vstack([i + [0, 1, 2], i + [0, 2, 3]])


def impostor(t, H, atlas, n=512):
    """The tree seen from the side, painted back to front from its own cards: colour, cut-out"""
    im = Image.new('RGBA', (n, n), (0, 0, 0, 0)); W = H * 1.12; X = lambda p: ((p[0] / W + .5) * n, (1 - (p[2] + .02 * H) / W) * n); items = []; V, F = np.vstack(t.v), np.vstack(t.f)
    for f in F[::1]: items.append((V[f][:, 1].mean(), 'w', V[f]))
    for c in t.cards: items.append((c[0][1], 'c', c))
    d = ImageDraw.Draw(im); sun = np.array([.45, -.55, .7])
    for _, k, o in sorted(items, key=lambda q: -q[0]):
        if k == 'w': d.polygon([X(p) for p in o], fill=(118, 106, 92, 255)); continue
        p, rt, u, sh, cell = o; w = max(int((abs(rt[0]) * 2 + abs(u[0]) * .8) / W * n), 5); h = max(int((abs(u[2]) * 2 + abs(rt[2]) * .8 + .15 * np.linalg.norm(u)) / W * n), 5); c = Image.fromarray(atlas[:, cell * 512:(cell + 1) * 512]).resize((w, h), Image.LANCZOS); b = .62 + .38 * np.clip(sh @ sun, -.3, 1); a = np.asarray(c).astype(float); a[..., :3] *= b; c = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)); x, y = X(p); im.alpha_composite(c, (int(np.clip(x - w / 2, 0, n - w)), int(np.clip(y - h / 2, 0, n - h))))
    a = np.asarray(im).astype(float); al = a[..., 3] > 40; mean = a[al][:, :3].mean(0) if al.any() else np.array([90, 100, 60]); a[~al, :3] = mean; return a.astype(np.uint8), W


def main():
    at = leaves(); g = Glb(OUTT); order = list(MODELS); sheets = []; Ws = {}
    for k in order: a, Ws[k] = impostor(MODELS[k][0], MODELS[k][1], at); sheets.append(a)
    sheets.append(np.zeros_like(sheets[0])); Image.fromarray(np.vstack([np.hstack(sheets[:4]), np.hstack(sheets[4:8])]), 'RGBA').save(f'{OUTT}/tree_far.webp', quality=88, alpha_quality=95)
    g.j['extensionsUsed'] = ['EXT_mesh_gpu_instancing', 'EXT_texture_webp']; g.j['extensionsRequired'] = ['EXT_mesh_gpu_instancing', 'EXT_texture_webp']
    def tex(f): g.j['images'].append({'name': f[:-5], 'mimeType': 'image/webp', 'bufferView': g.view(open(f'{OUTT}/{f}', 'rb').read())}); g.j['textures'].append({'sampler': 0, 'extensions': {'EXT_texture_webp': {'source': len(g.j['images']) - 1}}}); g.tex[f] = len(g.j['textures']) - 1
    Image.open(f'{OUTT}/bark.jpg').save(f'{OUTT}/bark.webp', quality=86); [tex(f) for f in ('leaves.webp', 'tree_far.webp', 'bark.webp')]
    g.material('Leaf_Gum', 'leaves.webp', rough=.9, alpha=.42, double=True, extras={'edgeFade': True}); g.material('Bark_Gum', 'bark.webp', rough=.95); g.material('Leaf_Far', 'tree_far.webp', rough=1.0, alpha=.40, double=True)
    def mesh(name, parts):
        pr = [{'attributes': {'POSITION': g.acc(gl(V).astype(np.float32), 'VEC3'), 'NORMAL': g.acc(gl(N_).astype(np.float32), 'VEC3'), 'TEXCOORD_0': g.acc(uv.astype(np.float32), 'VEC2')}, 'indices': g.acc(F.ravel().astype(np.uint32), 'SCALAR', 34963), 'material': g.mat[m]} for m, V, N_, uv, F in parts]; g.j['meshes'].append({'name': name, 'primitives': pr}); return len(g.j['meshes']) - 1, sum(len(p[4]) for p in parts)
    mid = {}; far_lo = {}
    for i, k in enumerate(order):
        t, H, _ = MODELS[k]; wood = ('Bark_Gum', np.vstack(t.v), np.vstack(t.n), np.vstack(t.uv), np.vstack(t.f)); m0, n0 = mesh(k + '_L0', [wood, ('Leaf_Gum', *card_mesh(t.cards))]); keep = t.cards[::3]; m1, n1 = mesh(k + '_L1', [('Bark_Gum', t.v[0], t.n[0], t.uv[0], t.f[0]), ('Leaf_Gum', *card_mesh(keep, 1.62))])
        w = Ws[k] / 2; x, y = i % 4, i // 4; u0, u1, v0, v1 = x / 4 + .002, (x + 1) / 4 - .002, y / 2 + .003, (y + 1) / 2 - .003; V, F, U, N_ = [], [], [], []
        for a in (0, np.pi / 2): c = np.array([np.cos(a), np.sin(a), 0]); b = len(V) * 1; V += [-c * w + [0, 0, -.02 * H], c * w + [0, 0, -.02 * H], c * w + [0, 0, 2 * w - .02 * H], -c * w + [0, 0, 2 * w - .02 * H]]; U += [(u0, v1), (u1, v1), (u1, v0), (u0, v0)]; N_ += [[*(-c[:2] * .3), .95], [*(c[:2] * .3), .95], [*(c[:2] * .3), .95], [*(-c[:2] * .3), .95]]; F += [[b, b + 1, b + 2], [b, b + 2, b + 3]]
        m2, n2 = mesh(k + '_L2', [('Leaf_Far', np.array(V), np.array(N_), np.array(U), np.array(F))]); mid[k] = (m0, m1, m2); far_lo[k] = (n0, n1, n2)
    print('triangles', far_lo)
    # where they stand
    d, kk = M.load(); H = kk['H']; reg = kk['reg']; sc = json.load(open(f'{ROOT}/export/scene.json'))['trees']; X = np.c_[sc['x'], sc['y']]; size = np.array(sc['size']); view = []
    for sg_, s_, o_, w_, *_ in S.HOARDINGS:                        # nothing grows between a billboard and the drivers it is for
        for back_ in (28, 60, 100): i_ = G.s2(s_ - back_); b_ = G.P[G.s2(s_)] + G.R[G.s2(s_)] * sg_ * (G.HW[G.s2(s_)] + abs(o_)); t_ = G.T[G.s2(s_)]; view.append(shapely.Polygon([b_ - t_ * w_ * .6 - G.R[G.s2(s_)] * w_ * .45, b_ + t_ * w_ * .6 + G.R[G.s2(s_)] * w_ * .45, G.P[i_]]).convex_hull.buffer(3.2))
    block = shapely.unary_union([reg[q] for q in ('road', 'pit', 'apron', 'kerb', 'paved', 'gravel', 'svc')]).buffer(1.5).union(shapely.unary_union(view)); shapely.prepare(block)
    x0, y0, x1, y1 = G.BOUNDS; r = np.random.default_rng(5); from scipy.spatial import cKDTree
    houses = [shapely.Polygon([c1xy(p) for p in e['geometry']]).buffer(1.8) for e in G.osm() if 'building' in e.get('tags', {}) and len(e.get('geometry') or []) > 3]; hs = shapely.unary_union([h for h in houses if h.is_valid] + [shapely.Polygon([(20, 985), (372, 930), (372, 895), (20, 950)])]); shapely.prepare(hs); walls = [cKDTree(d[k][:, :2]) for k in ('wallR', 'wallL')]
    hutt = cKDTree(np.array(json.load(open(f'{ROOT}/export/v2/huts.json')))[:, :2])
    def ok(p, gap=2.2): s, o, dd, *_ = G.lap(p); w = np.minimum(walls[0].query(p)[0], walls[1].query(p)[0]); return ~shapely.contains_xy(block, p[:, 0], p[:, 1]) & ~shapely.contains_xy(hs, p[:, 0], p[:, 1]) & (w > gap) & (hutt.query(p)[0] > 4.2) & (dd > 5.5) & (p[:, 0] > x0 + 4) & (p[:, 0] < x1 - 4) & (p[:, 1] > y0 + 4) & (p[:, 1] < y1 - 4)
    inside = shapely.contains_xy(shapely.Polygon(d['wallR'][:, :2]).buffer(0), X[:, 0], X[:, 1]); m = ok(X); print('mapped trees', len(X), 'kept', m.sum()); X, size = X[m], size[m]
    n = 5200; Q = np.c_[r.uniform(x0, x1, n * 6), r.uniform(y0, y1, n * 6)]; dl = G.lap(Q)[2]; near = cKDTree(X).query(Q)[0]; bush = ok(Q, 1.6) & (dl < 150) & (near < 14) & (Q[:, 1] < 560); Q = Q[bush][:n // 2]
    E = np.c_[r.uniform(x0, x1, 60000), r.uniform(y0, y1, 60000)]; dl, ne = G.lap(E)[2], cKDTree(X).query(E)[0]; E = E[ok(E, 3.0) & (dl < 95) & (ne > 4.5) & (ne < 10)]; take = []          # one mapped spot often stands for a whole clump: fill in beside the lap
    for p in E:
        if len(take) < 1300 and (not take or np.min(np.hypot(*(np.array(take) - p).T)) > 6.0): take.append(p)
    print('filled in', len(take)); X = np.vstack([X, take]); size = np.r_[size, r.uniform(.72, 1.15, len(take))]
    more = []
    for sg, a, b, d0, d1, step in S.WOODS:
        c = np.array([[r.uniform(a, b), r.uniform(d0, d1)] for _ in range(1500)]); i = np.array([G.s2(q) for q in c[:, 0]]); p = G.P[i] + G.R[i] * (sg * (G.HW[i] + c[:, 1]))[:, None]; p = p[ok(p, 2.6)]; have = cKDTree(X); kept = []
        for q in p:
            if have.query(q)[0] > step * .8 and (not kept or np.min(np.hypot(*(np.array(kept) - q).T)) > step): kept.append(q)
        more += kept
    print('woods', len(more)); X = np.vstack([X, more]); size = np.r_[size, r.uniform(.85, 1.3, len(more))]
    for sg, a, b, h, _ in S.BANKS:
        i = np.array([G.s2(q) for q in r.uniform(a - 10, b + 10, int((b - a) * .9))]); p = G.P[i] + G.R[i] * (sg * (G.HW[i] + r.uniform(6, 24, len(i))))[:, None]; Q = np.vstack([Q, p[ok(p, 1.8)]])
    kind = np.array(['gumA', 'gumB', 'gumC', 'gumD', 'box', 'pine'])[r.choice(6, len(X), p=[.23, .23, .20, .19, .13, .02])]; low = X[:, 1] > 560; kind[low & (r.random(len(X)) < .3)] = 'box'; kind[(X[:, 1] < -560) & (X[:, 0] > -60) & (r.random(len(X)) < .08)] = 'pine'
    pos = np.vstack([X, Q]); kinds = np.r_[kind, np.full(len(Q), 'scrub')]; sz = np.r_[np.clip(size * r.uniform(.78, 1.12, len(X)), .5, 1.45), r.uniform(.6, 1.5, len(Q))]; z = H(pos); off = np.array(json.load(open(f'{LC}/track_data.json'))['metadata']['modelOffset']); T3 = gl(np.c_[pos, z - .1]) + off; yaw = r.uniform(0, 2 * np.pi, len(pos)); tile = np.floor(pos / 250).astype(int); tot = 0
    ranges = {False: ((0, 62), (62, 210), (210, 2600)), True: ((0, 45), (45, 170), None)}; root = {'name': 'Bathurst_Foliage', 'children': [], 'extras': {'replaces': []}}; g.j['nodes'].append(root)
    for tk in np.unique(tile, axis=0):
        for k in order:
            i = np.where((tile == tk).all(1) & (kinds == k))[0]
            if not len(i): continue
            i = r.permutation(i); q = np.zeros((len(i), 4), np.float32); q[:, 1], q[:, 3] = np.sin(yaw[i] / 2), np.cos(yaw[i] / 2); s = np.repeat(sz[i][:, None], 3, 1) * np.c_[np.ones(len(i)), r.uniform(.9, 1.12, len(i)), np.ones(len(i))]; att = {'TRANSLATION': g.acc(T3[i].astype(np.float32), 'VEC3', None), 'ROTATION': g.acc(q, 'VEC4', None), 'SCALE': g.acc(s.astype(np.float32), 'VEC3', None)}; tot += len(i)
            for lv, rg in enumerate(ranges[k == 'scrub']):
                if rg is None: continue
                g.j['nodes'].append({'name': f'Foliage_{k}_{tk[0]}_{tk[1]}_L{lv}', 'mesh': mid[k][lv], 'extensions': {'EXT_mesh_gpu_instancing': {'attributes': att}}, 'extras': {'tile': f'{tk[0]}_{tk[1]}_{k}', 'level': lv, 'from': rg[0], 'until': rg[1], 'shadow': lv < 2, 'pool': True, 'fade': True}}); root['children'].append(len(g.j['nodes']) - 1)
    g.j['scenes'][0]['nodes'] = [0]; os.makedirs(f'{LC}/scenery', exist_ok=True); g.write(f'{LC}/scenery/foliage.glb'); print('instances', tot, f'{time.time()-t0:.0f}s')


import centreline as _c
c1xy = lambda p: _c.xy(p['lon'], p['lat'])
if __name__ == '__main__': main()
