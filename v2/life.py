"""Race weekend: the campgrounds on the mountain, parked cars, team transporters and awnings in the paddock, recovery
vehicles behind the openings in the walls, pit stands, tyres outside the garages and flags. A few small models, each placed
many times (EXT_mesh_gpu_instancing). Writes public/tracks/bathurst/scenery/life.glb"""
import io, json, os
import numpy as np, shapely
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from geo import *
import ground as G, model as M, survey as S
from glb import Glb, gl
from ground import P, R, T, N, HW, lap, s2, TREE
import centreline as _c
from tex import noise
LC = os.environ.get('LC', os.path.expanduser('~/Documents/librecorsa')) + '/public/tracks/bathurst'; TX = f'{ROOT}/export/v2/tex'; r = np.random.default_rng(1938)
SW = {k: i for i, k in enumerate('white silver charcoal red blue green tan yellow orange maroon navy teal cream glass black steel canvasW canvasB canvasG canvasO canvasT rubber wood tail'.split())}
CELL = {}


def sheet():
    """One 1024 px picture for everything: 24 swatches, a wheel, a caravan side, transporter sides, flags"""
    im = Image.new('RGB', (1024, 1024), (128, 128, 128)); d = ImageDraw.Draw(im); col = dict(white=(226, 227, 224), silver=(156, 160, 164), charcoal=(52, 55, 60), red=(168, 28, 30), blue=(30, 66, 142), green=(38, 84, 56), tan=(168, 146, 112), yellow=(232, 180, 28), orange=(222, 98, 24), maroon=(96, 24, 32), navy=(26, 34, 62), teal=(24, 126, 122), cream=(222, 210, 184), glass=(24, 32, 38), black=(20, 20, 22), steel=(138, 142, 146), canvasW=(232, 230, 222), canvasB=(38, 92, 164), canvasG=(56, 98, 64), canvasO=(206, 112, 40), canvasT=(152, 146, 122), rubber=(22, 22, 23), wood=(132, 100, 66), tail=(150, 18, 16))
    for k, i in SW.items():
        x, y = i % 12 * 64, i // 12 * 64; d.rectangle([x, y, x + 63, y + 63], fill=col[k]); CELL[k] = ((x + 8) / 1024, (y + 8) / 1024, (x + 56) / 1024, (y + 56) / 1024)
        if k == 'glass': [d.line([(x, y + q), (x + 63, y + q)], fill=tuple(int(c + (1 - q / 63) * 62) for c in col[k])) for q in range(64)]
        if k.startswith('canvas'): [d.line([(x + q, y), (x + q, y + 63)], fill=tuple(int(c * .9) for c in col[k]), width=1) for q in range(4, 64, 14)]
    x, y = 0, 128; d.rectangle([x, y, x + 127, y + 127], fill=(20, 20, 21)); d.ellipse([x + 2, y + 2, x + 125, y + 125], fill=(24, 24, 25)); d.ellipse([x + 26, y + 26, x + 101, y + 101], fill=(150, 153, 158)); [d.polygon([(x + 64 + 34 * np.cos(a + q), y + 64 + 34 * np.sin(a + q)) for q in (-.2, .2)] + [(x + 64 + 12 * np.cos(a), y + 64 + 12 * np.sin(a))], fill=(40, 41, 44)) for a in np.arange(5) * 2 * np.pi / 5]; d.ellipse([x + 54, y + 54, x + 73, y + 73], fill=(90, 92, 96)); CELL['wheel'] = (x / 1024, y / 1024, (x + 127) / 1024, (y + 127) / 1024)
    x, y = 128, 128; d.rectangle([x, y, x + 383, y + 127], fill=(228, 226, 218)); d.rectangle([x, y + 78, x + 383, y + 90], fill=(170, 60, 40)); d.rectangle([x, y + 93, x + 383, y + 97], fill=(200, 150, 80)); [d.rounded_rectangle([x + a, y + 24, x + b, y + 62], 6, fill=(40, 52, 60), outline=(180, 180, 176), width=3) for a, b in ((22, 100), (120, 190), (300, 362))]; d.rounded_rectangle([x + 222, y + 14, x + 276, y + 124], 5, outline=(150, 148, 140), width=3); d.rectangle([x + 236, y + 26, x + 262, y + 56], fill=(46, 58, 66)); CELL['van'] = (x / 1024, y / 1024, (x + 383) / 1024, (y + 127) / 1024)
    ban = Image.open(f'{ROOT}/art/out/banners.png').convert('RGB'); ix = json.load(open(f'{ROOT}/art/out/index.json'))['banners']
    for j, k in enumerate('AJDQSI'): i = ix.index(k); y = 256 + j * 128; im.paste(ban.crop((i % 2 * 1024, i // 2 * 256, i % 2 * 1024 + 1024, i // 2 * 256 + 256)).resize((512, 128), Image.LANCZOS), (0, y)); CELL['rig' + str(j)] = (1 / 1024, (y + 1) / 1024, 511 / 1024, (y + 127) / 1024)
    fl = [((196, 26, 32), (255, 255, 255)), ((24, 62, 150), (246, 206, 48)), ((14, 98, 58), (246, 206, 48)), ((79, 36, 130), (255, 207, 102)), ((20, 20, 22), (240, 240, 240))]
    for j, (a, b) in enumerate(fl):
        x, y = 512 + j % 2 * 256, 256 + j // 2 * 160; d.rectangle([x, y, x + 255, y + 159], fill=a)
        if j == 4: [d.rectangle([x + q * 32, y + w * 32, x + q * 32 + 31, y + w * 32 + 31], fill=b) for q in range(8) for w in range(5) if (q + w) % 2]
        elif j == 3: im.paste(ban.crop((ix.index('J') % 2 * 1024 + 130, ix.index('J') // 2 * 256 + 6, ix.index('J') % 2 * 1024 + 894, ix.index('J') // 2 * 256 + 240)).resize((250, 77), Image.LANCZOS), (x + 3, y + 40))
        elif j == 0: d.rectangle([x, y + 60, x + 255, y + 99], fill=b)
        elif j == 1: d.polygon([(x, y), (x + 90, y + 80), (x, y + 159)], fill=b)
        else: d.polygon([(x, y + 159), (x + 255, y), (x + 255, y + 50), (x + 80, y + 159)], fill=b)
        CELL['flag' + str(j)] = ((x + 1) / 1024, (y + 1) / 1024, (x + 255) / 1024, (y + 159) / 1024)
    a = np.asarray(im).astype(float) * (1 + .025 * noise(1024, 1024, (3, 3), 301))[..., None]; Image.fromarray(a.clip(0, 255).astype(np.uint8)).save(f'{TX}/life.webp', quality=88)


class Kit:
    """Quads with a cell of the sheet each"""
    def __init__(s): s.V, s.U = [], []
    def quad(s, q, cell, uv=((0, 1), (1, 1), (1, 0), (0, 0))): a, b, c, d = CELL[cell]; s.V.append(np.array(q, float)); s.U.append([(a + (c - a) * u, b + (d - b) * v) for u, v in uv])
    def box(s, c, size, cell, cells=None, yaw=0.0):
        l, w, h = np.array(size) / 2; x, y, z = c; co, si = np.cos(yaw), np.sin(yaw); p = lambda i, j, k: (x + l * i * co - w * j * si, y + l * i * si + w * j * co, z + h * (k + 1)); f = cells or {}
        for k, q in dict(right=[p(-1, -1, -1), p(1, -1, -1), p(1, -1, 1), p(-1, -1, 1)], left=[p(1, 1, -1), p(-1, 1, -1), p(-1, 1, 1), p(1, 1, 1)], front=[p(1, -1, -1), p(1, 1, -1), p(1, 1, 1), p(1, -1, 1)], back=[p(-1, 1, -1), p(-1, -1, -1), p(-1, -1, 1), p(-1, 1, 1)], top=[p(-1, -1, 1), p(1, -1, 1), p(1, 1, 1), p(-1, 1, 1)]).items(): s.quad(q, f.get(k, cell))
    def wheel(s, x, y, rad, w=.24, n=10):
        a = np.arange(n + 1) * 2 * np.pi / n; o = np.sign(y); c = np.c_[x + rad * np.cos(a), np.full(n + 1, y + o * w / 2), rad + rad * np.sin(a)]; i_ = c - [0, o * w, 0]; u = np.c_[.5 + .5 * np.cos(a), .5 - .5 * np.sin(a)]; m = np.array([x, y + o * w / 2, rad])
        for k in range(n): t = (c[k + 1], c[k]) if o > 0 else (c[k], c[k + 1]); uu = (u[k + 1], u[k]) if o > 0 else (u[k], u[k + 1]); s.quad([m, t[0], t[1], m], 'wheel', ((.5, .5), uu[0], uu[1], (.5, .5))); q = [i_[k], i_[k + 1], c[k + 1], c[k]]; s.quad(q if o < 0 else q[::-1], 'rubber')
    def done(s): V = np.concatenate(s.V); i = np.arange(len(s.V))[:, None] * 4; F = np.vstack([i + [0, 1, 2], i + [0, 2, 3]]); e = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1) > 1e-7; F = F[e]; n = np.zeros_like(V); f = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); [np.add.at(n, F[:, k], f) for k in range(3)]; return V, n / np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None], np.concatenate(s.U), F


def loft(k, st, body, w, glass='glass'):
    """A car body from stations (x, belt height, roof height, roof half width): lower sides, glass house, top"""
    for (x0_, b0, t0, q0), (x1_, b1, t1, q1) in zip(st, st[1:]):
        for e in (-1, 1):
            f = lambda a: a if e < 0 else a[::-1]; k.quad(f([(x0_, e * w * .96, .28), (x1_, e * w * .96, .28), (x1_, e * w, b1), (x0_, e * w, b0)]), body)
            if t0 > b0 + .02 or t1 > b1 + .02: k.quad(f([(x0_, e * w, b0), (x1_, e * w, b1), (x1_, e * q1, t1), (x0_, e * q0, t0)]), glass if min(t0 - b0, t1 - b1) > .1 or abs(t1 - t0) > .2 else body)
        k.quad([(x0_, -q0, t0), (x1_, -q1, t1), (x1_, q1, t1), (x0_, q0, t0)], glass if abs(t1 - t0) / max(x1_ - x0_, .01) > .32 and max(t0 - b0, t1 - b1) > .3 else body)
    x, b, t, q = st[0]; k.quad([(x, w, .28), (x, -w, .28), (x, -q, t), (x, q, t)], body); k.quad([(x - .01, w * .9, b - .26), (x - .01, w * .5, b - .26), (x - .01, w * .5, b - .1), (x - .01, w * .9, b - .1)], 'tail'); k.quad([(x - .01, -w * .5, b - .26), (x - .01, -w * .9, b - .26), (x - .01, -w * .9, b - .1), (x - .01, -w * .5, b - .1)], 'tail')
    x, b, t, q = st[-1]; k.quad([(x, -w, .28), (x, w, .28), (x, q, t), (x, -q, t)], body); [k.quad([(x + .01, a, b - .2), (x + .01, a + .36, b - .2), (x + .01, a + .36, b - .06), (x + .01, a, b - .06)], 'white') for a in (-w * .92, w * .92 - .36)]; k.quad([(x + .01, -.42, .40), (x + .01, .42, .40), (x + .01, .42, b - .1), (x + .01, -.42, b - .1)], 'black')


def car(kind, body):
    k = Kit(); w = .90; rad = .33
    if kind == 'sedan': loft(k, [(-2.35, .92, .92, .80), (-1.75, .97, .99, .78), (-1.15, .95, 1.40, .62), (.25, .93, 1.43, .62), (1.02, .92, .95, .76), (2.0, .80, .82, .78), (2.38, .66, .66, .74)], body, w); ax = (-1.42, 1.42)
    elif kind == 'suv': rad = .38; w = .95; loft(k, [(-2.32, 1.08, 1.12, .84), (-2.08, 1.08, 1.70, .70), (.2, 1.06, 1.76, .70), (.98, 1.05, 1.09, .80), (1.95, .98, 1.00, .82), (2.36, .80, .80, .80)], body, w); ax = (-1.40, 1.45)
    elif kind == 'ute':
        rad = .38; w = .93; loft(k, [(-.62, 1.04, 1.06, .72), (-.40, 1.04, 1.70, .68), (.70, 1.03, 1.73, .68), (1.35, 1.02, 1.06, .78), (2.28, .95, .97, .80), (2.62, .78, .78, .78)], body, w); k.box((-1.66, 0, .5), (2.1, 1.84, .56), body, {'top': 'black'}); ax = (-1.60, 1.70); k.box((-1.66, 0, 1.06), (1.7, 1.4, .34), 'canvasT')
    elif kind == 'van':
        rad = .36; w = .98; loft(k, [(-2.6, 1.15, 2.2, .86), (-2.5, 1.15, 2.3, .86), (1.35, 1.15, 2.3, .86), (2.1, 1.12, 1.24, .90), (2.72, .92, .94, .88)], body, w, body); ax = (-1.6, 1.75); [k.quad([(a, e * 1.0, 1.2), (b, e * 1.0, 1.2), (b, e * .92, 1.95), (a, e * .92, 1.95)] if e < 0 else [(b, e * 1.0, 1.2), (a, e * 1.0, 1.2), (a, e * .92, 1.95), (b, e * .92, 1.95)], 'glass') for e in (-1, 1) for a, b in ((.5, 1.35), (-1.2, .3))]
    [k.wheel(x, e * (w - .12), rad) for x in ax for e in (-1, 1)]; return k.done()


def ambulance(): k = Kit(); k.box((-.8, 0, .55), (4.2, 2.1, 2.15), 'white'); k.box((-.8, 0, 1.15), (4.22, 2.12, .34), 'orange'); k.box((2.0, 0, .5), (1.6, 2.0, .75), 'white'); k.box((1.72, 0, 1.2), (1.05, 1.84, .82), 'glass'); k.box((1.7, 0, 1.98), (1.1, 1.86, .14), 'white'); k.box((1.3, 0, 2.12), (.3, 1.5, .18), 'blue'); [k.wheel(x, e * .92, .38) for x in (-1.7, 1.8) for e in (-1, 1)]; return k.done()
def loader():
    """A telehandler, for lifting stranded cars"""
    k = Kit(); k.box((0, 0, .75), (4.2, 1.5, .8), 'yellow'); k.box((-.2, .55, 1.5), (1.5, .95, 1.25), 'glass'); k.box((-.2, .55, 2.75), (1.6, 1.0, .12), 'yellow'); k.box((-1.7, 0, 1.5), (.9, 1.5, .55), 'black'); [k.wheel(x, e * .98, .62, .46, 12) for x in (-1.45, 1.45) for e in (-1, 1)]
    a, b = np.array([-1.9, -.42, 2.1]), np.array([3.4, -.42, 3.3])
    for i in range(1): d = np.array([0, .17, 0]); u = np.array([0, 0, .36]); [k.quad(q, 'yellow') for q in ([a - d, b - d, b - d + u, a - d + u], [b + d, a + d, a + d + u, b + d + u], [a - d + u, b - d + u, b + d + u, a + d + u], [a + d, b + d, b - d, a - d], [b - d, b + d, b + d + u, b - d + u])]
    k.box((3.5, -.42, 2.3), (.16, 1.3, 1.1), 'black'); [k.box((4.1, -.42 + e, 2.3), (1.2, .12, .07), 'steel') for e in (-.4, .4)]; k.box((-.2, .55, 2.87), (.16, .16, .2), 'orange'); return k.done()
def caravan(): k = Kit(); k.box((0, 0, .55), (5.4, 2.3, 2.05), 'cream', {'left': 'van', 'right': 'van', 'top': 'white', 'front': 'cream'}); k.box((3.1, 0, .5), (1.0, .1, .1), 'steel'); [k.box((e * 2.705, 0, 1.45), (.03, 1.5, .62), 'glass') for e in (-1, 1)]; k.box((-2.72, 0, .75), (.03, 1.9, .16), 'maroon'); [k.wheel(x, e * 1.05, .33) for x in (-.4, .4) for e in (-1, 1)]; k.quad([(-1.9, -1.15, 2.45), (1.9, -1.15, 2.45), (1.9, -3.5, 2.2), (-1.9, -3.5, 2.2)][::-1], 'canvasG'); k.quad([(-1.9, -1.15, 2.44), (1.9, -1.15, 2.44), (1.9, -3.5, 2.19), (-1.9, -3.5, 2.19)], 'canvasG'); [k.box((x, -3.45, 0), (.05, .05, 2.2), 'steel') for x in (-1.85, 1.85)]; return k.done()
def dome(c):
    k = Kit(); n = 8; L = [(1.55, 0), (1.42, .62), (.98, 1.10), (.0, 1.34)]; A = np.arange(n + 1) * 2 * np.pi / n
    for (r0, z0), (r1, z1) in zip(L, L[1:]):
        for a, b in zip(A, A[1:]): k.quad([(r0 * 1.1 * np.cos(a), r0 * np.sin(a), z0), (r0 * 1.1 * np.cos(b), r0 * np.sin(b), z0), (r1 * 1.1 * np.cos(b), r1 * np.sin(b), z1), (r1 * 1.1 * np.cos(a), r1 * np.sin(a), z1)], c if (int(round(a * n / 2 / np.pi)) % 4) else 'canvasT')
    return k.done()
def ridge(c): k = Kit(); w, l, h = 1.5, 2.1, 1.9; k.quad([(-l, -w, 0), (l, -w, 0), (l, 0, h), (-l, 0, h)], c); k.quad([(l, w, 0), (-l, w, 0), (-l, 0, h), (l, 0, h)], c); k.quad([(l, -w, 0), (l, w, 0), (l, 0, h), (l, 0, h)], 'canvasT'); k.quad([(-l, w, 0), (-l, -w, 0), (-l, 0, h), (-l, 0, h)], 'canvasT'); return k.done()
def gazebo(c, a=1.5, side=False, h=2.1):
    k = Kit(); [k.box((x, y, 0), (.05, .05, h), 'steel') for x in (-a, a) for y in (-a, a)]; q = [(-a, -a), (a, -a), (a, a), (-a, a)]; t = (0, 0, h + .95 * a / 1.5)
    for i in range(4): u, v = q[i], q[(i + 1) % 4]; k.quad([(*u, h), (*v, h), t, t], c); k.quad([(*v, h), (*u, h), t, t], c); k.quad([(*u, h - .28), (*v, h - .28), (*v, h), (*u, h)], c); k.quad([(*v, h - .28), (*u, h - .28), (*u, h), (*v, h)], c)
    if side: k.quad([(a, a, 0), (-a, a, 0), (-a, a, h), (a, a, h)], c); k.quad([(-a, a, 0), (a, a, 0), (a, a, h), (-a, a, h)], c)
    return k.done()
def campset():
    k = Kit(); k.box((0, 0, .66), (1.5, .7, .05), 'wood'); [k.box((x, y, 0), (.04, .04, .66), 'steel') for x in (-.7, .7) for y in (-.3, .3)]; k.box((1.35, .5, 0), (.62, .4, .42), 'blue', {'top': 'white'}); k.box((.25, .1, .71), (.3, .22, .2), 'red')
    for x, y, c in ((-.9, -1.1, 'canvasG'), (.1, -1.25, 'canvasB'), (1.0, -1.0, 'maroon'), (-.3, 1.15, 'canvasB')): e = -np.sign(y); k.box((x, y, .40), (.52, .48, .05), c); k.box((x, y - e * .25, .45), (.52, .05, .5), c); [k.box((x + u * .24, y + v * .2, 0), (.03, .03, .42), 'steel') for u in (-1, 1) for v in (-1, 1)]
    k.box((2.3, -1.5, 0), (.58, .58, .5), 'rubber'); return k.done()
def loo(): k = Kit(); k.box((0, 0, 0), (1.1, 1.1, 2.15), 'teal', {'top': 'white'}); k.box((.56, 0, .1), (.03, .82, 1.85), 'canvasB'); k.box((0, 0, 2.15), (1.16, 1.16, .12), 'white'); return k.done()
def rig(j):
    """A team transporter: prime mover and a 13 m trailer in the sponsor's colours"""
    k = Kit(); c = ('red', 'maroon', 'navy', 'navy', 'black', 'blue')[j]; k.box((-2.2, 0, 1.0), (13.4, 2.5, 3.0), 'white', {'left': 'rig%d' % j, 'right': 'rig%d' % j, 'back': c, 'front': c, 'top': 'white'}); k.box((-3.6, 0, .45), (9.6, 2.3, .55), 'charcoal'); k.box((6.0, 0, .55), (2.1, 2.45, 2.35), c); k.box((6.75, 0, 1.75), (.65, 2.3, .95), 'glass'); k.box((5.9, 0, 2.9), (1.9, 2.3, .75), c); k.box((7.35, 0, .5), (.7, 2.4, 1.0), c); k.box((7.72, 0, .45), (.08, 2.42, .35), 'steel')
    [k.wheel(x, e * 1.02, .5, .34) for x in (-7.2, -6.1, -5.0, 4.2, 5.3, 7.0) for e in (-1, 1)]; return k.done()
def awning(c): k = Kit(); a, b, h = 5.0, 3.0, 2.9; [k.box((x, y, 0), (.09, .09, h), 'steel') for x in (-a, 0, a) for y in (-b, b)]; [k.quad(q, c) for q in ([(-a, -b, h), (a, -b, h), (a, 0, h + 1.0), (-a, 0, h + 1.0)], [(a, b, h), (-a, b, h), (-a, 0, h + 1.0), (a, 0, h + 1.0)], [(a, -b, h), (a, b, h), (a, 0, h + 1.0), (a, 0, h + 1.0)], [(-a, b, h), (-a, -b, h), (-a, 0, h + 1.0), (-a, 0, h + 1.0)])]; k.box((-2.5, 1.6, 0), (2.2, .8, .9), 'red'); k.box((2.6, 1.8, 0), (1.6, .7, 1.0), 'charcoal'); return k.done()
def stand(): k = Kit(); k.box((0, 0, 0), (3.4, 1.0, .5), 'charcoal'); k.box((0, .35, .5), (3.2, .3, .6), 'white'); [k.box((x, .42, 1.15), (.8, .05, .5), 'glass') for x in (-1.1, 0, 1.1)]; [k.box((x, y, .5), (.06, .06, 1.9), 'steel') for x in (-1.6, 1.6) for y in (-.42, .42)]; k.box((0, 0, 2.4), (3.6, 1.3, .1), 'red'); [k.box((x, -.25, .5), (.36, .36, .75), 'black') for x in (-1.0, 0, 1.0)]; return k.done()
def tyres():
    k = Kit(); a = np.arange(9) * 2 * np.pi / 8
    for x in (-.4, .4):
        for h in range(4):
            z = h * .31
            for p, q in zip(a, a[1:]): u, v = (x + .34 * np.cos(p), .34 * np.sin(p)), (x + .34 * np.cos(q), .34 * np.sin(q)); k.quad([(*u, z + .02), (*v, z + .02), (*v, z + .29), (*u, z + .29)], 'rubber')
        z = 1.23; [k.quad([(x, 0, z), (x + .34 * np.cos(p), .34 * np.sin(p), z), (x + .34 * np.cos(q), .34 * np.sin(q), z), (x, 0, z)], 'wheel', ((.5, .5), (.5 + .5 * np.cos(p), .5 + .5 * np.sin(p)), (.5 + .5 * np.cos(q), .5 + .5 * np.sin(q)), (.5, .5))) for p, q in zip(a, a[1:])]
    return k.done()
def flag(j, h=7.0, w=2.0, d=1.25):
    k = Kit(); k.box((0, 0, 0), (.07, .07, h), 'steel'); X = np.linspace(0, 1, 7); f = lambda q: np.array([q * w * .95, .07 * np.sin(q * 6.5) * (q + .2), -.16 * q * q]); 
    for a, b in zip(X, X[1:]):
        p, q = f(a) + [0, 0, h - .05], f(b) + [0, 0, h - .05]; o = np.array([0, 0, d]); k.quad([p - o, q - o, q, p], f'flag{j}', ((a, 1), (b, 1), (b, 0), (a, 0))); k.quad([q - o, p - o, p, q], f'flag{j}', ((b, 1), (a, 1), (a, 0), (b, 0)))
    return k.done()


def main():
    sheet(); d, kk = M.load(); H = kk['H']; reg = kk['reg']; xy = lambda e: np.array(_c.xy(e['lon'], e['lat'])); PUT = {}; z1 = lambda c: float(H(np.array([c]))[0])
    put = lambda k, c, yaw, s=1.0, dz=0.0: PUT.setdefault(k, []).append((*c, z1(c) + dz, yaw, s))
    hard = shapely.unary_union([reg[q] for q in ('road', 'pit', 'apron', 'paved', 'gravel')]).buffer(5); houses = []; anchors = []
    for e in G.osm():
        t, gm = e.get('tags', {}), e.get('geometry')
        if 'building' in t and gm and len(gm) > 3: q = shapely.Polygon([_c.xy(p['lon'], p['lat']) for p in gm]).buffer(0); houses.append(q)
        if t.get('amenity') in ('toilets', 'shower') or 'Toilet' in t.get('name', '') or 'Shower' in t.get('name', ''): anchors.append(np.array(q.centroid.coords[0]) if 'building' in t and gm and len(gm) > 3 else (xy(e) if 'lat' in e else np.mean([_c.xy(p['lon'], p['lat']) for p in gm], 0) if gm else None))
    anchors = [a for a in anchors if a is not None]; roads = shapely.unary_union([shapely.LineString(l).buffer(w / 2 + 1.2) for l, w, _ in G.byroads() if len(l) > 1]); huts = np.array(json.load(open(f'{ROOT}/export/v2/huts.json')))[:, :2]
    boards = [strip(s, sg * o)[0] for sg, s, o, *_ in S.HOARDINGS]; stop = shapely.unary_union([hard, shapely.unary_union(houses).buffer(3.0), roads, *[shapely.Point(*h).buffer(7) for h in huts], *[shapely.Point(*b).buffer(12) for b in boards]]); shapely.prepare(stop)
    sc = json.load(open(f'{ROOT}/export/scene.json'))['trees']; trees = cKDTree(np.c_[sc['x'], sc['y']]); used = []; x0, y0, x1, y1 = G.BOUNDS
    def free(c, gap, wall=9.0, tr=3.2):
        if not (x0 + 30 < c[0] < x1 - 30 and y0 + 30 < c[1] < y1 - 30) or stop.intersects(shapely.Point(*c).buffer(gap * .5)): return False
        if lap(np.array([c]))[2][0] < wall or trees.query(c)[0] < tr or (used and cKDTree(np.array(used)).query(c)[0] < gap): return False
        q = H(np.array([c, c + [3, 0], c + [0, 3], c - [3, 0], c - [0, 3]])); return np.ptp(q) < 1.7
    # campsites: round the mapped toilet and shower blocks, and McPhillamy Park's hill above the fence
    tents = ['dome_canvasB', 'dome_canvasG', 'dome_canvasO', 'dome_maroon', 'ridge_canvasT', 'ridge_canvasG']; cars = ['sedan_white', 'sedan_silver', 'sedan_red', 'sedan_blue', 'suv_white', 'suv_charcoal', 'suv_green', 'ute_white', 'ute_silver', 'ute_blue', 'van_white']; n = dict(pitch=0, park=0)
    zones = [(a, 58, 13) for a in anchors if lap(np.array([a]))[2][0] < 240 and a[1] < 1300] + [(strip(s, 46)[0], 34, 14) for s in range(2560, 2870, 50)]
    for a, rad, want in zones:
        i = TREE.query(a)[1]; t = T[i]; q = np.array([-t[1], t[0]]); got = 0; g_ = [(u, v) for u in np.arange(-rad, rad + 1, 9.5) for v in np.arange(-rad, rad + 1, 10.5) if np.hypot(u, v) < rad]
        for u, v in [g_[j] for j in r.permutation(len(g_))]:
            c = a + t * u + q * v + r.normal(0, .7, 2)
            if got >= want or not free(c, 7.5): continue
            used.append(c); got += 1; yaw = np.arctan2(t[1], t[0]) + r.normal(0, .12) + (np.pi if r.random() < .5 else 0); f = np.array([np.cos(yaw), np.sin(yaw)]); l = np.array([-f[1], f[0]]); m = r.random(); ok = lambda p: free(p, 0, 9.0, 1.6) if False else not stop.intersects(shapely.Point(*p))
            if m < .30: put('caravan', c, yaw); (ok(c + f * 6.0) and put(r.choice(cars), c + f * 6.0, yaw))
            elif m < .38: put('van_white', c, yaw); put('gazebo_canvasW', c - l * 3.2, yaw)
            else:
                put(r.choice(tents), c + l * 1.4, yaw + r.normal(0, .3), r.uniform(.9, 1.2)); (r.random() < .5 and put(r.choice(tents), c + l * 1.2 - f * 3.4, yaw + r.normal(0, .4), r.uniform(.85, 1.1))); (r.random() < .72 and ok(c + f * 3.9) and put(r.choice(cars), c + f * 3.9 + l * .4, yaw + np.pi / 2)); (r.random() < .55 and put('gazebo_' + r.choice(['canvasB', 'canvasG', 'canvasW', 'canvasO']), c - l * 2.4, yaw))
            if r.random() < .8: put('campset', c - l * 2.6 + f * r.normal(0, .5), yaw + r.uniform(-.4, .4))
            if r.random() < .20: put(f'flag{r.integers(0, 5)}', c - f * 2.6 - l * .6, .7 + r.normal(0, .15), r.uniform(.75, 1.0))
        n['pitch'] += got
        if got > 5: b = a + t * 4 + q * 4; [free(b + t * j * 1.4, 1.2) and put('loo', b + t * j * 1.4, np.arctan2(q[1], q[0])) for j in range(3)]
    json.dump(np.round(used, 1).tolist(), open(f'{ROOT}/lines/pitches.json', 'w'))      # site.py wears the grass there
    # the paddock behind the pits: transporters nose out, awnings between them, cars beyond
    back = np.array([-.16, -.987]); al = np.array([.987, -.16]); fr = G.dense(G.FRONT, 1.0); org = fr[np.abs(fr[:, 0] - 60).argmin()]; k = 0; blocked = shapely.unary_union([hard, shapely.unary_union(houses).buffer(1.0)]); shapely.prepare(blocked); rgs = []
    clear = lambda c, w, l, f: (lambda q: not blocked.intersects(shapely.Polygon([c + f * a * l + np.array([-f[1], f[0]]) * b * w for a, b in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))])) and all(np.hypot(*(c - u)) > w for u in rgs))(0)
    for row in (38, 62):
        for x in np.arange(4, 290, 8.6):
            c = org + al * x + back * row
            if not (y0 + 30 < c[1]) or not clear(c, 7.4, 18, back): continue
            rgs.append(c)
            if k % 3 == 2: put(f'awning_{("canvasW", "red", "navy")[k // 3 % 3]}', c, np.arctan2(back[1], back[0]))
            else: put(f'rig{(k * 5 + k // 3) % 6}', c, np.arctan2(back[1], back[0]))
            k += 1
    for row in np.arange(84, 132, 6.4):
        for x in np.arange(0, 290, 2.75):
            c = org + al * x + back * row
            if r.random() < .72 and clear(c, 2.4, 5, back) and trees.query(c)[0] > 3: rgs.append(c); put(r.choice(cars), c, np.arctan2(back[1], back[0]) + (np.pi if r.random() < .4 else 0) + r.normal(0, .02)); n['park'] += 1
    # recovery and medical cars behind the openings in the walls
    for j, (sg, s, reach, w) in enumerate(S.MOUTHS[::2]):
        i = s2(s); c = P[i] + R[i] * sg * (HW[i] + reach + 6.5); f = -R[i] * sg
        if lap(np.array([c]))[2][0] > 12 and not shapely.unary_union(houses).intersects(shapely.Point(*c).buffer(4)): put(('loader', 'ambulance', 'loader', 'ute_white')[j % 4], c, np.arctan2(f[1], f[0]))
    # pit wall stands, tyres by the garage posts, flags along the pit roof and behind the main straight's fence
    pw = np.array(S.PIT_WALL, float)
    for s in np.arange(5800, 6040, 17.0): i = s2(s); o = np.interp(s, pw[:, 0], pw[:, 1]); c = strip(s, o - 1.0)[0]; put('stand', c, np.arctan2(T[i][1], T[i][0]) + np.pi)
    f = fr[(fr[:, 0] >= 44.4) & (fr[:, 0] <= 340)]; f = f[np.argsort(f[:, 0])]; cc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(f, axis=0), axis=1))]; at = lambda q: np.array([np.interp(q, cc, f[:, 0]), np.interp(q, cc, f[:, 1])])
    for j in range(1, 36): (r.random() < .8 and put('tyres', at(cc[-1] * j / 36) - back * .55, np.arctan2(al[1], al[0])))
    for q in np.arange(6, cc[-1], 14.0): c = at(q); put(f'flag{int(q / 14) % 5}', c + back * .3, .6, .55, 10.6 if c[0] < 168 else 7.2)
    for s in np.arange(5800, 6180, 26.0): c = strip(s, 15.5)[0]; (not shapely.unary_union(houses).buffer(1).intersects(shapely.Point(*c)) and put(f'flag{int(s / 26) % 5}', c, .6 + r.normal(0, .1)))
    # the file
    make = {**{'dome_' + c: (lambda c=c: dome(c)) for c in ('canvasB', 'canvasG', 'canvasO', 'maroon')}, **{'ridge_' + c: (lambda c=c: ridge(c)) for c in ('canvasT', 'canvasG')}, **{'gazebo_' + c: (lambda c=c: gazebo(c, side=c in ('canvasG', 'canvasO'))) for c in ('canvasB', 'canvasG', 'canvasW', 'canvasO')}, **{k: (lambda k=k: car(*k.split('_'))) for k in cars}, **{f'flag{j}': (lambda j=j: flag(j)) for j in range(5)}, **{f'rig{j}': (lambda j=j: rig(j)) for j in range(6)}, **{'awning_' + c: (lambda c=c: awning(c)) for c in ('canvasW', 'red', 'navy')}, 'caravan': caravan, 'campset': campset, 'loo': loo, 'ambulance': ambulance, 'loader': loader, 'stand': stand, 'tyres': tyres}
    far = {'campset': 170, 'tyres': 260, 'loo': 420, 'stand': 700}; g = Glb(TX); g.j['extensionsUsed'] = ['EXT_mesh_gpu_instancing', 'EXT_texture_webp']; g.j['extensionsRequired'] = ['EXT_mesh_gpu_instancing', 'EXT_texture_webp']
    g.j['images'].append({'name': 'life', 'mimeType': 'image/webp', 'bufferView': g.view(open(f'{TX}/life.webp', 'rb').read())}); g.j['textures'].append({'sampler': 0, 'extensions': {'EXT_texture_webp': {'source': 0}}}); g.j['materials'].append({'name': 'Weekend_Kit', 'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}, 'roughnessFactor': .55, 'metallicFactor': 0}}); off = np.array(json.load(open(f'{LC}/track_data.json'))['metadata']['modelOffset'])
    root = {'name': 'Bathurst_Weekend', 'children': [], 'extras': {'replaces': []}}; g.j['nodes'].append(root); tot = tri = 0
    for k, A in PUT.items():
        V, n_, U, F = make[k](); g.j['meshes'].append({'name': k, 'primitives': [{'attributes': {'POSITION': g.acc(gl(V).astype(np.float32), 'VEC3'), 'NORMAL': g.acc(gl(n_).astype(np.float32), 'VEC3'), 'TEXCOORD_0': g.acc(np.asarray(U, np.float32), 'VEC2')}, 'indices': g.acc(F.astype(np.uint32).ravel(), 'SCALAR', 34963), 'material': 0}]}); mi = len(g.j['meshes']) - 1; A = np.array(A); tile = np.floor(A[:, :2] / 420).astype(int)
        for tk in np.unique(tile, axis=0):
            a = A[(tile == tk).all(1)]; q = np.zeros((len(a), 4), np.float32); q[:, 1], q[:, 3] = np.sin(a[:, 3] / 2), np.cos(a[:, 3] / 2); att = {'TRANSLATION': g.acc((gl(a[:, :3]) + off).astype(np.float32), 'VEC3', None), 'ROTATION': g.acc(q, 'VEC4', None), 'SCALE': g.acc(np.repeat(a[:, 4:5], 3, 1).astype(np.float32), 'VEC3', None)}; tot += len(a); tri += len(a) * len(F)
            g.j['nodes'].append({'name': f'Weekend_{k}_{tk[0]}_{tk[1]}_L0', 'mesh': mi, 'extensions': {'EXT_mesh_gpu_instancing': {'attributes': att}}, 'extras': {'tile': f'{tk[0]}_{tk[1]}_{k}', 'level': 0, 'from': 0, 'until': far.get(k, 1100), 'shadow': True, 'pool': True, 'fade': True}}); root['children'].append(len(g.j['nodes']) - 1)
    g.j['scenes'][0]['nodes'] = [0]; g.write(f'{LC}/scenery/life.glb'); p = f'{LC}/track_data.json'; td = json.load(open(p)); td['metadata']['mesh']['scenery'] = ['/tracks/bathurst/scenery/foliage.glb', '/tracks/bathurst/scenery/life.glb']; json.dump(td, open(p, 'w'), ensure_ascii=False, separators=(',', ':'))
    print('weekend:', n, {k: len(v) for k, v in PUT.items()}, tot, 'instances', tri, 'triangles')


if __name__ == '__main__': main()
