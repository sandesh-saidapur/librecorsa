"""The big ground picture (4096 px over the whole site): what grows where. Drawn from the survey's plan, no photo in it"""
import json, os, pickle, sys
import numpy as np, shapely
from PIL import Image, ImageDraw, ImageFilter
from geo import *
import ground as G, tex
from centreline import xy as tex_xy
x0, y0, x1, y1 = G.BOUNDS; W, Hh = 3072, 4096; px = lambda q: [((a - x0) / (x1 - x0) * W, (y1 - b) / (y1 - y0) * Hh) for a, b in q]
n = lambda s, k: tex.noise(Hh, W, s, k)
dry, olive, green, earth = [np.array(c, float) for c in ((150, 133, 96), (110, 105, 70), (100, 104, 62), (142, 112, 82))]
X, Y = np.meshgrid(np.linspace(x0, x1, W // 8), np.linspace(y1, y0, Hh // 8)); q = np.c_[X.ravel(), Y.ravel()]; d = G.TREE.query(q)[0].reshape(X.shape); inside = shapely.contains_xy(shapely.Polygon(P1), q[:, 0], q[:, 1]).reshape(X.shape)
big = lambda a: np.asarray(Image.fromarray(a.astype(np.float32)).resize((W, Hh), Image.BICUBIC))
bush = big(np.clip((d - 25) / 60, 0, 1)); hill = big(((Y < 520) & (Y > -1250)).astype(float))
m = np.clip(.5 + .28 * n(90, 1) + .20 * n(28, 2) + .10 * n(7, 3), 0, 1)[..., None]; a = green * (1 - m) + dry * m                            # mown verges: green to straw
m2 = np.clip(.45 + .25 * n(70, 4) + .22 * n(18, 5), 0, 1)[..., None]; b = olive * (1 - m2) + dry * .94 * m2; a = a * (1 - bush[..., None] * .75) + b * bush[..., None] * .75
e = np.clip(n(22, 6) * .5 + n(5, 7) * .4 - 1.15, 0, 1)[..., None] * bush[..., None]; a = a * (1 - e * .8) + earth * e * .8
im = Image.new('L', (W, Hh), 0); dr = ImageDraw.Draw(im); lt = Image.new('L', (W, Hh), 0); dl = ImageDraw.Draw(lt); k = W / (x1 - x0)
for l, w, sealed in G.byroads(): (dl if sealed else dr).line(px(l), fill=255 if sealed else 200, width=max(int(w * k * (1 if sealed else .8)), 2), joint='curve')
for name, pts in S.GRAVEL: dr.polygon(px(plan(name, pts)), fill=150)
im = np.asarray(im.filter(ImageFilter.GaussianBlur(1.5))).astype(float)[..., None] / 255; lt = np.asarray(lt.filter(ImageFilter.GaussianBlur(.7))).astype(float)[..., None] / 255
a = a * (1 - im * .85) + earth * im * .85; a = a * (1 - lt) + np.array([104, 101, 97]) * lt
ed = Image.new('L', (W, Hh), 0); dd = ImageDraw.Draw(ed); [dd.line(px(np.vstack([q_, q_[:1]])), fill=150, width=3) for q_ in (G.P - G.R * (G.HW + .5)[:, None], G.P + G.R * (G.HW + .5)[:, None])]        # worn, dusty edge of the tarmac
ed = np.asarray(ed.filter(ImageFilter.GaussianBlur(1.2))).astype(float)[..., None] / 255 * np.clip(.55 + .35 * n(12, 8), 0, 1)[..., None]; a = a * (1 - ed) + np.array([128, 108, 84]) * ed
t = np.array(json.load(open(f'{ROOT}/export/scene.json'))['trees']['x']), np.array(json.load(open(f'{ROOT}/export/scene.json'))['trees']['y']) if True else 0
sh = Image.new('L', (W, Hh), 0); ds = ImageDraw.Draw(sh); [ds.ellipse([u - 6, v - 6, u + 6, v + 6], fill=140) for u, v in px(np.c_[t])]; sh = np.asarray(sh.filter(ImageFilter.GaussianBlur(3))).astype(float)[..., None] / 255; a = a * (1 - sh * .55) + np.array([96, 82, 58]) * sh * .55                                          # leaf litter
# shade and wear: dark under buildings, long uncut grass along the back of the walls, trodden ground at the campsites
walls = np.load(f'{ROOT}/export/v2/ground.npz', allow_pickle=True); lg = Image.new('L', (W, Hh), 0); dg = ImageDraw.Draw(lg); [dg.line(px(walls[q_][:, :2]), fill=255, width=max(int(3.4 * k), 3), joint='curve') for q_ in ('wallR', 'wallL')]
lg = np.asarray(lg.filter(ImageFilter.GaussianBlur(1.4))).astype(float)[..., None] / 255 * np.clip(.62 + .4 * n(5, 11), 0, 1)[..., None] * (1 - ed); a = a * (1 - lg * .62) + np.array([96, 92, 54]) * lg * .62
bd = Image.new('L', (W, Hh), 0); db = ImageDraw.Draw(bd)
for e_ in G.osm():
    if 'building' in e_.get('tags', {}) and e_.get('geometry') and len(e_['geometry']) > 3: c_ = px([tex_xy(p_['lon'], p_['lat']) for p_ in e_['geometry']]); db.polygon(c_, fill=255); db.line(c_ + c_[:1], fill=255, width=max(int(2.2 * k), 2))
bd = np.asarray(bd.filter(ImageFilter.GaussianBlur(2.0))).astype(float)[..., None] / 255; a *= 1 - bd * .42
pf = f'{ROOT}/lines/pitches.json'; wr = Image.new('L', (W, Hh), 0); dw = ImageDraw.Draw(wr)
for u, v in px(json.load(open(pf))) if os.path.exists(pf) else []: dw.ellipse([u - 3.6 * k, v - 3.6 * k, u + 3.6 * k, v + 3.6 * k], fill=205)
wr = np.asarray(wr.filter(ImageFilter.GaussianBlur(2.6))).astype(float)[..., None] / 255 * np.clip(.55 + .5 * n(4, 12), 0, 1)[..., None]; a = a * (1 - wr * .6) + np.array([146, 122, 88]) * wr * .6
a *= 1 + .035 * n(2.2, 9)[..., None]; Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(f'{ROOT}/export/v2/tex/grass_site.jpg', quality=88); print('site picture', W, Hh)
