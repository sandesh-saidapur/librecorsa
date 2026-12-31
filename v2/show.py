"""Overlay the built surfaces on the survey plans"""
import pickle, sys
import numpy as np
from PIL import Image, ImageDraw
import ground as g
from geo import *
import nswimg
d = np.load(f'{ROOT}/export/v2/ground.npz'); V = d['V']; tri = d['tri']; who = d['who']
C = {'road': (90, 90, 255), 'kerb': (255, 0, 0), 'pit': (0, 220, 220), 'apron': (255, 160, 255), 'paved': (255, 150, 0), 'gravel': (255, 255, 0), 'grass': (0, 200, 0)}
out = []
for n in sys.argv[1].split(','):
    img, e = nswimg.fetch(*PLANS[n]); h, w, _ = img.shape; x0, x1, y0, y1 = e; im = Image.fromarray(img).convert('RGB'); ov = Image.new('RGBA', im.size); dr = ImageDraw.Draw(ov)
    px = np.c_[(V[:, 0] - x0) / (x1 - x0) * w, (y1 - V[:, 1]) / (y1 - y0) * h]; q = px[tri]; m = (q.max(1) > 0).all(1) & (q[..., 0].min(1) < w) & (q[..., 1].min(1) < h)
    for t, k in zip(q[m], who[m]): dr.polygon([tuple(p) for p in t], fill=(*C[str(k)], 70 if k != 'grass' else 0), outline=(*C[str(k)], 120 if k != 'grass' else 60))
    for W, c in ((d['wallR'], (255, 0, 0, 255)), (d['wallL'], (255, 0, 255, 255)), (d['lane'], (0, 0, 0, 255))): dr.line([tuple(p) for p in np.c_[(W[:, 0] - x0) / (x1 - x0) * w, (y1 - W[:, 1]) / (y1 - y0) * h]], fill=c, width=2)
    im = Image.alpha_composite(im.convert('RGBA'), ov).convert('RGB'); im.thumbnail((1100, 1100)); out.append(im)
W = max(i.width for i in out); S_ = Image.new('RGB', (W, sum(i.height for i in out) + 6 * len(out))); y = 0
for i in out: S_.paste(i, (0, y)); y += i.height + 6
S_.save(f'{ROOT}/refs/show.jpg', quality=88)
