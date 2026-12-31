"""The adverts (art/out, drawn by art/ads.mjs) put on their materials: paint on concrete with joints, scuffs and dirt for the
walls, printed vinyl for the boards. And the relief (normal maps) of walls, vinyl, kerbs, gravel, tyres, roofs and rock.
Writes export/v2/tex/walls_a|b.jpg, boards.jpg, hoardings.jpg, *_nor.jpg and the row / cell tables."""
import json
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from geo import ROOT
from tex import CC, HEAD, OUT, cc, font, noise, save
ART = f'{ROOT}/art/out'; IDX = json.load(open(f'{ART}/index.json'))


def relief(h, name, k=1.0, q=88):
    """A height picture (any unit, tileable) to an OpenGL normal map"""
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * k; dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * k; n = np.stack([-dx, dy, np.ones_like(h)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True); save((n * .5 + .5) * 255, name, q)


def scan(name, size, out, k=1.0):
    a = np.asarray(Image.open(f'{CC}/{name}_nor.jpg').convert('RGB').resize((size, size), Image.LANCZOS)).astype(float) / 127.5 - 1; a[..., :2] *= k; a /= np.linalg.norm(a, axis=-1, keepdims=True); save((a * .5 + .5) * 255, out, 88)


def walls():
    """16 rows of 256 px, 8 m x 1 m each; blocks of 4 m"""
    W, Hh, RH = 2048, 4096, 256; con = np.tile(cc('concrete_wall_001', 1024).mean(-1), (4, 2)); con /= con.mean(); y = np.arange(Hh) % RH / RH; v = y[:, None]; x = np.arange(W); lum = np.array([.3, .59, .11])
    joint = np.clip(1 - np.abs((x % 1024) - 0) / 4.5, 0, 1) + np.clip(1 - np.abs((x % 1024) - 1024) / 4.5, 0, 1); joint = joint[None, :]; chip = np.clip(noise(Hh, W, (3, 4), 131) * .7 + noise(Hh, W, (14, 20), 132) * .6 - 2.05, 0, .6) / .6
    chip = np.clip(chip * (1 + 1.5 * np.exp(-((1 - v) / .2) ** 2)), 0, 1); drip = np.clip(noise(Hh, W, (46, 2.6), 133) - 1.55, 0, 1.2) * np.clip(1.1 - v, 0, 1); dust = np.exp(-((1 - v) / .13) ** 2) * np.clip(.55 + .22 * noise(Hh, W, (4, 60), 134), 0, 1) + np.exp(-(v / .035) ** 2) * .3
    rub = np.clip(noise(Hh, W, (1.3, 70), 135) - 2.05, 0, 1.2) * np.exp(-((v - .58) / .22) ** 2); fade = .5 + .5 * np.clip(noise(Hh, W, (90, 260), 136), -1, 1)
    for f, half in (('walls_a', 0), ('walls_b', 1)):
        a = np.asarray(Image.open(f'{ART}/{f}.png').convert('RGB')).astype(float); g = (a @ lum)[..., None]; a = a * (1 - .05 - .07 * fade[..., None]) + (g * .6 + 74) * (.05 + .07 * fade[..., None])          # paint bleached by the sun
        a *= (.66 + .34 * con)[..., None]; raw = np.array([150, 146, 138]) * con[..., None]; a = a * (1 - chip[..., None] * .9) + raw * chip[..., None] * .9; a = a * (1 - drip[..., None] * .22) + np.array([62, 54, 46]) * drip[..., None] * .22
        a = a * (1 - dust[..., None] * .55) + np.array([128, 112, 90]) * dust[..., None] * .55; a = a * (1 - np.clip(rub, 0, 1)[..., None] * .8) + 26 * np.clip(rub, 0, 1)[..., None] * .8; a *= (1 - .72 * joint)[..., None]; save(a, f'{f}.jpg', 90)
    small = lambda q: np.asarray(Image.fromarray(q.astype(np.float32)).resize((1024, 2048), Image.BOX)); relief(small(con * 3.4 - chip * 1.6 - np.repeat(joint, Hh, 0) * 5 + .5 * noise(Hh, W, (30, 90), 137)), 'walls_nor.jpg', .55)
    json.dump({k: [i // 16, i % 16] for i, k in enumerate(IDX['walls'])}, open(f'{OUT}/walls.json', 'w'))


def vinyl(a, seam, seed):
    """Printed sheets: seams, sag, dust that runs, sun"""
    H, W = a.shape[:2]; g = (a @ [.3, .59, .11])[..., None]; f = .06 + .05 * np.clip(noise(H, W, (120, 160), seed), -1, 1)[..., None]; a = a * (1 - f) + (g * .5 + 96) * f; a *= 1 + .018 * noise(H, W, (22, 60), seed + 1)[..., None]
    d = np.clip(noise(H, W, (70, 2.4), seed + 2) - 1.7, 0, 1)[..., None] * .16; a = a * (1 - d) + np.array([88, 78, 66]) * d; a[:, ::seam] *= .82; a[:, 1::seam] *= 1.05; return a


def boards():
    """Banners and corner names (1024 x 256 cells, 4:1), distance boards, and the billboards (1024 x 512 cells, 2:1)"""
    im = Image.open(f'{ART}/banners.png').convert('RGB'); H = 4096; full = Image.new('RGB', (2048, H), (30, 30, 32)); full.paste(im, (0, 0)); d = ImageDraw.Draw(full); idx = {}
    for i, k in enumerate(IDX['banners']): x, y = i % 2 * 1024, i // 2 * 256; idx[k] = ['Boards', (x + 1) / 2048, (y + 1) / H, (x + 1023) / 2048, (y + 255) / H]
    assert im.size[1] <= H - 256
    for n, lab in enumerate(('150', '100', '50', '200')):                         # brake markers: white on black, reflective edge
        x, y = n * 256, H - 256; idx[f'#{lab}'] = ['Boards', (x + 1) / 2048, (y + 1) / H, (x + 255) / 2048, 1.0 - 1 / H]; d.rectangle([x, y, x + 255, y + 255], fill=(16, 17, 20)); d.rectangle([x + 8, y + 8, x + 247, y + 247], outline=(236, 236, 230), width=9); d.text((x + 128, y + 128), lab, font=font(HEAD, 118 if len(lab) > 2 else 158), fill=(246, 246, 240), anchor='mm')
    save(vinyl(np.asarray(full).astype(float), 512, 141), 'boards.jpg', 90); h = Image.open(f'{ART}/hoardings.png').convert('RGB'); W2, H2 = h.size
    for i, k in enumerate(IDX['hoardings']): x, y = i % 2 * 1024, i // 2 * 512; idx['big ' + k] = ['Hoardings', (x + 1) / W2, (y + 1) / H2, (x + 1023) / W2, (y + 511) / H2]
    save(vinyl(np.asarray(h).astype(float), 341, 151), 'hoardings.jpg', 90); json.dump(idx, open(f'{OUT}/boards.json', 'w')); n = 512; s = np.zeros((n, n)); s[:, ::128] = -.8
    relief(gaussian_filter(1.2 * noise(n, n, (26, 9), 152) + .8 * noise(n, n, (60, 40), 153), 2, mode='wrap') * 1.6 + gaussian_filter(s, .8), 'vinyl_nor.jpg', .22)


def reliefs():
    con = np.asarray(Image.open(f'{CC}/concrete_wall_001_diff.jpg').convert('L').resize((1024, 1024))).astype(float)[:128] / 40; x = np.arange(1024) % 128; h = con + .5 * noise(128, 1024, (2, 3), 161); h -= 3.0 * np.clip(1 - np.minimum(x, 128 - x) / 2.5, 0, 1)[None]; relief(h, 'kerb_nor.jpg', .5)
    scan('gravelly_sand', 1024, 'sand_nor.jpg', 1.3); scan('concrete_wall_001', 512, 'render_nor.jpg', .8); scan('clay_roof_tiles', 512, 'tiles_nor.jpg'); scan('bark_bluegum', 512, 'bark_nor.jpg')
    a = np.asarray(Image.open(f'{CC}/corrugated_iron_nor.jpg').convert('RGB').resize((512, 512))).astype(float) / 127.5 - 1; u = np.arange(512); a[..., 0] = np.clip(a[..., 0] * .3 - .62 * np.cos(u / 512 * 2 * np.pi * 26), -.9, .9)[...]; a[..., 1] *= .4; a[..., 2] = np.sqrt(np.clip(1 - a[..., 0] ** 2 - a[..., 1] ** 2, .05, 1)); save((a * .5 + .5) * 255, 'iron_nor.jpg')
    W, H = 256, 320; y = np.arange(H) % 64 / 64; prof = np.sqrt(np.clip(1 - (2 * y - 1) ** 2, 0, 1)); t = (np.abs((np.arange(W) % 16) - 8) < 2)[None] * (np.abs(y - .5) < .28)[:, None]; relief(prof[:, None] * 17 - 2.0 * t, 'tyres_nor.jpg', .35)
    scan('rock_face_03', 1024, 'cliff_nor.jpg', 1.5)


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as ex: [f.result() for f in [ex.submit(q) for q in (walls, boards, reliefs)]]
    print('adverts on their walls and boards')
