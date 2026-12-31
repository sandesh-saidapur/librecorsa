"""Textures: scanned CC0 materials (Poly Haven) recoloured and combined, and drawn ones (kerbs, wall adverts for made-up
firms, signs, fences, facades). Writes export/v2/tex/*.png|jpg."""
import io, json, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.ndimage import gaussian_filter
from geo import ROOT
OUT = f'{ROOT}/export/v2/tex'; CC = f'{ROOT}/sources/cc0'; LC = os.environ.get('LC', os.path.expanduser('~/Documents/librecorsa')) + '/src/app/fonts'; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(1938)


def font(name, size):
    p = f'{OUT}/{name}.ttf'
    if not os.path.exists(p):
        from fontTools.ttLib import TTFont
        f = TTFont(f'{LC}/{name}.woff2'); f.flavor = None; f.save(p)
    f = ImageFont.truetype(p, size)
    if 'variable' in name:
        try: f.set_variation_by_axes([900])
        except Exception: pass
    return f


HEAD, WIDE, ITAL = 'geist-variable', 'orbitron-variable', 'chakra-petch-700-italic'


def cc(name, size, kind='diff'): return np.asarray(Image.open(f'{CC}/{name}_{kind}.jpg').convert('RGB').resize((size, size), Image.LANCZOS)).astype(float)


def noise(h, w, scale, seed=0):
    """Periodic soft noise, about 0 +- 1"""
    r = np.random.default_rng(seed); s = scale if isinstance(scale, tuple) else (scale, scale)
    f = [next((k for k in (32, 16, 8, 4, 2) if q >= 3 * k and n % k == 0), 1) for q, n in zip(s, (h, w))]           # broad patterns at low resolution
    a = gaussian_filter(r.standard_normal((h // f[0], w // f[1])), (s[0] / f[0], s[1] / f[1]), mode='wrap'); a = (a - a.mean()) / a.std()
    return a if f == [1, 1] else np.asarray(Image.fromarray(a.astype(np.float32)).resize((w, h), Image.BICUBIC)).astype(float)


def retone(a, mean, contrast=1.0):
    g = a.mean((0, 1)); return np.clip((a / g - 1) * contrast * np.array(mean) + np.array(mean), 0, 255)


def save(a, name, q=90):
    im = a if isinstance(a, Image.Image) else Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)); im.save(f'{OUT}/{name}', quality=q) if name.endswith('jpg') else im.save(f'{OUT}/{name}'); return im


def asphalt():
    """Road: across the picture = across the road (about 9 m), up = 48 m of lap. Warm grey as in the photos, darker where
    the cars run, sealed cracks and joints, a few patches."""
    W, L = 1024, 4096; base = np.tile(cc('asphalt_pit_lane', 1024), (4, 1, 1)); base = retone(base, (84, 80, 76), .62)
    u = np.linspace(0, 1, W)[None, :, None]; groove = np.exp(-((u - .36) / .10) ** 2) + np.exp(-((u - .62) / .10) ** 2); edge = np.exp(-(u / .035) ** 2) + np.exp(-((1 - u) / .035) ** 2)
    streak = noise(L, W, (420, 5), 3)[..., None]; big = noise(L, W, (300, 90), 4)[..., None]
    a = base * (1 - .13 * groove + .035 * edge + .022 * streak + .035 * big)
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)); ov = Image.new('L', im.size, 0); d = ImageDraw.Draw(ov); r = np.random.default_rng(11)
    for _ in range(15):               # sealed cracks: wandering lines, some along, some across
        x, y = r.uniform(0, W), r.uniform(0, L); along = r.random() < .55; ang = (np.pi / 2 if along else 0) + r.normal(0, .25); q = [(x, y)]
        for _ in range(r.integers(6, 22)): ang += r.normal(0, .28); ang = ang * .85 + (np.pi / 2 if along else 0) * .15; x += np.cos(ang) * 34; y += np.sin(ang) * 34 * .75; q.append((x, y))
        for dy in (-L, 0, L): d.line([(a_, b_ + dy) for a_, b_ in q], fill=int(r.uniform(90, 170)), width=int(r.integers(2, 5)))
    d.line([(W * .5, 0), (W * .5, L)], fill=60, width=3)                # paving joint down the middle
    ov = np.asarray(ov.filter(ImageFilter.GaussianBlur(1.1))).astype(float)[..., None] / 255; a = np.asarray(im).astype(float) * (1 - ov * .55)
    for _ in range(3):
        x, y, w, h = r.integers(60, W - 320), r.integers(100, L - 700), r.integers(130, 280), r.integers(160, 560); a[y:y + h, x:x + w] *= r.uniform(.9, 1.06)
    save(a, 'asphalt_road.jpg', 88); b = cc('asphalt_pit_lane', 1024); b = retone(b / gaussian_filter(b, (48, 48, 0), mode='wrap'), (98, 93, 87), .8)          # evened out: a dark patch would repeat every 5 m; save(b, 'asphalt_side.jpg', 88)


def kerbs():
    """Eight blocks along u; red/white paint worn through to concrete, rubber on the road side (v = 0)"""
    W, H = 2048, 256; con = retone(np.tile(cc('concrete_wall_001', 512)[:256], (1, 4, 1)), (150, 146, 138), 1.4); a = np.zeros((H, W, 3))
    for k in range(8): a[:, k * 256:(k + 1) * 256] = (176, 38, 30) if k % 2 == 0 else (226, 222, 212)
    a *= 1 + .05 * noise(H, W, 26, 21)[..., None]; wear = np.clip(noise(H, W, (3, 9), 22) * .5 + noise(H, W, (14, 30), 23) * .5 - 1.05, 0, 1)[..., None]; a = a * (1 - wear) + con * wear
    v = np.linspace(0, 1, H)[:, None, None]; rub = np.exp(-(v / .34) ** 2) * np.clip(.24 + .13 * noise(H, W, (6, 60), 24), 0, .5)[..., None]; a = a * (1 - rub) + np.array([52, 47, 44]) * rub
    for k in range(9): x = k * 256; a[:, max(x - 2, 0):x + 2] *= .72
    save(a, 'kerb.jpg', 92)


def ground():
    """Grass: one big soft picture of the whole site (what grows where) with a scanned close-up tiled over it by the game"""
    det = cc('sparse_grass', 1024); dry = retone(cc('withered_grass', 1024), (150, 140, 96), 1.0); m = np.clip(.5 + .5 * noise(1024, 1024, 60, 51), .1, .9)[..., None]; det = retone(det, (104, 100, 62), .8) * m + dry * .92 * (1 - m)
    save(det, 'grass_detail.jpg', 90); lin = ((det / 255) ** 2.2).mean((0, 1)); json.dump({'mean': np.round(lin, 4).tolist()}, open(f'{OUT}/grass.json', 'w'))
    q = np.clip(.5 + .3 * noise(1024, 1024, 60, 71) + .2 * noise(1024, 1024, 18, 72), 0, 1)[..., None]; w = np.clip(noise(1024, 1024, 34, 73) + .6 * noise(1024, 1024, 9, 74) - .35, 0, 1)[..., None]; save((np.array([98, 98, 64]) * (1 - q) + np.array([136, 124, 88]) * q) * (1 - w * .85) + np.array([54, 62, 46]) * w * .85, 'grass_far.jpg')
    s = retone(cc('gravelly_sand', 1024), (178, 146, 106), .8); save(s, 'sand.jpg', 90); save(retone(cc('red_brick', 512), (150, 92, 74), .9), 'brick.jpg'); save(retone(cc('clay_roof_tiles', 512), (146, 78, 54), .9), 'tiles.jpg')
    # a cutting's face: layered brown rock, ochre earth between, dry grass holding on in tufts
    n = 1024; lay = noise(n, n, (5, 90), 81) + .7 * noise(n, n, (14, 160), 82); chip = noise(n, n, (3, 6), 83); blot = noise(n, n, (60, 80), 84); tuft = np.clip(noise(n, n, (10, 14), 85) + .8 * noise(n, n, (40, 60), 86) - .9, 0, 1); f = np.clip(.5 + .28 * lay + .14 * chip, 0, 1)[..., None]; e = np.clip(blot - .2, 0, 1)[..., None]
    c = np.array([52, 43, 35]) * (1 - f) + np.array([112, 92, 71]) * f; c = c * (1 - .75 * e) + np.array([133, 97, 62]) * (.7 + .45 * f) * .75 * e; tu = (tuft * (.75 + .25 * noise(n, n, (7, 1.5), 87)))[..., None].clip(0, 1); c = c * (1 - tu) + np.array([124, 116, 76]) * (.8 + .3 * f) * tu; c *= (1 - .45 * np.clip(-lay - 1.1, 0, 1))[..., None]; save(retone(cc('rock_face_03', 1024), (104, 88, 71), 1.08), 'cliff.jpg', 90)
    t = retone(np.clip(cc('corrugated_iron', 512), 0, 255), (196, 198, 196), 1.0); u = np.arange(512); t *= (1 + .10 * np.sin(u / 512 * 2 * np.pi * 26))[None, :, None]; save(t, 'iron.jpg'); save(retone(cc('concrete_wall_001', 512), (188, 184, 174), 1.0), 'render.jpg'); save(retone(cc('sandy_gravel', 512), (150, 126, 96), 1.2), 'dirt.jpg')
    b = retone(cc('bark_bluegum', 512), (168, 156, 140), .8); save(b, 'bark.jpg', 88)


def metal():
    """Fence mesh (alpha), armco, tyre stacks, facades"""
    n = 256; a = np.zeros((n, n, 4), np.uint8); im = Image.fromarray(a); d = ImageDraw.Draw(im)
    for k in range(-n, 2 * n, 32): d.line([(k, 0), (k + n, n)], fill=(150, 152, 155, 255), width=3); d.line([(k, n), (k + n, 0)], fill=(150, 152, 155, 255), width=3)
    im.save(f'{OUT}/fence.png')
    v = np.linspace(0, 1, 128)[:, None]; w = 170 + 34 * np.cos(v * 4 * np.pi) - 40 * np.exp(-((v - .5) / .06) ** 2); a = np.repeat(np.repeat(w, 512, 1)[..., None], 3, 2) * (1 + .03 * noise(128, 512, 7, 61)[..., None]); a[:, ::128] *= .7; save(a, 'armco.jpg')
    W, H = 256, 320; a = np.zeros((H, W, 3)); y = np.arange(H) % 64 / 64; prof = np.sqrt(np.clip(1 - (2 * y - 1) ** 2, 0, 1)); x = np.linspace(-1, 1, W); a[:] = (14 + 34 * prof)[:, None, None]; tread = (np.abs((np.arange(W) % 16) - 8) < 2)[None, :] * (np.abs(y - .5) < .28)[:, None]; a *= (1 - .4 * tread)[..., None]; a *= (1 + .10 * noise(H, W, 9, 62))[..., None]; a += np.array([4, 2, 0]); save(a, 'tyres.jpg')
    # pit building: a garage bay (4 m), an office bay and a hotel bay, side by side
    im = Image.new('RGB', (1536, 512), (222, 222, 218)); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 511, 511], fill=(214, 214, 210)); d.rectangle([28, 96, 483, 511], fill=(58, 62, 66)); [d.line([(28, q), (483, q)], fill=(80, 84, 88), width=3) for q in range(130, 511, 44)]; d.rectangle([0, 0, 511, 70], fill=(196, 30, 34))
    d.rectangle([512, 60, 1023, 430], fill=(46, 62, 74)); [d.rectangle([q - 5, 50, q + 5, 440], fill=(228, 228, 224)) for q in (516, 640, 768, 896, 1020)]; d.polygon([(560, 430), (700, 60), (790, 60), (650, 430)], fill=(70, 92, 108)); d.rectangle([512, 440, 1023, 511], fill=(236, 236, 232))
    d.rectangle([1024, 0, 1535, 511], fill=(232, 230, 224)); d.rectangle([1060, 110, 1260, 470], fill=(44, 58, 70)); d.rectangle([1300, 150, 1490, 400], fill=(52, 66, 78)); d.rectangle([1040, 400, 1280, 470], fill=(180, 184, 186)); d.line([(1160, 110), (1160, 470)], fill=(220, 220, 216), width=6)
    save(np.asarray(im).astype(float) * (1 + .015 * noise(512, 1536, 20, 63)[..., None]), 'facade.jpg', 92); q = np.asarray(im).astype(float); glass = (q.max(-1) < 125) & (q[..., 2] > q[..., 0] + 10); on = np.repeat(np.repeat(np.random.default_rng(9).random((4, 12)) < .62, 128, 0), 128, 1); save(np.where((glass & on)[..., None], np.array([255, 214, 150]) * (.75 + .1 * noise(512, 1536, 30, 64))[..., None], 0), 'facade_lit.jpg', 88)
    cells = [Image.open(f'{ROOT}/art/cut/garage{i}.png').convert('RGB').resize((1024, 512), Image.LANCZOS) for i in range(3)]; door = np.tile((np.arange(512) % 34 / 34)[:, None], (1, 1024)); door = Image.fromarray((np.array([150, 153, 156]) * (.78 + .22 * np.sin(door * np.pi))[..., None]).clip(0, 255).astype(np.uint8)); gar = Image.new('RGB', (1024, 2048)); [gar.paste(c, (0, i * 512)) for i, c in enumerate([*cells, door])]; save(gar, 'garages.jpg', 88)
    # house wall bay (3 m): window in weatherboard / brick / render, one row each
    im = Image.new('RGB', (768, 256)); d = ImageDraw.Draw(im)
    for k, c in enumerate(((206, 200, 186), (156, 98, 78), (226, 220, 206))):
        d.rectangle([k * 256, 0, k * 256 + 255, 255], fill=c); [d.line([(k * 256, q), (k * 256 + 255, q)], fill=tuple(int(v * .88) for v in c), width=2) for q in range(0, 256, 12 if k < 2 else 300)]
        d.rectangle([k * 256 + 70, 60, k * 256 + 186, 160], fill=(240, 240, 236)); d.rectangle([k * 256 + 78, 68, k * 256 + 178, 152], fill=(48, 62, 74)); d.line([(k * 256 + 128, 68), (k * 256 + 128, 152)], fill=(240, 240, 236), width=5); d.polygon([(k * 256 + 84, 150), (k * 256 + 110, 70), (k * 256 + 122, 70), (k * 256 + 98, 150)], fill=(84, 104, 118))
    save(im, 'house.png'); q = np.asarray(im).astype(float); w = (np.abs(q - np.array([48, 62, 74])).sum(-1) < 90); save(np.where(w[..., None], np.array([255, 206, 132]), 0), 'house_lit.jpg', 88)
    # seats with people: rows of red seats, some filled
    r = np.random.default_rng(5); im = Image.new('RGB', (512, 512), (120, 122, 124)); d = ImageDraw.Draw(im)
    for y in range(0, 512, 64):
        for x in range(0, 512, 32): d.rounded_rectangle([x + 3, y + 14, x + 28, y + 54], 5, fill=(178, 34, 34))
    save(im, 'seats.png')


if __name__ == '__main__':
    import sys
    from concurrent.futures import ProcessPoolExecutor
    for q in (HEAD, WIDE, ITAL): font(q, 20)
    jobs = [q for q in (asphalt, ground, metal, kerbs) if len(sys.argv) < 2 or q.__name__ in sys.argv[1:]]
    with ProcessPoolExecutor(4) as ex: [f.result() for f in [ex.submit(q) for q in jobs]]
    print(sorted(os.listdir(OUT)))
