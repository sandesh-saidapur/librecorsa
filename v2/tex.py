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
    save(a, 'asphalt_road.jpg', 88); b = retone(cc('asphalt_pit_lane', 1024), (98, 93, 87), .7) * (1 + .04 * noise(1024, 1024, 90, 6)[..., None]); save(b, 'asphalt_side.jpg', 88)


def kerbs():
    """Eight blocks along u; red/white paint worn through to concrete, rubber on the road side (v = 0)"""
    W, H = 2048, 256; con = retone(np.tile(cc('concrete_wall_001', 512)[:256], (1, 4, 1)), (150, 146, 138), 1.4); a = np.zeros((H, W, 3))
    for k in range(8): a[:, k * 256:(k + 1) * 256] = (176, 38, 30) if k % 2 == 0 else (226, 222, 212)
    a *= 1 + .05 * noise(H, W, 26, 21)[..., None]; wear = np.clip(noise(H, W, (3, 9), 22) * .5 + noise(H, W, (14, 30), 23) * .5 - 1.05, 0, 1)[..., None]; a = a * (1 - wear) + con * wear
    v = np.linspace(0, 1, H)[:, None, None]; rub = np.exp(-(v / .34) ** 2) * np.clip(.24 + .13 * noise(H, W, (6, 60), 24), 0, .5)[..., None]; a = a * (1 - rub) + np.array([52, 47, 44]) * rub
    for k in range(9): x = k * 256; a[:, max(x - 2, 0):x + 2] *= .72
    save(a, 'kerb.jpg', 92)


BRANDS = {  # key: (background, text colour, words, second colour, face)
    'A': ((196, 28, 30), (255, 255, 255), 'REDGUM TYRES', (120, 10, 14), HEAD), 'B': ((226, 104, 24), (255, 255, 255), 'OCHRE OILS', (40, 32, 30), WIDE), 'C': ((190, 24, 34), (255, 226, 60), 'WATTLEBIRD', (255, 226, 60), ITAL),
    'D': ((24, 34, 84), (255, 255, 255), 'SOUTHERN ARC', (90, 160, 230), WIDE), 'E': ((24, 84, 170), (255, 255, 255), 'KOOKABURRA KARTS', (240, 124, 30), ITAL), 'F': ((200, 30, 36), (255, 255, 255), 'BILLYCART CO.', (250, 200, 60), HEAD),
    'G': ((22, 30, 72), (255, 255, 255), 'MOUNTAIN RADIO', (230, 50, 50), WIDE), 'H': ((26, 26, 28), (240, 240, 240), 'BLACKWOOD BRAKES', (200, 160, 50), HEAD), 'I': ((24, 62, 150), (255, 255, 255), 'TRIPLE COCKATOO', (206, 34, 40), ITAL),
    'J': ((92, 46, 140), (255, 255, 255), "SADA'S BAKERY", (250, 206, 84), HEAD), 'K': ((30, 32, 40), (240, 240, 235), 'NIGHTJAR LAMPS', (120, 220, 200), WIDE), 'L': ((234, 234, 230), (200, 36, 36), 'SUNNY PADDOCK FRUIT', (248, 196, 40), HEAD),
    'M': ((24, 24, 26), (255, 255, 255), 'MAGPIE MOTORS', (150, 150, 155), WIDE), 'N': ((236, 236, 232), (190, 30, 34), 'LIBRECORSA', (30, 30, 34), ITAL), 'O': ((28, 58, 156), (250, 214, 40), 'LIBRECORSA', (250, 214, 40), ITAL),
    'P': ((28, 30, 38), (255, 210, 70), 'ECHIDNA TOOLS', (255, 210, 70), HEAD), 'Q': ((20, 36, 92), (255, 255, 255), 'SOUTHERLY FREIGHT', (110, 190, 240), ITAL), 'R': ((108, 178, 220), (255, 255, 255), 'PLATYPUS POOLS', (20, 70, 130), HEAD),
    'S': ((22, 22, 24), (236, 236, 236), 'BLACKWOOD BRAKES', (206, 40, 40), HEAD), 'T': ((192, 26, 32), (255, 255, 255), 'REDGUM TYRES', (255, 255, 255), HEAD), 'U': ((24, 24, 26), (120, 230, 120), 'GECKO GRIP', (120, 230, 120), WIDE),
    'V': ((24, 34, 90), (250, 212, 40), 'WESTERN PLAINS CO-OP', (250, 212, 40), HEAD), 'W': ((196, 30, 34), (20, 20, 20), 'BILLYCART CO.', (20, 20, 20), HEAD), 'X': ((18, 106, 62), (255, 255, 255), 'GREENHOOD GARDENS', (180, 224, 90), WIDE),
    'Y': ((188, 26, 34), (255, 255, 255), 'THE BIG LAMINGTON', (110, 60, 40), HEAD)}
PLAIN = {'tan': (170, 160, 142), 'grey': (146, 143, 137), 'whiteplain': (214, 212, 204), 'tyreblue': (32, 66, 150), 'pitwall': (226, 226, 222), 'black': (30, 30, 32)}
ROWS = [*BRANDS, *PLAIN]                 # 31 rows of 128 px: 16 m x 1 m of wall each


def sign(d, box, key, reps=1, pad=.2):
    bg, fg, words, two, face = BRANDS[key]; x0, y0, x1, y1 = box; w = (x1 - x0) / reps; h = y1 - y0
    for r in range(reps):
        a = x0 + w * r; size = int(h * (1 - 2 * pad)); f = font(face, size); tw = d.textlength(words, font=f); room = w - h * 1.5
        if tw > room: size = int(size * room / tw); f = font(face, size); tw = d.textlength(words, font=f)
        cx = a + (w - tw - h * .8) / 2; cy = (y0 + y1) / 2; q = h * .27; kind = sum(map(ord, words)) % 4          # a small mark, then the name
        if kind == 0: d.ellipse([cx, cy - q, cx + 2 * q, cy + q], fill=two); d.ellipse([cx + q * .55, cy - q * .45, cx + q * 1.45, cy + q * .45], fill=bg)
        elif kind == 1: d.polygon([(cx, cy + q), (cx + q, cy - q), (cx + 2 * q, cy + q)], fill=two)
        elif kind == 2: [d.polygon([(cx + k * q * .7, cy + q), (cx + k * q * .7 + q * .7, cy - q), (cx + k * q * .7 + q * 1.1, cy - q), (cx + k * q * .7 + q * .4, cy + q)], fill=two) for k in range(3)]
        else: d.rectangle([cx, cy - q, cx + 2 * q, cy + q], fill=two); d.polygon([(cx + q * .4, cy + q * .5), (cx + q, cy - q * .6), (cx + q * 1.6, cy + q * .5)], fill=bg)
        d.text((cx + h * .8, cy), words, font=f, fill=fg, anchor='lm')


def walls():
    W, RH = 2048, 128; n = len(ROWS); im = Image.new('RGB', (W, 4096), (140, 138, 132)); d = ImageDraw.Draw(im)
    for k, key in enumerate(ROWS):
        y = k * RH; bg = BRANDS[key][0] if key in BRANDS else PLAIN[key]; d.rectangle([0, y, W, y + RH - 1], fill=bg)
        if key in BRANDS:
            two = BRANDS[key][3]
            if key in 'EIORV': [d.rectangle([p * 512 + 380, y, p * 512 + 511, y + RH - 1], fill=two if (p % 2 == 0) else BRANDS[key][1]) for p in range(4)]
            for p in range(2 if key not in 'EIORV' else 4): w = W // (2 if key not in 'EIORV' else 4); sign(d, (p * w + 8, y + 6, p * w + (w - 8 if key not in 'EIORV' else 376), y + RH - 10), key)
    a = np.asarray(im).astype(float); con = np.tile(cc('concrete_wall_001', 1024).mean(-1), (4, 2)); con = con / con.mean(); a *= (.55 + .45 * con)[..., None]
    v = (np.arange(4096) % RH / RH)[:, None]; dirt = np.exp(-((1 - v) / .16) ** 2) * (.34 + .14 * noise(4096, W, (3, 40), 31)) + np.exp(-(v / .05) ** 2) * .12; dirt = np.clip(dirt + np.clip(noise(4096, W, (16, 2.2), 32) - 1.9, 0, 1) * .22, 0, .7)[..., None]
    a = a * (1 - dirt) + np.array([72, 64, 54]) * dirt; scuff = np.clip(noise(4096, W, (1.0, 26), 33) - 2.4, 0, 1) * np.exp(-((v - .6) / .25) ** 2); a = a * (1 - scuff[..., None] * .7) + 30 * scuff[..., None] * .7
    for j in range(4): a[:, max(j * 512 - 2, 0):j * 512 + 2] *= .55            # joints between the 4 m blocks
    save(a, 'walls.jpg', 90); json.dump({k: i for i, k in enumerate(ROWS)}, open(f'{OUT}/walls.json', 'w'))


def boards():
    """Billboards, bridge banners and corner names: one atlas, cells of 1024 x 256"""
    cells = [('brand', k) for k in BRANDS] + [('word', w) for w in ('MOUNT PANORAMA', 'THE ESSES', 'SULMAN PARK', 'McPHILLAMY PARK', 'GRIFFINS BEND', 'THE CUTTING', 'THE DIPPER', "FORREST'S ELBOW", 'SKYLINE', 'BATHURST', 'RACE CONTROL', 'MOUNTAIN')]
    im = Image.new('RGB', (2048, 5120), (30, 30, 32)); d = ImageDraw.Draw(im); idx = {}
    for i, (t, k) in enumerate(cells):
        x, y = (i % 2) * 1024, (i // 2) * 256; idx[k] = [x / 2048, y / 5120, (x + 1024) / 2048, (y + 256) / 5120]
        if t == 'brand': d.rectangle([x, y, x + 1023, y + 255], fill=BRANDS[k][0]); d.rectangle([x, y + 236, x + 1023, y + 255], fill=BRANDS[k][3]); sign(d, (x + 10, y + 20, x + 1014, y + 230), k, pad=.26)
        else: d.rectangle([x, y, x + 1023, y + 255], fill=(238, 238, 234)); f = font(HEAD, 150); w = d.textlength(k, font=f); f = font(HEAD, int(min(150, 150 * 960 / w))); d.text((x + 512, y + 128), k, font=f, fill=(24, 26, 34), anchor='mm')
    for n_, (lab, bg, fg) in enumerate([('150', (235, 235, 230), (20, 20, 20)), ('100', (235, 235, 230), (20, 20, 20)), ('50', (235, 235, 230), (20, 20, 20)), ('200', (235, 235, 230), (20, 20, 20)), ('40', (255, 255, 255), (20, 20, 20)), ('P', (30, 80, 170), (255, 255, 255))]):
        x, y = n_ * 256, 5120 - 256; idx[f'#{lab}'] = [x / 2048, y / 5120, (x + 256) / 2048, 1.0]; d.rectangle([x, y, x + 255, y + 255], fill=bg)
        if lab == '40': d.ellipse([10, 0, 0, 0] if False else [x + 14, y + 14, x + 242, y + 242], outline=(200, 20, 30), width=26)
        d.text((x + 128, y + 128), lab, font=font(HEAD, 130 if len(lab) > 2 else 150), fill=fg, anchor='mm')
    a = np.asarray(im).astype(float); a *= 1 + .02 * noise(5120, 2048, (30, 30), 41)[..., None]; save(a, 'boards.jpg', 90); json.dump(idx, open(f'{OUT}/boards.json', 'w'))


def ground():
    """Grass: one big soft picture of the whole site (what grows where) with a scanned close-up tiled over it by the game"""
    det = cc('sparse_grass', 1024); dry = retone(cc('withered_grass', 1024), (150, 140, 96), 1.0); m = np.clip(.5 + .5 * noise(1024, 1024, 60, 51), .1, .9)[..., None]; det = retone(det, (104, 100, 62), .8) * m + dry * .92 * (1 - m)
    save(det, 'grass_detail.jpg', 90); lin = ((det / 255) ** 2.2).mean((0, 1)); json.dump({'mean': np.round(lin, 4).tolist()}, open(f'{OUT}/grass.json', 'w'))
    q = np.clip(.5 + .3 * noise(1024, 1024, 60, 71) + .2 * noise(1024, 1024, 18, 72), 0, 1)[..., None]; w = np.clip(noise(1024, 1024, 34, 73) + .6 * noise(1024, 1024, 9, 74) - .35, 0, 1)[..., None]; save((np.array([98, 98, 64]) * (1 - q) + np.array([136, 124, 88]) * q) * (1 - w * .85) + np.array([54, 62, 46]) * w * .85, 'grass_far.jpg')
    s = retone(cc('gravelly_sand', 1024), (178, 146, 106), .8); save(s, 'sand.jpg', 90); save(retone(cc('red_brick', 512), (150, 92, 74), .9), 'brick.jpg'); save(retone(cc('clay_roof_tiles', 512), (146, 78, 54), .9), 'tiles.jpg')
    # a cutting's face: layered brown rock, ochre earth between, dry grass holding on in tufts
    n = 1024; lay = noise(n, n, (5, 90), 81) + .7 * noise(n, n, (14, 160), 82); chip = noise(n, n, (3, 6), 83); blot = noise(n, n, (60, 80), 84); tuft = np.clip(noise(n, n, (10, 14), 85) + .8 * noise(n, n, (40, 60), 86) - .9, 0, 1); f = np.clip(.5 + .28 * lay + .14 * chip, 0, 1)[..., None]; e = np.clip(blot - .2, 0, 1)[..., None]
    c = np.array([52, 43, 35]) * (1 - f) + np.array([112, 92, 71]) * f; c = c * (1 - .75 * e) + np.array([133, 97, 62]) * (.7 + .45 * f) * .75 * e; tu = (tuft * (.75 + .25 * noise(n, n, (7, 1.5), 87)))[..., None].clip(0, 1); c = c * (1 - tu) + np.array([124, 116, 76]) * (.8 + .3 * f) * tu; c *= (1 - .45 * np.clip(-lay - 1.1, 0, 1))[..., None]; save(np.clip(c * .78, 0, 255), 'cliff.jpg', 88)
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
    save(np.asarray(im).astype(float) * (1 + .015 * noise(512, 1536, 20, 63)[..., None]), 'facade.jpg', 92)
    # house wall bay (3 m): window in weatherboard / brick / render, one row each
    im = Image.new('RGB', (768, 256)); d = ImageDraw.Draw(im)
    for k, c in enumerate(((206, 200, 186), (156, 98, 78), (226, 220, 206))):
        d.rectangle([k * 256, 0, k * 256 + 255, 255], fill=c); [d.line([(k * 256, q), (k * 256 + 255, q)], fill=tuple(int(v * .88) for v in c), width=2) for q in range(0, 256, 12 if k < 2 else 300)]
        d.rectangle([k * 256 + 70, 60, k * 256 + 186, 160], fill=(240, 240, 236)); d.rectangle([k * 256 + 78, 68, k * 256 + 178, 152], fill=(48, 62, 74)); d.line([(k * 256 + 128, 68), (k * 256 + 128, 152)], fill=(240, 240, 236), width=5); d.polygon([(k * 256 + 84, 150), (k * 256 + 110, 70), (k * 256 + 122, 70), (k * 256 + 98, 150)], fill=(84, 104, 118))
    save(im, 'house.png')
    # seats with people: rows of red seats, some filled
    r = np.random.default_rng(5); im = Image.new('RGB', (512, 512), (120, 122, 124)); d = ImageDraw.Draw(im)
    for y in range(0, 512, 64):
        for x in range(0, 512, 32): d.rounded_rectangle([x + 3, y + 14, x + 28, y + 54], 5, fill=(178, 34, 34))
    save(im, 'seats.png')


if __name__ == '__main__':
    import sys
    from concurrent.futures import ProcessPoolExecutor
    for q in (HEAD, WIDE, ITAL): font(q, 20)
    jobs = [q for q in (walls, asphalt, boards, ground, metal, kerbs) if len(sys.argv) < 2 or q.__name__ in sys.argv[1:]]
    with ProcessPoolExecutor(4) as ex: [f.result() for f in [ex.submit(q) for q in jobs]]
    print(sorted(os.listdir(OUT)))
