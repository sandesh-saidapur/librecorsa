"""CC0 product models, studio light and surface relief maps from Poly Haven, display fonts (SIL OFL) from google/fonts.
Everything the adverts and the relief maps are made of."""
import json, os, urllib.request, concurrent.futures as cf, sys
H = os.path.dirname(os.path.abspath(__file__)); UA = {'User-Agent': 'librecorsa-track-build/0.1'}
MODELS = 'croissant carrot_cake strawberry_chocolate_cake hamburger_buns lemon food_lime_01 food_apple_01 bananas food_pears_asian_01 adjustable_wrench combination_wrench ratchet_wrench Drill_01 metal_jerrycan oil_tin small_oil_can_01 old_tyre Lantern_01 watering_can_metal_01 vintage_radio_transceiver wooden_crate_01 cross_pein_hammer covered_car metal_tool_chest tool_cart portable_generator plastic_monobloc_chair_01'.split()
FONTS = {'Kanit-BlackItalic': 'ofl/kanit/Kanit-BlackItalic.ttf', 'Kanit-SemiBold': 'ofl/kanit/Kanit-SemiBold.ttf', 'Anton': 'ofl/anton/Anton-Regular.ttf', 'BarlowC-Bold': 'ofl/barlowcondensed/BarlowCondensed-Bold.ttf', 'BarlowC-BlackI': 'ofl/barlowcondensed/BarlowCondensed-BlackItalic.ttf', 'BarlowC-SemiBold': 'ofl/barlowcondensed/BarlowCondensed-SemiBold.ttf',
         'OleoScript': 'ofl/oleoscript/OleoScript-Bold.ttf', 'Lobster': 'ofl/lobster/Lobster-Regular.ttf', 'Pacifico': 'ofl/pacifico/Pacifico-Regular.ttf', 'AlfaSlab': 'ofl/alfaslabone/AlfaSlabOne-Regular.ttf', 'Righteous': 'ofl/righteous/Righteous-Regular.ttf', 'TitanOne': 'ofl/titanone/TitanOne-Regular.ttf', 'Michroma': 'ofl/michroma/Michroma-Regular.ttf',
         'RacingSans': 'ofl/racingsansone/RacingSansOne-Regular.ttf', 'BlackOps': 'ofl/blackopsone/BlackOpsOne-Regular.ttf', 'DMSerif': 'ofl/dmserifdisplay/DMSerifDisplay-Regular.ttf', 'Poppins-Black': 'ofl/poppins/Poppins-Black.ttf', 'Poppins-SemiBold': 'ofl/poppins/Poppins-SemiBold.ttf', 'Rubik': 'ofl/rubik/Rubik[wght].ttf', 'BowlbyOne': 'ofl/bowlbyone/BowlbyOne-Regular.ttf'}
MAPS = {'rock_face_03': 1024, 'asphalt_pit_lane': 1024, 'concrete_wall_001': 1024, 'gravelly_sand': 1024, 'sparse_grass': 1024, 'corrugated_iron': 512, 'red_brick': 512, 'clay_roof_tiles': 512}


def get(url, p):
    if os.path.exists(p) and os.path.getsize(p): return 0
    os.makedirs(os.path.dirname(p), exist_ok=True); b = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90).read(); open(p, 'wb').write(b); return len(b)


def api(n): return json.load(urllib.request.urlopen(urllib.request.Request(f'https://api.polyhaven.com/files/{n}', headers=UA), timeout=60))


def model(n):
    if os.path.exists(f'{H}/models/{n}/{n}.gltf'): return n, 0
    f = api(n)['gltf']['1k']['gltf']; t = 0
    for rel, q in f.get('include', {}).items(): assert '..' not in rel; t += get(q['url'], f'{H}/models/{n}/{rel}')
    return n, t + get(f['url'], f'{H}/models/{n}/{n}.gltf')


def maps(n):
    f = api(n); t = 0
    for k, w in (('nor_gl', 'nor'), ('Rough', 'rough'), ('Diffuse', 'diff')):
        if k in f: t += get(f[k]['1k']['jpg']['url'], f'{H}/../sources/cc0/{n}_{w}.jpg')
    return n, t


if __name__ == '__main__':
    with cf.ThreadPoolExecutor(8) as ex:
        jobs = [ex.submit(model, n) for n in MODELS] + [ex.submit(maps, n) for n in MAPS] + [ex.submit(lambda k, v: (k, get('https://raw.githubusercontent.com/google/fonts/main/' + v.replace('[', '%5B').replace(']', '%5D'), f'{H}/fonts/{k}.ttf')), k, v) for k, v in FONTS.items()] + [ex.submit(lambda: ('hdri', get('https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/studio_small_08_1k.hdr', f'{H}/models/studio.hdr')))]
        tot = 0
        for j in jobs:
            try: n, b = j.result(); tot += b
            except Exception as e: print('FAILED', type(e).__name__, str(e)[:120])
        print(f'{tot / 1e6:.0f} MB fetched')
