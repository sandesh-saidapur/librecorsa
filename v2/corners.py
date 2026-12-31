"""All 23 official turns (the importer joins or drops the slight ones). Numbers and angles as on Motorsport Australia's 2023
circuit diagram; positions are the peaks of bend measured on the finished road. Names and sample numbering only: the road
itself is not touched."""
import json, math, os
import numpy as np
LC = os.environ.get('LC', os.path.expanduser('~/Documents/librecorsa')); p = f'{LC}/public/tracks/bathurst/track_data.json'; d = json.load(open(p)); S = d['samples']; n = len(S); ds = d['metadata']['sampleSpacingM']
# where, way, official angle, name, note (None: the note already written for that corner)
T = [(230, 'L', 88, 'Hell Corner', None), (1335, 'R', 109, 'Griffins Bend', None), (1755, 'L', 38, 'The Cutting', 'The kink into The Cutting, between the first rock walls: settle the car with the brakes here, before the big stop for the main left.'), (1850, 'L', 113, 'The Cutting', None), (1975, 'R', 46, 'Reid Park', None), (2155, 'R', 50, 'Reid Park', None),
     (2265, 'L', 15, 'Reid Park', 'A left flick out of Reid Park, flat in most cars.'), (2410, 'L', 22, 'Sulman Park', None), (2530, 'L', 47, 'Sulman Park', None), (2875, 'L', 55, 'McPhillamy Park', None), (3150, 'R', 29, "Brock's Skyline", None), (3225, 'L', 39, 'The Esses', None), (3280, 'R', 78, 'The Esses', None), (3360, 'L', 70, 'The Dipper', None),
     (3410, 'R', 43, 'The Dipper', None), (3530, 'L', 17, 'The Dipper', None), (3605, 'R', 38, "Forrest's Elbow", None), (3730, 'L', 116, "Forrest's Elbow", None), (3955, 'L', 17, 'Conrod Straight', 'The kink at the top of Conrod: flat out, then over the humps where the car goes light.'), (5065, 'R', 16, 'The Chase', 'The fast right into the Chase at top speed: flat for the brave, and the car must be straight again before the heaviest stop of the lap.'),
     (5345, 'L', 69, 'The Chase', None), (5455, 'R', 52, 'The Chase', None), (5910, 'L', 87, "Murray's Corner", None)]
q = np.array([(s['p'][0], s['p'][2]) for s in S]); h = np.arctan2(*(np.roll(q, -1, 0) - q).T[::-1]); k = (np.roll(h, -1) - h + math.pi) % (2 * math.pi) - math.pi; w = np.array([1, 2, 3, 4, 3, 2, 1]) / 16; ks = sum(np.roll(k, -j) * a for j, a in zip(range(-3, 4), w)) / ds; old = d['turns']; out = []; of = np.zeros(n, int); rng = []
for s0, way, _, _, _ in T:                                       # the span of each bend: same way, tighter than 500 m
    sg = 1 if way == 'R' else -1; i0 = int(round(s0 / ds)); i = max(range(i0 - 5, i0 + 6), key=lambda j: ks[j % n] * sg); a = b = i
    while ks[(a - 1) % n] * sg > 1 / 500: a -= 1
    while ks[(b + 1) % n] * sg > 1 / 500: b += 1
    rng.append([a, i, b])
for u, v in zip(rng, rng[1:]):                                   # two bends the same way in one go part where the road is straightest
    if u[2] >= v[0]: m = min(range(u[1] + 1, v[1]), key=lambda j: abs(ks[j])); u[2], v[0] = m, m + 1
for num, ((s0, way, ang, name, note), (a, i, b)) in enumerate(zip(T, rng), 1):
    of[a:b + 1] = num; e = min(old, key=lambda t: abs(t['sApprox'] - s0)); same = abs(e['sApprox'] - s0) < 40; r = 1 / abs(ks[i]); v = min(330.0, math.sqrt(3.2 * 9.81 * r) * 3.6); got = abs(math.degrees(k[a:b + 1].sum())); s = S[i]
    t = dict(e) if same else {}; t |= {'number': num, 'name': name, 'complexName': name, 'sector': s['sec'], 'elevationM': round(s['p'][1] - d['metadata']['modelOffset'][1], 1) if not same else e['elevationM'], 'bankingDeg': round(math.degrees(s['b']), 1), 'apexSpeedKmh': int(round(v)), 'gear': int(np.clip(round(1 + v / 42), 2, 8)), 'direction': 'right' if way == 'R' else 'left', 'radiusM': int(round(r)), 'angleDeg': int(round(got)), 'description': note or e['description'], 'sApprox': int(round(s['s']))}
    if not note and not same: raise SystemExit(f'no note for turn {num}')
    out.append(t)
assert len(out) == 23 and all(a['sApprox'] < b['sApprox'] for a, b in zip(out, out[1:]))
for s, m in zip(S, of): s['turn'] = int(m)
d['turns'] = out; json.dump(d, open(p, 'w'), ensure_ascii=False, separators=(',', ':')); print('23 turns; angle here / official:', ' '.join(f"{t['number']}:{t['angleDeg']}/{q[2]}" for t, q in zip(out, T)))
