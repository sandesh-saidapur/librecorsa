"""After build_blender_track.py: put the sectors where the lap's character changes, not at thirds, and name the
corners the builder left as "Turn N".

    python3 scripts/postprocess.py <librecorsa>/public/tracks/bathurst/track_data.json

Sector 1: the start, Hell Corner and the climb to the top of The Cutting.
Sector 2: across the top and down through Skyline, the Esses, the Dipper and Forrest's Elbow.
Sector 3: Conrod Straight, The Chase and Murray's Corner to the line.
"""
import json, os, math, sys

# distances from Hell Corner's apex (the survey line's start), turned into built lap distance below
SPLITS_HELL = (1760.0, 3610.0)
NAMES_HELL = [(1784, 'Reid Park'), (3356, 'The Dipper'), (3756, 'Conrod Straight')]
# What each corner asks of the driver, by distance from Hell Corner's apex (m along the survey line)
NOTES_HELL = [
    (24, 'The end of Pit Straight: brake hard for the 90° left, clip the inside kerb and use all the road on exit, '
         'because the climb up Mountain Straight starts here.'),
    (1139, 'Heavy braking uphill at the top of Mountain Straight for a right that tightens. Apex late; the wall waits '
           'on the outside of the exit.'),
    (1639, 'A steep, slow left between banks of rock, climbing through the apex. Be patient with the throttle: the '
           'rear steps out as the road rises.'),
    (1784, 'Onto the top of the mountain: a fast right that opens towards the walls.'),
    (1979, 'The second part of Reid Park, a longer right. Keep the car to the left for the run along the ridge.'),
    (2069, 'A left flick out of Reid Park, flat in most cars.'),
    (2189, 'Fast left along the ridge; the walls sit right at the edge of the road.'),
    (2329, 'A long left, quicker than it looks. Commit early: the wall is on the outside all the way round.'),
    (2654, 'A blind left over a crest at high speed. Turn in before you can see the apex; the car goes light over the '
           'top.'),
    (2964, 'The highest point of the lap: a right over the crest, then the road drops away into the Esses. Brake '
           'before the crest, not on it.'),
    (3004, 'A left as the road plunges downhill. The car is light: brake in a straight line wherever you can.'),
    (3094, 'A right, still falling steeply, setting the car up for the Dipper.'),
    (3159, 'A steep left with a sudden drop through the apex and walls on both sides. Pick your line before the road '
           'falls away.'),
    (3204, 'The right on the way out of the Dipper; let the car run out towards the wall on the descent.'),
    (3324, 'A fast left kink on the run down to Forrest\'s Elbow.'),
    (3399, 'A right kink before the Elbow: put the car on the right for the braking zone.'),
    (3529, 'A slow left onto Conrod Straight. A good exit is worth time all the way down the straight.'),
    (3724, 'The kink on Conrod: flat out, then over the humps where the car goes light.'),
    (5143, 'The heaviest braking of the lap, from top speed for the left of the Chase. Brake in a straight line '
           'after the fast right.'),
    (5228, 'The right that ends the Chase; get the car straight for the short run to Murray\'s.'),
    (5707, 'A slow left onto Pit Straight. Brake late, apex late and be on the power early for the run past the '
           'pits.'),
]
# Corners the builder matched to the wrong override: renamed whatever they are called
RENAME_HELL = [(2964, "Brock's Skyline")]
_SC = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'export', 'scene.json')))
START_FROM_HELL = _SC['iStart']  # the start line's sample on the survey line (prepare_scene.py)
SURVEY_N = _SC['n']


def built_s(s_hell, L):
    return ((s_hell - START_FROM_HELL) % SURVEY_N) * L / SURVEY_N


def gate(smp):
    p, t, hw, b = smp['p'], smp['t'], smp['w'] / 2, smp['b']
    rx, rz = -t[2], t[0]
    n = math.hypot(rx, rz) or 1.0
    rx, rz = rx / n, rz / n
    left = [p[0] - rx * hw, p[1] + math.sin(b) * hw, p[2] - rz * hw]
    right = [p[0] + rx * hw, p[1] - math.sin(b) * hw, p[2] + rz * hw]
    return {'s': smp['s'], 'left': [round(v, 3) for v in left], 'right': [round(v, 3) for v in right],
            'normal': [round(v, 5) for v in t]}


def main(path):
    d = json.load(open(path))
    L = d['metadata']['lengthMeters']
    samples = d['samples']
    b1, b2 = (built_s(s, L) for s in SPLITS_HELL)
    bounds = [0.0, b1, b2, L]
    def idx(s):
        return min(range(len(samples)), key=lambda i: abs(samples[i]['s'] - s))
    d['sectors'] = [{'id': q + 1, 'startS': round(bounds[q], 2), 'endS': round(bounds[q + 1], 2),
                     'gate': gate(samples[idx(bounds[q]) % len(samples)])} for q in range(3)]
    for smp in samples:
        smp['sec'] = 1 if smp['s'] < b1 else 2 if smp['s'] < b2 else 3
    named = [(built_s(s, L), n) for s, n in NAMES_HELL]
    for t in d['turns']:
        t['sector'] = 1 if t['sApprox'] < b1 else 2 if t['sApprox'] < b2 else 3
        if t['name'].startswith('Turn '):
            s0, n = min(named, key=lambda q: abs(q[0] - t['sApprox']))
            if abs(s0 - t['sApprox']) < 120:
                t['name'] = t['complexName'] = n
                t['description'] = t['description']
    for s_h, text in NOTES_HELL:
        s0 = built_s(s_h, L)
        t = min(d['turns'], key=lambda q: abs(q['sApprox'] - s0))
        if abs(t['sApprox'] - s0) < 40:
            t['description'] = text
    for s_h, n in RENAME_HELL:
        s0 = built_s(s_h, L)
        t = min(d['turns'], key=lambda q: abs(q['sApprox'] - s0))
        if abs(t['sApprox'] - s0) < 40:
            t['name'] = t['complexName'] = n
    with open(path, 'w') as f:
        json.dump(d, f, separators=(',', ':'))
    left = [t['name'] for t in d['turns'] if t['name'].startswith('Turn ')]
    print(f'sectors at {b1:.0f} / {b2:.0f} m of {L:.0f}; generic names left: {left or "none"}')


if __name__ == '__main__':
    main(sys.argv[1])
