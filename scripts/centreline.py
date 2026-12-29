"""Mount Panorama centreline and height profile from open NSW survey data.

Inputs (sources/):
  nsw_roads.json      NSW Spatial Services, NSW Transport Theme layer 5 (RoadSegment)
  elev_layer2.json    NSW Spatial Services, NSW Elevation and Depth Theme layer 2 (2 m contours)
  osm_circuit.json    OpenStreetMap relation 6942508, used for corner names and as a cross-check only

Output (export/centreline.json): 1 m samples of x (east), y (north), z (AHD height) in a local
metre grid, plus the named sections' lap distances, and a report in reports/.
"""
import json, math, sys
import numpy as np
from scipy.interpolate import splprep, splev, CloughTocher2DInterpolator
from scipy.ndimage import gaussian_filter1d

ROOT = __file__.rsplit('/scripts/', 1)[0]
LAT0, LON0 = -33.448, 149.556
KX = 111412.84 * math.cos(math.radians(LAT0)) - 93.5 * math.cos(3 * math.radians(LAT0))
KY = 111132.92 - 559.82 * math.cos(2 * math.radians(LAT0)) + 1.175 * math.cos(4 * math.radians(LAT0))


def xy(lon, lat):
    return ((lon - LON0) * KX, (lat - LAT0) * KY)


def lonlat(x, y):
    return (LON0 + x / KX, LAT0 + y / KY)


def chain(paths):
    """Join polylines end to end into one closed loop, flipping pieces as needed."""
    paths = [list(p) for p in paths]
    loop = paths.pop(0)
    while paths:
        end = loop[-1]
        best, bi, flip = 1e9, -1, False
        for i, p in enumerate(paths):
            for f, q in ((False, p[0]), (True, p[-1])):
                d = math.dist(end, q)
                if d < best:
                    best, bi, flip = d, i, f
        if best > 25:
            print(f'warning: gap of {best:.1f} m while chaining', file=sys.stderr)
        p = paths.pop(bi)
        if flip:
            p = p[::-1]
        loop += p[1:] if best < 0.5 else p
    if math.dist(loop[0], loop[-1]) < 0.5:
        loop.pop()
    return loop


def polylen(P, closed=True):
    P = np.asarray(P)
    d = np.linalg.norm(np.diff(np.vstack([P, P[:1]]) if closed else P, axis=0), axis=1)
    return d.sum()


def nsw_loop():
    d = json.load(open(f'{ROOT}/sources/nsw_roads.json'))
    names = {'CONROD STRAIGHT', 'MOUNTAIN STRAIGHT', 'BROCKS SKYLINE', 'PIT STRAIGHT'}
    paths = []
    for f in d['features']:
        if f['attributes']['roadnamebase'] in names:
            for p in f['geometry']['paths']:
                paths.append([xy(*q) for q in p])
    loop = chain(paths)
    # Pit Straight: the RoadSegment follows the public road up to 22 m north of the circuit's straight.
    # Replace it with the straight traced from NSW imagery (reports/grid_pitA.jpg, grid_pitB.jpg, grid_hell.jpg), Murray's exit to Hell Corner.
    # Murray's Corner itself is the middle of the road between its inner kerb and outer edge line (reports/murray_hi.jpg).
    traced = [(468.5, 870), (471.2, 878), (473.0, 885), (473.6, 892), (474.2, 900), (473.8, 906), (472.3, 912), (468.8, 918),
              (463.5, 922.8), (456.5, 926.3), (448, 928.6), (438, 930.5), (425, 933), (400, 936.5), (375, 940.7), (345, 945.7), (300, 953.1), (250, 961.3), (200, 969.5), (150, 977.7), (100, 985.9), (50, 994.1), (20, 999), (0, 1001.5), (-10, 1000.5), (-19, 997.5), (-26, 993), (-30.5, 985), (-32.5, 975), (-33.8, 965), (-35, 955), (-36.5, 945), (-38, 935), (-39.5, 925), (-41, 915)]
    keep = [i for i, (x, y) in enumerate(loop) if not ((-48 < x < 475 and y > 913) or (x > 440 and y > 866))]
    # splice where the loop leaves the box
    cut = next(j for j in range(len(keep)) if keep[(j + 1) % len(keep)] != (keep[j] + 1) % len(loop))
    order = keep[cut + 1:] + keep[:cut + 1]
    pts = [loop[i] for i in order]
    # pts runs from the box exit around to the box entry; work out which end meets Murray's (east)
    if pts[-1][0] > pts[0][0]:
        pts = pts + traced
    else:
        pts = pts + traced[::-1]
    return pts


def osm_sections():
    d = json.load(open(f'{ROOT}/sources/osm_circuit.json'))
    rel = next(e for e in d['elements'] if e['type'] == 'relation')
    ways = {e['id']: e for e in d['elements'] if e['type'] == 'way'}
    out = []
    for m in rel['members']:
        if m['role'] != 'circuit':
            continue
        w = ways[m['ref']]
        out.append((w['tags'].get('name'), [xy(g['lon'], g['lat']) for g in w['geometry']]))
    pits = [[xy(g['lon'], g['lat']) for g in ways[m['ref']]['geometry']] for m in rel['members'] if m['role'] == 'pit_lane']
    return out, pits


def resample_loop(P, step=1.0, smooth=0.0):
    P = np.asarray(P, float)
    # drop near-duplicate points so the spline has no kinks
    keep = [0]
    for i in range(1, len(P)):
        if np.linalg.norm(P[i] - P[keep[-1]]) > 2.0:
            keep.append(i)
    P = P[keep]
    tck, _ = splprep([P[:, 0], P[:, 1]], s=smooth * len(P), per=1, k=3)
    u = np.linspace(0, 1, 20000, endpoint=False)
    X = np.array(splev(u, tck)).T
    seg = np.linalg.norm(np.diff(np.vstack([X, X[:1]]), axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    L = s[-1]
    n = int(round(L / step))
    ss = np.linspace(0, L, n, endpoint=False)
    uu = np.interp(ss, s, np.concatenate([u, [1.0]]))
    return np.array(splev(uu, tck)).T, L


def curvature(X):
    d1 = (np.roll(X, -1, 0) - np.roll(X, 1, 0)) / 2
    d2 = np.roll(X, -1, 0) - 2 * X + np.roll(X, 1, 0)
    return (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(np.linalg.norm(d1, axis=1) ** 3, 1e-9)


def contour_interp():
    d = json.load(open(f'{ROOT}/sources/elev_layer2.json'))
    pts, z = [], []
    for f in d['features']:
        e = f['attributes']['elevation']
        for p in f['geometry']['paths']:
            P = [xy(*q) for q in p]
            for a, b in zip(P, P[1:]):
                n = max(1, int(math.dist(a, b) / 4))
                for t in np.linspace(0, 1, n, endpoint=False):
                    pts.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)); z.append(e)
            pts.append(P[-1]); z.append(e)
    pts, z = np.array(pts), np.array(z, float)
    # thin duplicates on a 2 m grid
    key = np.round(pts / 2).astype(np.int64)
    _, idx = np.unique(key[:, 0] * 100000 + key[:, 1], return_index=True)
    return CloughTocher2DInterpolator(pts[idx], z[idx]), pts[idx], z[idx]


def contour_crossings(X):
    """Lap distances where the centreline crosses each 2 m contour: there the road's height is known exactly."""
    d = json.load(open(f'{ROOT}/sources/elev_layer2.json'))
    from scipy.spatial import cKDTree
    tree = cKDTree(X)
    A, B = X, np.roll(X, -1, 0)
    out = []
    for f in d['features']:
        e = f['attributes']['elevation']
        for p in f['geometry']['paths']:
            P = np.array([xy(*q) for q in p])
            for c0, c1 in zip(P[:-1], P[1:]):
                mid = (c0 + c1) / 2
                r = np.linalg.norm(c1 - c0) / 2 + 2
                idx = tree.query_ball_point(mid, r)
                for i in idx:
                    a, b = A[i], B[i]
                    da, dc = b - a, c1 - c0
                    den = da[0] * dc[1] - da[1] * dc[0]
                    if abs(den) < 1e-12:
                        continue
                    w = c0 - a
                    t = (w[0] * dc[1] - w[1] * dc[0]) / den
                    u = (w[0] * da[1] - w[1] * da[0]) / den
                    if 0 <= t <= 1 and 0 <= u <= 1:
                        out.append((i + t, e))
    out.sort()
    # merge crossings of the same contour closer than 3 m (a contour touching the road edge)
    merged = []
    for s_, e in out:
        if merged and merged[-1][1] == e and s_ - merged[-1][0] < 3:
            continue
        merged.append((s_, e))
    return merged


def banded_profile(X, z):
    """Hold the interpolated height inside the 2 m band the contour crossings allow, then smooth."""
    n = len(X)
    cr = contour_crossings(X)
    lo = np.full(n, -1e9); hi = np.full(n, 1e9)
    zmed = np.copy(z)
    from scipy.ndimage import median_filter
    zmed = median_filter(np.nan_to_num(z, nan=np.nanmedian(z)), size=31, mode='wrap')
    m = len(cr)
    for j in range(m):
        s0, z0 = cr[j]
        s1, z1 = cr[(j + 1) % m]
        if j == m - 1:
            s1 += n
        i0, i1 = int(np.ceil(s0)), int(np.floor(s1))
        idx = np.arange(i0, i1 + 1) % n
        if z0 != z1:
            a, b = min(z0, z1), max(z0, z1)
        else:
            # same contour twice: a crest or a dip in between, within one 2 m step
            above = np.median(zmed[idx]) >= z0 if len(idx) else True
            a, b = (z0, z0 + 2) if above else (z0 - 2, z0)
        lo[idx] = np.maximum(lo[idx], a) if False else a
        hi[idx] = b
    zc = np.clip(zmed, lo, hi)
    for _ in range(6):
        zc = np.clip(gaussian_filter1d(zc, 6, mode='wrap'), lo, hi)
    zc = gaussian_filter1d(zc, 4, mode='wrap')
    # Hold the grade over any 20 m to the published steepest, 1 in 6.13 (16.3 %): where the 2 m contours step it
    # steeper, ease that stretch alone
    for _ in range(400):
        g = (np.roll(zc, -10) - np.roll(zc, 10)) / 20
        bad = np.abs(g) > 0.163
        if not bad.any():
            break
        near = gaussian_filter1d(bad.astype(float), 8, mode='wrap') > 0.01
        zc = np.where(near, gaussian_filter1d(zc, 4, mode='wrap'), zc)
    return zc, m


def project_s(X, cum, p):
    i = np.argmin(np.linalg.norm(X - np.asarray(p), axis=1))
    return cum[i], np.linalg.norm(X[i] - p)


def main():
    raw = nsw_loop()
    X, L = resample_loop(raw, 1.0, smooth=0.6)
    # Direction: anticlockwise (signed area > 0)
    area = 0.5 * np.sum(X[:, 0] * np.roll(X[:, 1], -1) - np.roll(X[:, 0], -1) * X[:, 1])
    if area < 0:
        X = X[::-1]
    sections, pits = osm_sections()
    osm_raw = chain([p for _, p in sections])
    Xo, Lo = resample_loop(osm_raw, 1.0, smooth=0.6)
    # distance between the two sources
    from scipy.spatial import cKDTree
    dev = cKDTree(Xo).query(X)[0]

    # start the lap at the start/finish line: on Pit Straight, about 120 m before Hell Corner's apex
    hell = np.mean(next(p for n, p in sections if n == 'Hell Corner'), axis=0)
    cum = np.arange(len(X), dtype=float)
    s_hell, _ = project_s(X, cum, hell)
    start = int((s_hell - 0) % len(X))
    X = np.roll(X, -start, axis=0)
    cum = np.arange(len(X), dtype=float)

    f, cp, cz = contour_interp()
    z = f(X[:, 0], X[:, 1])
    if np.isnan(z).any():
        print('nan heights', np.isnan(z).sum())
    zs, ncross = banded_profile(X, z)
    grade = np.gradient(np.concatenate([zs[-5:], zs, zs[:5]]), 1.0)[5:-5]
    k = curvature(X)

    named = []
    for n, p in sections:
        P = np.asarray(p)
        a, _ = project_s(X, cum, P[0]); b, _ = project_s(X, cum, P[-1])
        m, dm = project_s(X, cum, P[len(P) // 2])
        named.append((float(m), n, float(a), float(b)))
    named.sort()

    out = {
        'source': 'NSW Spatial Services RoadSegment + 2 m contours; OSM for names',
        'origin': {'lat': LAT0, 'lon': LON0},
        'lengthM': float(L), 'x': X[:, 0].round(3).tolist(), 'y': X[:, 1].round(3).tolist(), 'z': zs.round(3).tolist(),
        'zRaw': z.round(3).tolist(), 'sections': named, 'pitLaneOsm': pits,
    }
    json.dump(out, open(f'{ROOT}/export/centreline.json', 'w'))
    rep = [
        f'NSW loop length: {L:.1f} m (published 6213 m, diff {L-6213:+.1f})',
        f'OSM loop length: {Lo:.1f} m',
        f'NSW vs OSM centreline: median {np.median(dev):.1f} m, p95 {np.percentile(dev,95):.1f} m, max {dev.max():.1f} m',
        f'height: min {zs.min():.1f} max {zs.max():.1f} diff {zs.max()-zs.min():.1f} (published 862 high, 174 diff)',
        f'contour crossings used: {ncross}',
        f'raw contour height: min {np.nanmin(z):.1f} max {np.nanmax(z):.1f}',
        f'max climb grade {grade.max()*100:.1f}% at {np.argmax(grade)} m, max descent {grade.min()*100:.1f}% at {np.argmin(grade)} m (published 1 in 6.13 = 16.3%)',
        f'tightest radius {1/np.abs(k).max():.1f} m at {np.argmax(np.abs(k))} m',
        'sections (mid, name, from, to):',
    ] + [f'  {m:7.0f} {n:18s} {a:7.0f} {b:7.0f}' for m, n, a, b in named]
    open(f'{ROOT}/reports/centreline.txt', 'w').write('\n'.join(rep) + '\n')
    print('\n'.join(rep))

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(16, 8), gridspec_kw={'width_ratios': [1, 1.3]})
    ax[0].plot(X[:, 0], X[:, 1], 'k', lw=1.2, label='NSW centreline (smoothed)')
    ax[0].plot(Xo[:, 0], Xo[:, 1], 'r', lw=0.6, label='OSM')
    ax[0].plot(*X[0], 'go')
    for m, n, a, b in named:
        i = int(m) % len(X); ax[0].text(X[i, 0], X[i, 1], n, fontsize=7)
    ax[0].set_aspect('equal'); ax[0].legend(fontsize=7)
    ax[1].plot(cum, zs, 'k'); ax[1].plot(cum, z, 'c', lw=0.5)
    for m, n, a, b in named:
        ax[1].axvline(m, color='0.85', lw=0.5); ax[1].text(m, zs.min() - 4, n, rotation=90, fontsize=6, va='top')
    ax[1].set_xlabel('lap distance from Hell Corner (m)'); ax[1].set_ylabel('height AHD (m)')
    plt.tight_layout(); plt.savefig(f'{ROOT}/reports/centreline.png', dpi=100)


if __name__ == '__main__':
    main()
