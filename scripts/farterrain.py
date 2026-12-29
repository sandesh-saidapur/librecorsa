"""The land around Mount Panorama out to the horizon, from Terrain Tiles (Mapzen's terrarium tiles on AWS Open Data:
SRTM and, in Australia, Geoscience Australia elevation), as a coarse grid for scenery only.

Writes export/farterrain.json: a grid of FAR_STEP m over +-FAR_HALF m around the circuit, heights in m AHD, blended into
the detailed terrain (prepare_scene.py's 8 m grid, from the NSW 2 m contours) over BLEND m outside its edge, and
lowered a little under it, where the detailed terrain covers it.
"""
import io, json, math, os, sys, urllib.request
import numpy as np
from PIL import Image
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{ROOT}/scripts')
import centreline as c

Z = 12                      # ~32 m a pixel at this latitude
FAR_STEP = 80.0
FAR_HALF = 8000.0
BLEND = 400.0
CACHE = f'{ROOT}/sources/terrain'
URL = 'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png'


def tile_xy(lon, lat, z):
    n = 2 ** z
    x = (lon + 180) / 360 * n
    r = np.radians(lat)
    y = (1 - np.log(np.tan(r) + 1 / np.cos(r)) / math.pi) / 2 * n
    return x, y


def tile(x, y):
    os.makedirs(CACHE, exist_ok=True)
    p = f'{CACHE}/{Z}_{x}_{y}.png'
    if not os.path.exists(p):
        req = urllib.request.Request(URL.format(z=Z, x=x, y=y), headers={'User-Agent': 'librecorsa-track-build/0.1'})
        open(p, 'wb').write(urllib.request.urlopen(req, timeout=60).read())
    a = np.asarray(Image.open(p).convert('RGB'), float)
    return a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768


def main():
    sc = json.load(open(f'{ROOT}/export/scene.json'))
    t = sc['terrain']
    tx0, ty0, st, nx, ny = t['x0'], t['y0'], t['step'], t['nx'], t['ny']
    tz = np.array(t['z']).reshape(ny, nx)
    cx, cy = tx0 + (nx - 1) * st / 2, ty0 + (ny - 1) * st / 2
    xs = np.arange(cx - FAR_HALF, cx + FAR_HALF + 1, FAR_STEP)
    ys = np.arange(cy - FAR_HALF, cy + FAR_HALF + 1, FAR_STEP)
    GX, GY = np.meshgrid(xs, ys)
    lon, lat = c.lonlat(GX.ravel(), GY.ravel())
    fx, fy = tile_xy(np.asarray(lon), np.asarray(lat), Z)
    fx, fy = np.array(fx), np.array(fy)
    x0t, x1t, y0t, y1t = int(fx.min()), int(fx.max()), int(fy.min()), int(fy.max())
    mosaic = np.vstack([np.hstack([tile(x, y) for x in range(x0t, x1t + 1)]) for y in range(y0t, y1t + 1)])
    px = (fx - x0t) * 256 - 0.5
    py = (fy - y0t) * 256 - 0.5
    interp = RegularGridInterpolator((np.arange(mosaic.shape[0]), np.arange(mosaic.shape[1])), mosaic,
                                     bounds_error=False, fill_value=None)
    srtm = interp(np.c_[py, px]).reshape(GX.shape)
    srtm = gaussian_filter(srtm, 0.6)
    # where the detailed terrain is, and how far outside it each far point lies
    inside = (GX >= tx0) & (GX <= tx0 + (nx - 1) * st) & (GY >= ty0) & (GY <= ty0 + (ny - 1) * st)
    dist = distance_transform_edt(~inside) * FAR_STEP
    # the detailed terrain's height, read at (or clamped onto) its edge
    det = RegularGridInterpolator((ty0 + np.arange(ny) * st, tx0 + np.arange(nx) * st), tz, bounds_error=False, fill_value=None)
    qx = np.clip(GX, tx0, tx0 + (nx - 1) * st)
    qy = np.clip(GY, ty0, ty0 + (ny - 1) * st)
    edge = det(np.c_[qy.ravel(), qx.ravel()]).reshape(GX.shape) + sc['z0']
    # SRTM sits on the tree tops and roofs: match its mean to the survey along the edge, then blend
    ring = (dist > 0) & (dist <= FAR_STEP * 1.5)
    bias = float(np.median(srtm[ring] - edge[ring]))
    srtm -= bias
    w = np.clip(dist / BLEND, 0, 1)
    w = w * w * (3 - 2 * w)
    z = np.where(inside, edge - 1.5, edge * (1 - w) + srtm * w)
    out = {'x0': float(xs[0]), 'y0': float(ys[0]), 'step': FAR_STEP, 'nx': len(xs), 'ny': len(ys),
           'z': np.round(z - sc['z0'], 2).ravel().tolist(),
           'detail': [tx0, ty0, tx0 + (nx - 1) * st, ty0 + (ny - 1) * st]}
    json.dump(out, open(f'{ROOT}/export/farterrain.json', 'w'))
    print(f'far terrain {len(xs)}x{len(ys)} at {FAR_STEP:.0f} m, tiles {x1t - x0t + 1}x{y1t - y0t + 1}, '
          f'SRTM bias {bias:+.1f} m, heights {z.min():.0f}..{z.max():.0f} m AHD')


if __name__ == '__main__':
    main()
