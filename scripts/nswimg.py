"""Fetch NSW imagery for a box in the local metre grid, with the extent the server actually used."""
import json, os, subprocess, hashlib, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
import centreline as c
URL = 'https://maps.six.nsw.gov.au/arcgis/rest/services/public/NSW_Imagery/MapServer/export'
CACHE = os.path.join(os.path.dirname(__file__), '..', 'sources', 'img')


def fetch(x0, x1, y0, y1, ppm=5.0):
    os.makedirs(CACHE, exist_ok=True)
    lo = c.lonlat(x0, y0); hi = c.lonlat(x1, y1)
    # square pixels in degrees: size in proportion to the degree extent
    dlon, dlat = hi[0] - lo[0], hi[1] - lo[1]
    W = int(round((x1 - x0) * ppm)); H = int(round(W * dlat / dlon))
    key = hashlib.md5(f'{lo}{hi}{W}{H}'.encode()).hexdigest()[:12]
    meta_f, img_f = f'{CACHE}/{key}.json', f'{CACHE}/{key}.jpg'
    if not os.path.exists(img_f):
        u = f'{URL}?bbox={lo[0]},{lo[1]},{hi[0]},{hi[1]}&bboxSR=4326&imageSR=4326&size={W},{H}&format=jpg&f=json'
        meta = json.loads(subprocess.run(['curl', '-s', '-m', '60', u], capture_output=True, check=True).stdout)
        subprocess.run(['curl', '-s', '-m', '90', '-o', img_f, u.replace('f=json', 'f=image')], check=True)
        json.dump(meta, open(meta_f, 'w'))
    meta = json.load(open(meta_f))
    e = meta['extent']
    ax0, ay0 = c.xy(e['xmin'], e['ymin']); ax1, ay1 = c.xy(e['xmax'], e['ymax'])
    img = np.asarray(Image.open(img_f).convert('RGB'))
    return img, (ax0, ax1, ay0, ay1)


def to_px(img, ext, x, y):
    ax0, ax1, ay0, ay1 = ext
    H, W = img.shape[:2]
    return (np.asarray(x) - ax0) / (ax1 - ax0) * W, (ay1 - np.asarray(y)) / (ay1 - ay0) * H
