"""After the importer: corner names, sectors and notes (scripts/postprocess.py), and the instanced trees"""
import json, os, subprocess, sys
from geo import ROOT
p = os.environ.get('LC', os.path.expanduser('~/Documents/librecorsa')) + '/public/tracks/bathurst/track_data.json'; subprocess.run([sys.executable, f'{ROOT}/scripts/postprocess.py', p], check=True)
d = json.load(open(p)); d['metadata']['mesh']['scenery'] = ['/tracks/bathurst/scenery/foliage.glb']; json.dump(d, open(p, 'w'), ensure_ascii=False, separators=(',', ':')); print('scenery listed; mesh', d['metadata']['mesh'])
