"""Racing lines: the optimiser's fast candidates, with the stretches where they run wide held on the current line.
  lines2.py dump            write each candidate (needs lines/lc-dump.patch in the clone; both lines at once)
  lines2.py try <line> <start> <edge> a:b[,c:d] [a:b ...]     judge seeds with those stretches locked, in parallel
  lines2.py write <line> <start> <edge> a:b[,c:d]             the same, written"""
import glob, json, os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); LC = os.environ.get('LC', os.path.expanduser('~/Documents/librecorsa')); TD = f'{LC}/public/tracks/bathurst/track_data.json'; D = f'{ROOT}/lines/dump2'
def opt(line, extra, env=None): return subprocess.run(['npx', 'tsx', 'scripts/ai/optimize-lines.ts', '--track', 'bathurst', '--line', line, '--verbose', *extra], cwd=LC, env={**os.environ, **(env or {})}, capture_output=True, text=True).stdout
def show(o): print('\n'.join('   ' + l[:240] for l in o.splitlines() if l.startswith(('current', 'seed', 'from', 'minimum', 'Keeping', 'Wrote', 'read back', 'Locked', 'NOT', 'locked'))))
def seed(line, start, locks, tag):
    td = json.load(open(TD)); S = td['samples']; s = np.array([x['s'] for x in S]); L = td['metadata']['lengthMeters']; key = 'ro' if line == 'f1' else 'roGt3'; cur = np.array([x.get(key, x['ro']) for x in S]); c = next(json.load(open(f)) for f in sorted(glob.glob(f'{D}/{line}/cand*.json')) if json.load(open(f))['name'].startswith(start)); fast = np.interp(s, np.arange(len(c['n'])) * c['ds'], c['n'], period=L); w = np.zeros_like(s)
    for a, b in locks: w = np.maximum(w, np.clip((s - a + 70) / 70, 0, 1) * np.clip((b + 70 - s) / 70, 0, 1))
    p = f'{ROOT}/lines/seed_{tag}.json'; json.dump([round(float(x), 3) for x in fast * (1 - w) + cur * w], open(p, 'w')); return p
if __name__ == '__main__':
    if sys.argv[1] == 'dump':
        def one(line): shutil.rmtree(f'{D}/{line}', ignore_errors=True); os.makedirs(f'{D}/{line}'); return line, opt(line, ['--edge', '1.25', '--jobs', '4'], {'LC_DUMP': f'{D}/{line}'})
        with ThreadPoolExecutor(2) as ex: [print(l, len(os.listdir(f'{D}/{l}'))) for l, _ in ex.map(one, ('gt3', 'f1'))]
    else:
        line, start, edge = sys.argv[2:5]; sets = [[tuple(map(float, q.split(':'))) for q in a.split(',')] for a in sys.argv[5:]]; w = sys.argv[1] == 'write'
        def one(k): i, L = k; lock = ','.join(f'{a:g}:{b:g}' for a, b in L); return lock, opt(line, ['--seed', seed(line, start, L, f'{line}{i}'), '--lock', lock, '--edge', edge, '--no-mintime', '--jobs', '2' if len(sets) > 1 else '7', *(['--write'] if w else [])])
        with ThreadPoolExecutor(3) as ex:
            for lock, o in ex.map(one, enumerate(sets)): print(line, 'locked', lock); show(o)
