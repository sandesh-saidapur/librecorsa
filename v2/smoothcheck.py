"""How smooth is the ground a car drives on: grade change per metre along the pit lane and down the lap, three tracks each"""
import sys, pickle
import numpy as np
import ground as G
sys.modules['__main__'].Height = G.Height
H = pickle.load(open(f'{G.ROOT}/export/v2/ground.pkl', 'rb'))['H']; lane = np.load(f'{G.ROOT}/export/v2/ground.npz')['lane'][:, :2]
def run(name, c, offs, lim):
    t = np.gradient(c, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; r = np.c_[t[:, 1], -t[:, 0]]
    for o in offs:
        z = H(c + r * np.reshape(o, (-1, 1))); k = np.abs(np.diff(z, 2)); bad = np.where(k > lim)[0]; g = np.split(bad, np.where(np.diff(bad) > 5)[0] + 1) if len(bad) else []
        print(f'{name} {np.mean(o):+.1f}: grade max {np.abs(np.diff(z)).max():.3f}, change per m p99 {np.percentile(k,99):.4f} max {k.max():.4f}', [(int(q[0]), int(q[-1]), c[q[0]].round().astype(int).tolist(), round(float(z[q[0]]), 1)) for q in g][:9])
run('lane', lane, (-1.5, 0, 1.5), .012); c = np.vstack([G.P, G.P[:1]]); hw = np.r_[G.HW, G.HW[0]]; run('lap', c, (-hw * .8, hw * 0, hw * .8), .012); run('verge', c, (-hw - 1.2, hw + 1.2), .03)
