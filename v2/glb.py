"""A small GLB writer: meshes gathered as numpy soups by material and 300 m tile, pictures embedded once each."""
import json, os, struct
import numpy as np


def gl(p): p = np.asarray(p, np.float64); return np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1)


class Glb:
    def __init__(self, texdir):
        self.dir = texdir; self.bin = bytearray(); self.j = {'asset': {'version': '2.0', 'generator': 'bathurst-track v2'}, 'scene': 0, 'scenes': [{'nodes': []}], 'nodes': [], 'meshes': [], 'accessors': [], 'bufferViews': [], 'materials': [], 'textures': [], 'images': [], 'samplers': [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 10497, 'wrapT': 10497}]}
        self.mat = {}; self.tex = {}; self.soup = {}

    def view(self, data, target=None):
        while len(self.bin) % 4: self.bin.append(0)
        v = {'buffer': 0, 'byteOffset': len(self.bin), 'byteLength': len(data)}; self.bin += data
        if target: v['target'] = target
        self.j['bufferViews'].append(v); return len(self.j['bufferViews']) - 1

    def acc(self, a, typ, target=34962):
        a = np.asarray(a); ct = {np.dtype(np.float32): 5126, np.dtype(np.uint32): 5125}[a.dtype]; d = {'bufferView': self.view(a.tobytes(), target), 'componentType': ct, 'count': len(a), 'type': typ}
        if typ == 'VEC3': d['min'] = a.min(0).tolist(); d['max'] = a.max(0).tolist()
        self.j['accessors'].append(d); return len(self.j['accessors']) - 1

    def texture(self, f):
        if f not in self.tex:
            self.j['images'].append({'name': f.rsplit('.', 1)[0], 'mimeType': 'image/png' if f.endswith('png') else 'image/jpeg', 'bufferView': self.view(open(f'{self.dir}/{f}', 'rb').read())})
            self.j['textures'].append({'sampler': 0, 'source': len(self.j['images']) - 1}); self.tex[f] = len(self.j['textures']) - 1
        return self.tex[f]

    def material(self, name, tex=None, color=(1, 1, 1), rough=.9, metal=0.0, alpha=None, double=False, extras=None, detail=None, emissive=None, nor=None, norscale=1.0, glow=None, blend=None):
        m = {'name': name, 'pbrMetallicRoughness': {'baseColorFactor': [*color, 1.0][:4], 'roughnessFactor': rough, 'metallicFactor': metal}}
        if tex: m['pbrMetallicRoughness']['baseColorTexture'] = {'index': self.texture(tex)}
        if alpha: m['alphaMode'] = 'MASK'; m['alphaCutoff'] = alpha
        if double: m['doubleSided'] = True
        if detail: m['emissiveTexture'] = {'index': self.texture(detail)}; m['emissiveFactor'] = [0, 0, 0]
        if emissive: m['emissiveFactor'] = list(emissive)
        if nor: m['normalTexture'] = {'index': self.texture(nor)} | ({'scale': norscale} if norscale != 1 else {})
        if glow: m['emissiveTexture'] = {'index': self.texture(glow[0])} if glow[0] else m.get('emissiveTexture'); m['emissiveFactor'] = list(glow[3]) if len(glow) > 3 else [1, 1, 1]; extras = (extras or {}) | {'nightEmissive': {'day': glow[1], 'night': glow[2]}}
        if glow and not glow[0]: m.pop('emissiveTexture', None)
        if glow: m['extensions'] = {'KHR_materials_emissive_strength': {'emissiveStrength': glow[1]}}; self.j.setdefault('extensionsUsed', []); 'KHR_materials_emissive_strength' in self.j['extensionsUsed'] or self.j['extensionsUsed'].append('KHR_materials_emissive_strength')      # by day
        if blend: m['alphaMode'] = 'BLEND'; m['pbrMetallicRoughness']['baseColorFactor'][3] = blend
        if extras: m['extras'] = extras
        self.j['materials'].append(m); self.mat[name] = len(self.j['materials']) - 1

    def add(self, name, mat, V, F, uv=None, N=None, tile=300.0):
        """V (n,3) local metres, F triangles; split by tile of each triangle's middle"""
        V = np.asarray(V, float).reshape(-1, 3); F = np.asarray(F, np.int64).reshape(-1, 3)
        if not len(F): return
        uv = np.zeros((len(V), 2)) if uv is None else np.asarray(uv, float).reshape(-1, 2)
        if N is None:
            n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.zeros_like(V); [np.add.at(N, F[:, k], n) for k in range(3)]; N /= np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
        c = V[F].mean(1)[:, :2]; key = np.floor(c / tile).astype(int) if tile else np.zeros((len(F), 2), int)
        for t in np.unique(key, axis=0):
            f = F[(key == t).all(1)]; u, inv = np.unique(f, return_inverse=True); s = self.soup.setdefault((name, mat, tuple(t.tolist())), [[], [], [], [], 0]); s[0].append(V[u]); s[1].append(N[u]); s[2].append(uv[u]); s[3].append(inv.reshape(-1, 3) + s[4]); s[4] += len(u)

    def quads(self, name, mat, Q, UV, tile=300.0, double=False):
        """Q (n,4,3) corners counter-clockwise from the visible side, UV (n,4,2)"""
        Q = np.asarray(Q, float).reshape(-1, 4, 3); n = len(Q)
        if not n: return
        i = np.arange(n)[:, None] * 4; self.add(name, mat, Q.reshape(-1, 3), np.vstack([i + [0, 1, 2], i + [0, 2, 3]]), np.asarray(UV, float).reshape(-1, 2), tile=tile)

    def node(self, **k): self.j['nodes'].append(k); self.j['scenes'][0]['nodes'].append(len(self.j['nodes']) - 1)

    def lines(self, name, P, closed):
        P = gl(P).astype(np.float32); n = len(P); i = np.arange(n if closed else n - 1); ix = np.c_[i, (i + 1) % n].ravel().astype(np.uint32)
        self.j['meshes'].append({'name': name, 'primitives': [{'attributes': {'POSITION': self.acc(P, 'VEC3')}, 'indices': self.acc(ix, 'SCALAR', 34963), 'mode': 1}]}); self.node(name=name, mesh=len(self.j['meshes']) - 1)

    def write(self, path):
        count = {}; tris = {}
        for (name, mat, t), (V, N, U, F, _) in sorted(self.soup.items(), key=lambda q: (q[0][0], q[0][1], q[0][2])):
            V, N, U, F = np.vstack(V), np.vstack(N), np.vstack(U), np.vstack(F); count[name] = k = count.get(name, -1) + 1; tris[name] = tris.get(name, 0) + len(F); nm = name if k == 0 else f'{name}.{k:03d}'
            pr = {'attributes': {'POSITION': self.acc(gl(V).astype(np.float32), 'VEC3'), 'NORMAL': self.acc(gl(N).astype(np.float32), 'VEC3'), 'TEXCOORD_0': self.acc(U.astype(np.float32), 'VEC2')}, 'indices': self.acc(F.ravel().astype(np.uint32), 'SCALAR', 34963), 'material': self.mat[mat]}
            self.j['meshes'].append({'name': nm, 'primitives': [pr]}); self.node(name=nm, mesh=len(self.j['meshes']) - 1)
        self.j['buffers'] = [{'byteLength': len(self.bin)}]; js = json.dumps(self.j, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4); self.bin += b'\0' * (-len(self.bin) % 4)
        with open(path, 'wb') as f: f.write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(self.bin)) + struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(self.bin), 0x004E4942) + self.bin)
        print(f'{path}: {os.path.getsize(path)/1e6:.1f} MB, {len(self.j["meshes"])} meshes, {sum(tris.values()):,} triangles', dict(sorted(tris.items(), key=lambda q: -q[1])[:12]))
