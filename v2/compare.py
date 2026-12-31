"""Real onboard beside the game at the same place: compare.py out.jpg cols t1 t2 ..."""
import io, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw
from geo import ROOT
out, cols, ts = sys.argv[1], int(sys.argv[2]), sys.argv[3:]; w = 400
def real(t): return Image.open(io.BytesIO(subprocess.run(['ffmpeg', '-v', 'error', '-ss', t, '-i', f'{ROOT}/refs/real.mp4', '-frames:v', '1', '-vf', f'scale={w}:-1', '-f', 'image2pipe', '-c:v', 'png', '-'], capture_output=True).stdout)).convert('RGB')
with ThreadPoolExecutor(4) as ex: R = list(ex.map(real, ts))
h = 225; S = Image.new('RGB', (cols * w * 2, h * -(-len(ts) // cols)))
for k, (t, r) in enumerate(zip(ts, R)):
    g = Image.open(f'{ROOT}/refs/game/g{t}.png').convert('RGB'); s = w / g.width; g = g.resize((w, int(g.height * s))); c = max((g.height - h) // 2, 0); g = g.crop((0, c, w, c + h)); x, y = k % cols * w * 2, k // cols * h; S.paste(r.crop((0, 0, w, h)), (x, y)); S.paste(g, (x + w, y)); ImageDraw.Draw(S).text((x + 4, y + 2), t, fill=(255, 255, 0))
S.save(out, quality=84); print(S.size)
