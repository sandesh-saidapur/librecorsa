"""Contact sheet of the named close-ups: sheet.py out.jpg cols name ..."""
import sys
from PIL import Image, ImageDraw
from geo import ROOT
out, cols, N = sys.argv[1], int(sys.argv[2]), sys.argv[3:]; w = 480; ims = [Image.open(f'{ROOT}/refs/game/{n}.png').convert('RGB') for n in N]; h = round(ims[0].height * w / ims[0].width); c = h // 8; hh = h - 2 * c; S = Image.new('RGB', (w * cols, hh * -(-len(N) // cols)))
for i, (n, im) in enumerate(zip(N, ims)): im = im.resize((w, h)).crop((0, c, w, h - c)); ImageDraw.Draw(im).text((6, 4), n, fill=(255, 255, 0)); S.paste(im, (i % cols * w, i // cols * hh))
S.save(out, quality=88); print(S.size)
