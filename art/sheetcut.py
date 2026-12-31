from PIL import Image; import glob,os,sys
fs=sorted(glob.glob(os.path.dirname(os.path.abspath(__file__))+'/cut/*.png')); S=Image.new('RGB',(5*300,-(-len(fs)//5)*230),(120,140,160))
for i,f in enumerate(fs): im=Image.open(f); im.thumbnail((296,226)); S.paste(im,(i%5*300,i//5*230),im)
S.save(sys.argv[1]); print([os.path.basename(f)[:-4] for f in fs])
