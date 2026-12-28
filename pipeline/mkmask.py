"""dataset with the mask bit: even bytes = real pixel, odd bytes = masked (filled smoothly). test views stay untouched. usage: mkmask.py src maskdir out"""
import sys,os,shutil,numpy as np,cv2
from concurrent.futures import ThreadPoolExecutor
src,md,out=sys.argv[1:]; shutil.rmtree(out,ignore_errors=True); os.makedirs(out+'/images'); shutil.copytree(src+'/sparse',out+'/sparse'); N=sorted(os.listdir(src+'/images'))
def one(a):
    i,n=a; im=cv2.imread(f'{src}/images/{n}')
    if i%8==0: cv2.imwrite(f'{out}/images/{n}',im); return 0
    m=cv2.imread(f'{md}/{n}',0)>0; im=cv2.inpaint(im,m.astype('u1'),4,cv2.INPAINT_TELEA) if m.any() and not m.all() else im
    im=(im&254)|m[...,None].astype('u1'); cv2.imwrite(f'{out}/images/{n}',im); return m.mean()
with ThreadPoolExecutor(8) as ex: f=list(ex.map(one,enumerate(N)))
print(out,'masked fraction of training pixels %.1f%%'%(100*sum(f)/sum(i%8>0 for i in range(len(N)))))
