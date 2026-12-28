"""写真ごとの色の違い(自動の色合わせ)を、同じ3D点の色から直す値。python gain.py <作業フォルダ> <モデル>"""
import sys,os,json,numpy as np,cv2,pycolmap as pc; from scipy.ndimage import map_coordinates; from concurrent.futures import ThreadPoolExecutor
os.chdir(sys.argv[1]); B=pc.Reconstruction(sys.argv[2]); ims=[B.images[i] for i in B.reg_image_ids()]; nc=1+max(int(im.name[1]) for im in ims); O=[]
def one(a):
    q,im=a; J=cv2.GaussianBlur(cv2.imread('input/'+im.name).astype('f4'),(0,0),1.); P=np.array([(p.point3D_id,*p.xy) for p in im.points2D if p.has_point3D()]).reshape(-1,3)
    if not len(P): return np.zeros((0,6))
    X,Y=P[:,1]-.5,P[:,2]-.5; h,w=J.shape[:2]; return np.c_[np.full(len(P),q),P[:,0],np.hypot((X-w/2)/(w/2),(Y-h/2)/(h/2))/2**.5,np.stack([map_coordinates(J[...,k],[Y,X],order=1,mode='nearest') for k in range(3)],1)]
with ThreadPoolExecutor(8) as ex: O=np.concatenate(list(ex.map(one,enumerate(ims))))
O=O[(O[:,3:].min(1)>12)&(O[:,3:].max(1)<235)]; ii=O[:,0].astype(int); u,jj=np.unique(O[:,1],return_inverse=True); y=np.log(O[:,3:]); cam=np.array([int(im.name[1]) for im in ims])[ii]; rb=np.clip((O[:,2]*8).astype(int),0,7); g=np.zeros((len(ims),3)); vg=np.zeros((nc,8)); w=np.ones(len(O))
wm=lambda k,n,x,w,r:np.stack([np.bincount(k,w*x[:,h],n)/(np.bincount(k,w,n)+r) for h in range(3)],1); print('色の差 前',np.median(abs(y-wm(jj,len(u),y,w,1e-9)[jj])).round(3))
for _ in range(80):
    p=wm(jj,len(u),y-g[ii]-vg[cam,rb][:,None],w,1e-9); e=y-p[jj]-vg[cam,rb][:,None]; g=wm(ii,len(ims),e,w,2.); g-=np.median(g,0); e=y-p[jj]-g[ii]
    for c in range(nc):
        for b in range(8): m=(cam==c)&(rb==b); vg[c,b]=np.sum(e[m].mean(1)*w[m])/(w[m].sum()+20)
        vg[c]-=vg[c,1:4].mean()
    w=1/np.maximum(abs(e-vg[cam,rb][:,None]).mean(1),.05)
print('後',np.median(abs(e-vg[cam,rb][:,None])).round(3),'倍率 5/95%',np.percentile(np.exp(g),[5,95],0).round(2).tolist()); json.dump(dict(gain={im.name[:8]:np.exp(g[q]).tolist() for q,im in enumerate(ims)},vig=vg.tolist()),open('gain.json','w'))
