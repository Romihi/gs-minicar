"""仕上がった位置 -> InstantGS の学習データ(8枚に1枚は試験用。同じ時刻は全カメラまとめて試験に回す)。python rect.py <作業フォルダ> <モデル> <人のマスク|none> <出力> <W,H,F> <カメラ番号:横:縦,...>"""
import sys,os,struct,shutil,json,numpy as np,cv2,pycolmap as pc; from concurrent.futures import ThreadPoolExecutor; from scipy.spatial.transform import Rotation as Ro
cv2.setNumThreads(1); os.chdir(sys.argv[1]); mdl,seg,out=sys.argv[2:5]; W,H,F=[int(v) for v in sys.argv[5].split(',')]; V={}
for q in sys.argv[6].split(','): c,y,p=[int(v) for v in q.split(':')]; V[c,'%s%d'%('lcr'[1+int(np.sign(y))],sum(k[0]==c for k in V))]=(y,p)
GJ=json.load(open('gain.json')); B=pc.Reconstruction(mdl); I={(int(B.images[i].name[1]),int(B.images[i].name[3:8])):B.images[i] for i in B.reg_image_ids()}; M={}
for (c,v),(y,p) in V.items():
    cam=B.cameras[[im.camera_id for k,im in I.items() if k[0]==c][0]]; body=cv2.erode(cv2.imread(f'mask{c}.png',0),np.ones((7,7),'u1')); Rv=(Ro.from_euler('x',-p,degrees=True)*Ro.from_euler('y',-y,degrees=True)).as_matrix(); a,b=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5); d=np.stack([(a-W/2)/F,(b-H/2)/F,np.ones_like(a)],-1)@Rv
    fx,fy,cx,cy,*k=cam.params; r=np.hypot(d[...,0],d[...,1]); th=np.arctan2(r,d[...,2]); s=th*(1+k[0]*th**2+k[1]*th**4+k[2]*th**6+k[3]*th**8)/np.maximum(r,1e-9); X,Y=(fx*d[...,0]*s+cx).astype('f4'),(fy*d[...,1]*s+cy).astype('f4'); bad=(X<3)|(X>cam.width-3)|(Y<3)|(Y>cam.height-3); bad|=cv2.remap(body,X-.5,Y-.5,0,borderValue=0)<128; M[c,v]=(Rv,X,Y,bad); print(c,v,'使えない割合 %.2f'%bad.mean())
T=sorted({k for _,k in I}); te=set(json.load(open(os.environ['TE']))) if os.environ.get('TE') else set(T[4::8]); it=[(c,v,k) for (c,v) in V for k in T if (c,k) in I]; test=[i for i in it if i[2] in te]; train=[i for i in it if i[2] not in te]; rng=np.random.default_rng(0); train=[train[i] for i in rng.permutation(len(train))]; test=[test[i] for i in rng.permutation(len(test))]; n=min(len(train)//7,len(test)); test=test[:n]; order=[]; a,b=iter(test),iter(train)
for q in range(n*8): order.append(next(a) if q%8==0 else next(b))
shutil.rmtree(out,ignore_errors=True); [os.makedirs(f'{out}/{q}') for q in('images','sparse/0','mask')]; ci={k:j+1 for j,k in enumerate(V)}; rec=[]; names=[]
for q,(c,v,k) in enumerate(order): w=I[c,k].cam_from_world(); Rv=M[c,v][0]; u=Ro.from_matrix(Rv@w.rotation.matrix()).as_quat(); nm=f'{q:05d}_cam{c}{v}_{k:05d}.png'; names.append(nm); rec.append(struct.pack('<idddddddi',q+1,u[3],*u[:3],*(Rv@w.translation),ci[c,v])+nm.encode()+b'\0'+struct.pack('<Q',0))
open(out+'/sparse/0/images.bin','wb').write(struct.pack('<Q',len(rec))+b''.join(rec)); open(out+'/sparse/0/cameras.bin','wb').write(struct.pack('<Q',len(V))+b''.join(struct.pack('<iiQQ4d',ci[k],1,W,H,F,F,W/2,H/2) for k in V)); ps=list(B.points3D.values()); open(out+'/sparse/0/points3D.bin','wb').write(struct.pack('<Q',len(ps))+b''.join(struct.pack('<Qddd3BdQ',i+1,*p.xyz,*[int(x) for x in p.color],float(p.error) if p.error>0 else 1.,0) for i,p in enumerate(ps)))
def one(a):
    nm,(c,v,k)=a; im=cv2.imread(f'input/c{c}_{k:05d}.png'); h,w=im.shape[:2]; yy,xx=np.mgrid[:h,:w]; rr=np.hypot((xx-w/2)/(w/2),(yy-h/2)/(h/2))/2**.5; vg=np.array(GJ['vig'][c]); vg[7]=2*vg[6]-vg[5]; f=np.exp(np.interp(rr,(np.arange(8)+.5)/8,vg)); im=np.clip(im.astype('f4')/f[...,None]/np.array(GJ['gain'][f'c{c}_{k:05d}']),0,255).round().astype('u1'); _,X,Y,bad=M[c,v]
    x=cv2.remap(im,X-.5,Y-.5,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); m=bad.copy()
    if seg!='none': m|=cv2.remap(cv2.imread(f'{seg}/c{c}_{k:05d}.png',0),X-.5,Y-.5,0)>0
    cv2.imwrite(f'{out}/images/{nm}',x); cv2.imwrite(f'{out}/mask/{nm}',(m*255).astype('u1')); return m.mean()
with ThreadPoolExecutor(8) as ex: f=list(ex.map(one,zip(names,order)))
print(out,'枚数',len(order),'試験',n,'点',len(ps),'隠した割合 %.2f'%np.mean(f))
