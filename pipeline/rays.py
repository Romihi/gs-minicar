"""床・壁の証拠を集める。python rays.py courses/<名前>.json  -> work/<名前>/rays.npz
すべて m、床が z=0 の地図座標。色は使わない。しきい値は全コース共通。"""
import sys,json,os,warnings,numpy as np
from scipy.spatial.transform import Rotation as Ro
from scipy.spatial import cKDTree
warnings.simplefilter('ignore'); H=os.path.dirname(os.path.dirname(os.path.abspath(sys.argv[1]))); cf=json.load(open(sys.argv[1],encoding='utf8')); D=f"{H}/work/{cf['name']}"; U=cf['unit_m']; HB=cf['wall_height_m']; RNG=cf['max_range_m']
P=dict(np.load(D+'/poses.npz')); Z=dict(np.load(D+'/depth.npz')); C=P['C']*U; R=P['R']; cam=P['cam']
def ply(p):
    b=open(p,'rb').read(); e=b.index(b'end_header\n')+11; h=b[:e].decode().split('\n'); n=int([l for l in h if 'element vertex' in l][0].split()[-1]); nm=[l.split()[2] for l in h if l.startswith('property')]; V=np.frombuffer(b,np.dtype([(q,'<f4') for q in nm]),n,e)
    return np.c_[V['x'],V['y'],V['z']].astype(float)*U,1/(1+np.exp(-V['opacity'])),np.exp(np.c_[V['scale_0'],V['scale_1'],V['scale_2']])*U,np.c_[V['rot_1'],V['rot_2'],V['rot_3'],V['rot_0']]
X,op,s3,qt=ply(os.path.join(H,cf.get('model') or f"work/{cf['name']}/model.ply"))
# 床: カメラ位置の面を最初の当たりにし、その下で点が一番多い高さへ合わせて、床の点で当て直す
c0=C[cam==cam[0]]; m0=c0.mean(0); n=np.linalg.svd(c0-m0,full_matrices=False)[2][2]; up=-R[:,1].mean(0); n*=np.sign(n@up); T3=cKDTree(c0)
near=(T3.query(X)[0]<.8)&(op>.3); Y=X[near]; a=(Y-m0)@n; hh,ed=np.histogram(a,np.arange(-.6,-.05,.01)); f=ed[hh.argmax()]+.005; f=((-(m0@n)+cf.get('floor_z',0)) if n[2]>0 else m0@n-cf.get('floor_z',0)) if cf.get('floor_at_z0') else f; g=abs(a-f)<.04
for w in(.03,.02,.02): q=Y[g]; o=q.mean(0); n2=np.linalg.svd(q-o,full_matrices=False)[2][2]; n2*=np.sign(n2@n); g=abs((Y-o)@n2)<w
n=n2; e1=np.linalg.svd(c0-m0,full_matrices=False)[2][0]; e1-=(e1@n)*n; e1/=np.linalg.norm(e1); e2=np.cross(n,e1); B=np.stack([e1,e2,n],1); M=np.eye(4); M[:3,:3]=B.T*U; M[:3,3]=-B.T@o   # 3Dモデル -> 地図(m)
c=(C-o)@B; X=(X-o)@B; hs=[np.median(c[cam==k,2]) for k in np.unique(cam)]; print(cf['name'],'カメラの高さ',np.round(hs,3),'高さのばらつき',np.round([c[cam==k,2].std() for k in np.unique(cam)],3),'床の点のばらつき %.3f m'%X[near][g][:,2].std())
YW=Z['YW']; u,v=np.meshgrid(np.arange(161)+.5-80.5,np.arange(161)+.5-80.5); fo=float(Z['f']); d0=np.stack([u/fo,v/fo,np.ones_like(u)],-1); rot=lambda y:np.array([[np.cos(y),0,np.sin(y)],[0,1,0],[-np.sin(y),0,np.cos(y)]]); dv=[d0@rot(np.radians(-y)) for y in YW]; rng=np.random.default_rng(0)
def fit(q,iv,m):   # 床の上では 奥行きの逆数=a*iv+b。床に立つ物は必ず近いので、一番多くの画素が合う組を選ぶ
    y,x=np.nonzero(m)
    if len(y)<400: return None
    s=rng.permutation(len(y))[:1200]; A=iv[y[s],x[s]]; Q=q[y[s],x[s]]; i=rng.integers(len(A),size=(250,2)); dx=A[i[:,0]]-A[i[:,1]]; k=abs(dx)>.5; aa=(Q[i[k,0]]-Q[i[k,1]])/dx[k]; bb=Q[i[k,0]]-aa*A[i[k,0]]; g=aa>0; aa,bb=aa[g],bb[g]
    if not len(aa): return None
    j=((abs(Q-aa[:,None]*A-bb[:,None])/aa[:,None])<.04*A+.03).sum(1).argmax(); s_,t_=aa[j],bb[j]
    for _ in range(3):
        k=abs(Q-s_*A-t_)/s_<.04*A+.03
        if k.sum()<60: return None
        s_,t_=np.polyfit(A[k],Q[k],1)
        if s_<=0: return None
    return s_,t_,k.mean()
FT=.03   # 足元とみなす高さ
def foot(zc,geo,ok,h):   # 列ごとに下から見て、床が途切れて物が立ち上がる画素。距離は奥行きではなく、カメラの高さとその画素の向きから出す
    H_,W_=zc.shape; Z_=np.where(ok,zc,np.nan)[::-1]; g_=geo[::-1]; up=(Z_>FT); three=up.copy(); three[:-2]&=up[1:-1]&up[2:]; three[-2:]=False; a=three.argmax(0); has=three.any(0); x=np.arange(W_); fl=np.abs(Z_)<FT; c=np.cumsum(fl,0); has&=(a>=3)&(c[np.maximum(a-1,0),x]>=3); b=np.maximum(a-1,0); z0,z1=Z_[b,x],Z_[a,x]; w=np.clip((FT-z0)/np.maximum(z1-z0,1e-4),0,1); D=1/((1-w)/g_[b,x]+w/g_[a,x]); return np.where(has&np.isfinite(D)&(g_[a,x]>0),D*(1-FT/h),np.nan)
V=[];O=[];K=[];Tt=[];Fr=[];Tf=[];Yv=[];good=0
for i in range(len(c)):
    for y in range(3):
        d=dv[y]@R[i]@B; h=c[i,2]; iv=-d[...,2]/h; hz=np.hypot(d[...,0],d[...,1]); m=Z['MK'][cam[i],y]; q=Z['Q'][i,y].astype(float); f=fit(q,iv,m&(iv>.45)&(iv<5))
        if f is None or f[2]<.2: continue
        good+=1; q=(q-f[1])/f[0]; ok=m&(q>.3); z=1/np.maximum(q,.3); zc=h+d[...,2]*z; r=hz*z; upm=ok&(zc>HB[0])&(zc<HB[1])&(r<RNG+.3); fl=ok&(abs(zc)<.03)&(r<RNG); nu=upm.sum(0); T=np.nanmedian(np.where(upm,r,np.nan),0); F=np.where(fl,r,0).max(0); g=(nu>=3)&(T<RNG); use=np.where(g[None],upm,fl)
        geo=np.where(d[...,2]<-1e-3,hz*h/np.maximum(-d[...,2],1e-3),-1.); tf=foot(zc,geo,ok,h); tf=np.where((nu>=3)&(tf<RNG),tf,np.nan)
        w=np.where(use[...,None],d[...,:2]/hz[...,None],0).sum(0); k=(g|(F>.3))&(np.linalg.norm(w,axis=1)>0); k&=(np.arange(161)%2==0)|g; V.append(w[k]/np.linalg.norm(w[k],axis=1)[:,None]); O.append(np.repeat(c[i:i+1,:2],k.sum(),0)); K.append(np.full(k.sum(),i)); Tt.append(np.where(g,T,np.nan)[k]); Fr.append(F[k]); Tf.append(tf[k]); Yv.append(np.full(k.sum(),y))
# 3Dモデルの1点は大きさのある楕円なので、その中に12点ずつばらまいて「どこに物があるか」を表す
k=np.nonzero((op>.3)&(X[:,2]>-.3)&(X[:,2]<.8)&(s3.max(1)<.4)&(cKDTree(c[:,:2]).query(X[:,:2])[0]<RNG+.3))[0]; ra=Ro.from_quat(qt[k]).as_matrix(); g=rng.normal(size=(len(k),12,3)); S=X[k][:,None]+np.einsum('nab,nsb->nsa',ra,g*s3[k][:,None])@B; So=np.repeat(op[k]/12,12); S=S.reshape(-1,3); m=(S[:,2]>HB[0])&(S[:,2]<HB[1])
print('  使えた画像 %.0f%%'%(100*good/len(c)/3),'光線',sum(map(len,V)),'壁の高さの点',m.sum()//12)
np.savez(D+'/rays.npz',V=np.concatenate(V).astype('f4'),O=np.concatenate(O),i=np.concatenate(K),T=np.concatenate(Tt),F=np.concatenate(Fr),Tf=np.concatenate(Tf),yv=np.concatenate(Yv),S=S[m].astype('f4'),So=So[m],path=c[:,:2],cam=cam,M=M,hs=hs)
