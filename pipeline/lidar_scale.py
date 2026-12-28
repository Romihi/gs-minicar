"""縮尺の確認: LiDARの絵(1画素0.0225m, 中心112,112, 前=上)を位置に重ね、線が一番細くなる縮尺を探す。python lidar_scale.py <courses/名前.json> <モデル>"""
import sys,os,json,cv2,numpy as np,pycolmap as pc; from scipy.optimize import minimize
cf=json.load(open(sys.argv[1],encoding='utf8')); W=os.path.dirname(os.path.dirname(os.path.abspath(sys.argv[1])))+f"/work/{cf['name']}/recon"; B=pc.Reconstruction(W+'/'+sys.argv[2]); ix=np.load(W+'/sel.npy'); S=[]
for i in B.reg_image_ids():
    im=B.images[i]
    if im.name[1]!='0': continue
    k=int(im.name[3:8]); a=cv2.imread(f"{os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(sys.argv[1]))),cf['data'])}/images/{ix[k]}_lidar_image_array_.jpg"); v,u=np.nonzero(a.max(2)>90); w=(a[v,u].min(1)>200); p=np.c_[112-v,112-u]*.0225; p=p[~w]; r=np.hypot(*p.T); p=p[(r>.45)&(r<2.4)]; F=im.cam_from_world().rotation.matrix()[2]; F=F[:2]/np.linalg.norm(F[:2]); S.append((im.projection_center()[:2],F,p))
S=S[::2]; n=np.concatenate([np.full(len(s[2]),i) for i,s in enumerate(S)]); P=np.concatenate([s[2] for s in S]); C=np.array([s[0] for s in S]); F=np.array([s[1] for s in S]); print('時刻',len(S),'点',len(P))
def world(s,dx,yaw): c,q=np.cos(yaw),np.sin(yaw); x,y=P[:,0]*c-P[:,1]*q+dx,P[:,0]*q+P[:,1]*c; f=F[n]; return s*C[n]+np.c_[f[:,0]*x-f[:,1]*y,f[:,1]*x+f[:,0]*y]
def cost(a,b=.04):
    X=world(*a); g=np.floor(X/b).astype(int); g-=g.min(0); H=np.bincount(g[:,0]*(g[:,1].max()+1)+g[:,1]); return -np.sum(H.astype(float)**2)/len(X)**2*1e4
best=min(((cost((s,d,y)),s,d,y) for s in np.arange(.85,1.2,.025) for d in(-.1,-.05,0,.05,.1) for y in(-.05,0,.05)),key=lambda q:q[0]); r=minimize(lambda q:cost(q,.03),best[1:],method='Nelder-Mead',options=dict(initial_simplex=np.array(best[1:])+np.array([[0,0,0],[.02,0,0],[0,.04,0],[0,0,.03]]))); print('荒い',best,'縮尺 %.4f 前後 %.3f 向き %.1f度'%(r.x[0],r.x[1],np.degrees(r.x[2])))
for h in(0,1): m=(n%2)==h; P0,n0=P,n; P,n=P[m],n[m]; q=minimize(lambda q:cost(q,.03),r.x,method='Nelder-Mead',options=dict(initial_simplex=r.x+np.array([[0,0,0],[.02,0,0],[0,.04,0],[0,0,.03]]))).x; P,n=P0,n0; print('  半分ずつ %.4f'%q[0])
X=world(*r.x); g=np.floor(X/.02).astype(int); g-=g.min(0)-20; H=np.zeros(g.max(0)+40); np.add.at(H,(g[:,0],g[:,1]),1); im=np.clip(H*12,0,255).astype('u1'); c=((r.x[0]*C/.02)-(np.floor(X/.02).min(0)-20)).astype(int); im=cv2.cvtColor(im,cv2.COLOR_GRAY2BGR); [cv2.circle(im,(int(q[1]),int(q[0])),1,(0,140,255),-1) for q in c]; cv2.imwrite(W+'/lidar.png',im)
np.savez(W+'/lidar_pts.npz',X=X/r.x[0],n=n,r=np.hypot(*P.T))
