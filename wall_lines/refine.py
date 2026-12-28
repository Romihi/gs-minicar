"""壁の線を写真の根元へ合わせる。各点で、線を横切る向きの色の段差が一番強い所を多数の写真から選ぶ。python wall_lines/refine.py <コース> <線.json> [最大距離 m] [探す幅 m]  -> work/<コース>/lines/fit.json(同じ形)。線の "side"(0/1)は、線のどちら側から見て合わせるか"""
import sys,json,os,warnings,numpy as np,cv2; from concurrent.futures import ThreadPoolExecutor
warnings.simplefilter('ignore'); H=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); n=sys.argv[1]; FAR=float(sys.argv[3]) if len(sys.argv)>3 else 1.6; SP=float(sys.argv[4]) if len(sys.argv)>4 else .16; W=f'{H}/work/{n}/'; M=np.array(json.load(open(W+'walls.json'))['map_from_model']); Mi=np.linalg.inv(M); p=np.load(W+'poses_all.npz',allow_pickle=True); K=p['K']; cam=p['cam']; cs=sorted(set(cam.tolist())); R=p['R']; C0=p['C']; C=C0@M[:3,:3].T+M[:3,3]; F=(R[:,2]@M[:3,:3].T); LJ=json.load(open(sys.argv[2],encoding='utf8'))['walls']; L={w['name']:w['points'] for w in LJ if len(w['points'])>1}; SD={w['name']:w['side'] for w in LJ if 'side' in w}; nm=[os.path.basename(str(q)) for q in p['img']]
with ThreadPoolExecutor(8) as E: I=list(E.map(lambda q:cv2.GaussianBlur(cv2.imread(W+'recon/input/'+q),(0,0),.8).astype('f4'),nm))
mk={c:cv2.erode(cv2.imread(f"{W}recon/mask{nm[list(cam).index(c)][1]}.png",0),np.ones((5,5),'u1')) for c in cs}; ZF=float(os.environ.get('ZF') or 0); TAG=os.environ.get('TAG') or ''; OF=np.arange(-SP,SP+.001,.01); B=4
def proj(i,P): q=(P@Mi[:3,:3].T+Mi[:3,3]-C0[i])@R[i].T; k=K[cs.index(cam[i])]; r=np.hypot(q[...,0],q[...,1])+1e-9; t=np.arctan2(r,q[...,2]); s=t*(1+k[4]*t**2+k[5]*t**4+k[6]*t**6+k[7]*t**8)/r; return (q[...,0]*s*k[0]+k[2]-.5).astype('f4'),(q[...,1]*s*k[1]+k[3]-.5).astype('f4'),t<1.4
def resample(P,st=.1):
    P=np.array(P,float); o=[]
    for a,b in zip(P,P[1:]): m=max(1,int(round(np.hypot(*(b-a))/st))); o.append(np.linspace(a,b,m,endpoint=False))
    return np.r_[np.concatenate(o),P[-1:]]
def one(a):   # 1点。車がいる側ごとに分けて(板の厚みの両面)
    P,nv=a; tv=np.array([-nv[1],nv[0]]); v=P-C[:,:2]; d=np.hypot(*v.T); S={0:[],1:[]}; k=np.nonzero((d<FAR)&(d>float(os.environ.get("NEAR") or .3))&(np.abs(v@nv)/d>.35))[0]
    for i in k:
        s=int((C[i,:2]-P)@nv>0); sg=1 if s else -1; X=P+OF[:,None,None]*nv*sg+(np.array([-.03,0,.03])[None,:,None]*tv); Q=np.concatenate([X,np.full((*X.shape[:2],1),ZF)],-1); u,w,ok=proj(i,Q); h,wd=I[i].shape[:2]; ok&=(u>3)&(u<wd-4)&(w>3)&(w<h-4)
        if not ok.all() or (cv2.remap(mk[cam[i]],u,w,0,borderValue=0)<128).any(): continue
        c=cv2.remap(I[i],u,w,1).mean(1); m=np.cumsum(np.r_[np.zeros((1,3)),c],0); e=np.full(len(OF),np.nan); j=np.arange(B,len(OF)-B); a_=(m[j]-m[j-B])/B; b_=(m[j+B+1]-m[j+1])/B; q=np.abs(a_-b_).max(-1)
        e[j]=q/(q.max()+8); S[s].append((e,d[i],OF[j[q.argmax()]]))
    o=[]
    for s in(0,1):
        if len(S[s])<6: o.append(None); continue
        E_=np.array([x[0] for x in S[s]]); w=1/np.array([x[1] for x in S[s]])**2; A=np.average(E_,0,weights=w); j=np.nanargmax(A); o.append(((1 if s else -1)*OF[j],len(S[s]),float(A[j]),float(np.percentile(np.abs(np.array([x[2] for x in S[s]])-OF[j]),60))))
    return o
out={}
for k,P in L.items():
    X=resample(P); t=np.gradient(X,axis=0); t/=np.linalg.norm(t,axis=1)[:,None]; N=np.c_[-t[:,1],t[:,0]]
    with ThreadPoolExecutor(8) as E: r=list(E.map(one,zip(X,N)))
    out[k]=dict(X=X.tolist(),N=N.tolist(),r=r)
    for s in(0,1):
        q=[a[s] for a in r]; z=np.array([[a[0],a[1],a[2],a[3]] if a else [np.nan]*4 for a in q])
        if np.isfinite(z[:,0]).sum()>2: print('%-7s 側%d 合った点 %d/%d ずれ cm 中央 %+.1f |90%%| %.1f 写真ごとのばらつき %.1f'%(k,s,np.isfinite(z[:,0]).sum(),len(z),100*np.nanmedian(z[:,0]),100*np.nanpercentile(abs(z[:,0]),90),100*np.nanmedian(z[:,3])),' '.join('--' if np.isnan(a) else '%d'%round(100*a) for a in z[:,0]))
for k,v in out.items(): SD.setdefault(k,int(sum(a[1] is not None for a in v['r'])>sum(a[0] is not None for a in v['r'])))
NEW={}
from scipy.ndimage import median_filter,gaussian_filter1d
def rdp(P,e):
    if len(P)<3: return P
    a,b=P[0],P[-1]; d=b-a; Ln=np.hypot(*d); r=np.abs((P[:,0]-a[0])*d[1]-(P[:,1]-a[1])*d[0])/Ln if Ln>1e-6 else np.hypot(*(P-a).T); i=r.argmax(); return np.r_[rdp(P[:i+1],e)[:-1],rdp(P[i:],e)] if r[i]>e else np.array([a,b])
for k,v in out.items():
    s=SD.get(k,0); z=np.array([a[s][0] if a[s] and a[s][3]<.06 and abs(a[s][0])<SP-.045 else np.nan for a in v['r']]); f=np.isfinite(z); X=np.array(v['X']); N=np.array(v['N'])
    if f.sum()>3: j=np.arange(len(z)); z=np.interp(j,j[f],z[f]); z=gaussian_filter1d(median_filter(z,5,mode='nearest'),.7,mode='nearest'); X=X+N*z[:,None]
    NEW[k]=rdp(X,.012).round(3).tolist(); print(k,'使えた点 %d/%d'%(f.sum(),len(f)),'動かした量 cm 中央 %.1f 最大 %.1f'%(100*np.median(abs(z)) if f.sum()>3 else 0,100*np.nanmax(abs(z)) if f.sum()>3 else 0))
os.makedirs(W+'lines',exist_ok=True); json.dump(dict(walls=[{**w,'points':NEW[w['name']]} for w in LJ if w['name'] in NEW]),open(f'{W}lines/fit{TAG}.json','w',encoding='utf8'),ensure_ascii=False,indent=1)

sp=[];pk=[];nn=[]
for k,v in out.items():
    for a in v['r']:
        b=a[SD.get(k,0)]
        if b and b[1]>=20: sp.append(b[3]); pk.append(b[2]); nn.append(b[1])
print('まとめ 床 %+.3f m 点 %d 写真ごとのばらつき 中央 %.2f 平均 %.2f cm 段差の強さ %.4f'%(ZF,len(sp),100*np.median(sp),100*np.mean(sp),np.mean(pk)))
