"""壁の線を元の写真に重ねる。python wall_lines/overlay.py <コース> <線.json> <出力の名前> <x,y> ...  -> work/<コース>/lines/<名前>.png
環境変数 TOP=3 で、1か所につき違う時刻の写真を3枚出し、指定した場所に赤い丸を付ける"""
import sys,json,os,numpy as np,cv2; H=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); n=sys.argv[1]; W=f'{H}/work/{n}/'; M=np.array(json.load(open(W+'walls.json'))['map_from_model']); Mi=np.linalg.inv(M); p=np.load(W+'poses_all.npz',allow_pickle=True); K=p['K']; cs=sorted(set(p['cam'].tolist())); LJ=json.load(open(sys.argv[2],encoding='utf8'))['walls']; L={w['name']:w['points'] for w in LJ if len(w['points'])>1}; C=p['C']@M[:3,:3].T+M[:3,3]; F=(p['R'][:,2]@M[:3,:3].T)[:,:2]; F/=np.linalg.norm(F,axis=1)[:,None]
def proj(i,P): X=np.asarray(P,float)@Mi[:3,:3].T+Mi[:3,3]; q=(X-p['C'][i])@p['R'][i].T; k=K[cs.index(p['cam'][i])]; r=np.hypot(q[:,0],q[:,1])+1e-9; t=np.arctan2(r,q[:,2]); s=t*(1+k[4]*t**2+k[5]*t**4+k[6]*t**6+k[7]*t**8)/r; return np.c_[q[:,0]*s*k[0]+k[2],q[:,1]*s*k[1]+k[3]],t
ts=[]; s=2.; TOP=int(os.environ.get('TOP') or 1); tm=np.array([int(os.path.basename(str(q))[3:8]) for q in p['img']])
def pick(e):   # 点数の良い順に、時刻が離れた写真を TOP 枚
    o=[]
    for i in np.argsort(e):
        if all(abs(tm[i]-tm[j])>3 for j in o): o.append(int(i))
        if len(o)==TOP: break
    return o
for a,i,t,d in [(a,i,t,d) for a in sys.argv[4:] for t in [np.array([float(v) for v in a.split(',')])] for v in [t-C[:,:2]] for d in [np.linalg.norm(v,axis=1)] for i in pick(np.degrees(np.arccos(np.clip((v*F).sum(1)/d,-1,1)))/40+abs(d-1.1)*1.2)]:
    im=cv2.imread(W+'recon/input/'+os.path.basename(str(p['img'][i]))); im=cv2.resize(im,None,fx=s,fy=s,interpolation=2)
    for q,P in L.items():
        P=np.array(P,float); D=np.concatenate([np.linspace(a_,b,max(2,int(np.hypot(*(b-a_))/.03))) for a_,b in zip(P,P[1:])]); D=D[np.linalg.norm(D-C[i,:2],axis=1)<4]
        if len(D):
            u,th=proj(i,np.c_[D,0*D[:,0]]); [cv2.circle(im,(int(x*s),int(y*s)),1,(0,255,255),-1) for (x,y),o in zip(u,th<1.5) if o]
    if TOP>1:
        u,th=proj(i,np.r_[t,0][None])
        if th[0]<1.5: cv2.circle(im,(int(u[0,0]*s),int(u[0,1]*s)),9,(0,0,255),2)
    cv2.putText(im,f'{a} #{i} {d[i]:.1f}m',(6,16),0,.5,(0,0,0),3); cv2.putText(im,f'{a} #{i} {d[i]:.1f}m',(6,16),0,.5,(255,255,255),1); ts.append(im)
while len(ts)%3: ts.append(ts[0]*0)
cv2.imwrite(f'{W}lines/{sys.argv[3]}.png',np.vstack([np.hstack(ts[k:k+3]) for k in range(0,len(ts),3)]))
