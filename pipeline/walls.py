"""証拠 -> 壁の線。2種類(奥行き / 3Dモデルの点)を重ねる。しきい値は全コース共通で、ここにだけ書く。"""
import numpy as np
from scipy.ndimage import gaussian_filter,label,binary_closing,maximum_filter,distance_transform_edt as edt
from scipy.spatial import cKDTree
RS=.02; SH=.2; EV=.5; BINS=2; NEAR=.25; MINLEN=.3
class Grid:
    def __init__(s,path): s.lo=path.min(0)-2.5; s.wh=((path.max(0)+2.5-s.lo)/RS).astype(int)
    def add(s,M,P,w): i=((P[:,1]-s.lo[1])/RS).astype(int); j=((P[:,0]-s.lo[0])/RS).astype(int); m=(i>=0)&(i<s.wh[1])&(j>=0)&(j<s.wh[0]); M+=np.bincount(i[m]*s.wh[0]+j[m],w[m],M.size).reshape(M.shape)
    def zero(s): return np.zeros(s.wh[::-1])
    def xy(s,m): i,j=np.nonzero(m); return np.c_[s.lo[0]+(j+.5)*RS,s.lo[1]+(i+.5)*RS]
    def at(s,M,P): i=np.clip(((P[:,1]-s.lo[1])/RS).astype(int),0,M.shape[0]-1); j=np.clip(((P[:,0]-s.lo[0])/RS).astype(int),0,M.shape[1]-1); return M[i,j]
POW=2   # 近くから見た光線をどれだけ重く見るか
wt=lambda t:(1/.4**2)*(.4/np.maximum(t,.4))**POW
def depth_map(G,O,V,T,F):
    hit=G.zero(); pas=G.zero(); g=np.isfinite(T); G.add(hit,O[g]+V[g]*T[g][:,None],wt(T[g])); e=np.where(g,T-.06-.05*T,F)
    for t in np.arange(0,2.0,RS): m=t<e; G.add(pas,O[m]+V[m]*t,np.full(m.sum(),2*wt(t)*RS))
    h,p=gaussian_filter(hit,1.2),gaussian_filter(pas,1.2); return h,p,(h/(h+p+1e-9)>SH)&(h>EV)
def model_map(G,X,o,hb):   # 5cmごとの高さの段のうち、いくつに物があるか。点の密度に左右されにくい
    n=int(round((hb[1]-hb[0])/.05)); c=G.zero(); M=G.zero()
    for b in range(n): m=(X[:,2]>=hb[0]+b*.05)&(X[:,2]<hb[0]+(b+1)*.05); a=G.zero(); G.add(a,X[m,:2],o[m]); a=gaussian_filter(a,1.5)*2*np.pi*1.5**2; c+=a>.6; M+=a
    return M,c>=BINS
def thin(m):   # Zhang-Suen の細線化
    m=np.pad(m,1).astype(np.uint8)
    while True:
        ch=False
        for st in(0,1):
            N=[np.roll(m,s,(0,1)) for s in((1,0),(1,-1),(0,-1),(-1,-1),(-1,0),(-1,1),(0,1),(1,1))]; n=sum(N); t=sum(((N[k]==0)&(N[(k+1)%8]==1)).astype(np.uint8) for k in range(8)); a,b,c,d=N[0],N[2],N[4],N[6]
            k=(m==1)&(n>=2)&(n<=6)&(t==1)&((a*b*c==0)&(b*c*d==0) if st==0 else (a*b*d==0)&(a*c*d==0))
            if k.any(): m[k]=0; ch=True
        if not ch: return m[1:-1,1:-1].astype(bool)
def drop_short(m,L):
    l,n=label(m,np.ones((3,3))); s=np.bincount(l.ravel()); s[0]=0; return (s*RS>=L)[l]
def ridge(m): return drop_short(thin(binary_closing(m,iterations=3)),MINLEN)
def calibrate(O,V,T,S,B=(-.06,-.03,0,.03,.06)):   # 奥行きの距離の癖(遠くを遠く見すぎる等)を、3Dモデルの壁に合わせて1本の直線で直す
    g=np.isfinite(T); O,V,T=O[g],V[g],T[g]; s=np.random.default_rng(0).permutation(len(T))[:15000]; O,V,T=O[s],V[s],T[s]; tr=cKDTree(S if TARGET is None else TARGET); w=wt(T) if NEARW else np.ones(len(T))
    f=lambda a,b:np.average(np.minimum(tr.query(O+V*(a*T+b)[:,None],distance_upper_bound=CAP)[0],CAP),weights=w); return min(((f(a,b),a,b) for a in np.arange(.7 if NEARW or CAP!=.2 or TARGET is not None else .8,1.16,.05) for b in B))
LOW=.35; HIGH=2.
CAP=.2; NEARW=False; TARGET=None   # 直し方の試行用: 合わせる範囲、近い光線を重く見るか、合わせる相手(Noneなら3Dモデルの壁)
FOOT=False; PHOTO=False; KS=np.arange(.8,1.26,.05); PRIOR=.03   # 段階4: 足元の画素から出した距離を使う / 写真ごとに3Dモデルの壁へ合わせる
def per_photo(O,V,T,I,S):   # 写真1枚ごとの距離の倍率。合わせる壁が少ない写真は1に近いまま
    g=np.nonzero(np.isfinite(T))[0]; tr=cKDTree(S); n=I.max()+1; cnt=np.bincount(I[g],minlength=n); C=np.stack([np.bincount(I[g],np.minimum(tr.query(O[g]+V[g]*(k*T[g])[:,None],distance_upper_bound=.2)[0],.2),n)/np.maximum(cnt,1)+PRIOR*abs(np.log(k))/.2 for k in KS]); b=C.argmin(0); w=np.clip(cnt/60,0,1); return (1+w*(KS[b]-1))[I]
SNAP=0; SNAPW=.3   # 段階4: 奥行きだけの壁の位置を、近くから見た光線の集まる所へ寄せる(0なら使わない)
def snap(G,P,O,V,T,path):   # 壁の有無は全部の光線で決め、位置は近い光線(重み 1/距離^SNAP)で決める
    if not SNAP or len(P)<5: return P
    g=np.isfinite(T); H=G.zero(); G.add(H,O[g]+V[g]*T[g][:,None],(.4/np.maximum(T[g],.4))**SNAP); H=gaussian_filter(H,1.5); d,i=cKDTree(path).query(P); n=(P-path[i])/np.maximum(d,1e-6)[:,None]; S=np.arange(-SNAPW,SNAPW+.001,.02); Y=np.stack([G.at(H,P+n*s) for s in S],1); nb=cKDTree(P).query_ball_point(P,.2)
    C=np.stack([Y[q].mean(0) for q in nb]); sh=S[C.argmax(1)]; sh=np.array([np.median(sh[q]) for q in nb]); sh=np.array([sh[q].mean() for q in nb]); return P+n*np.minimum(sh,np.inf)[:,None]
def seen_faces(G,mask,path,dm=None,rng=2.):   # 走った位置から見える、最初に当たる面だけを壁とする
    P=path[::max(1,len(path)//500)]; a=np.radians(np.arange(0,360,.75)); V=np.c_[np.cos(a),np.sin(a)]; hit=np.zeros_like(mask); alive=np.ones((len(P),len(V)),bool); free=np.zeros_like(mask); n=np.zeros(mask.shape); left=np.full(alive.shape,99.); STOP=.15   # 奥行きが壁と言う帯を抜けて15cm進んだら、その先は見えないはずなので止める
    for t in np.arange(0,rng,RS*.8):
        p,q=np.nonzero(alive)
        if not len(p): break
        X=P[p]+V[q]*t; i=np.clip(((X[:,1]-G.lo[1])/RS).astype(int),0,mask.shape[0]-1); j=np.clip(((X[:,0]-G.lo[0])/RS).astype(int),0,mask.shape[1]-1); h=mask[i,j]
        if t<.08: h&=False   # 車のすぐそばの浮遊物
        np.add.at(n,(i[h],j[h]),1)
        if dm is not None and t>.15: q_=dm[i,j]; left[p[q_],q[q_]]=t; h=h|(t-left[p,q]>STOP)
        free[i[~h],j[~h]]=True; alive[p[h],q[h]]=False
    return n>=2,free
def build(z,hb,sel=None,cal=True):
    path=z['path']; G=Grid(path); k=np.ones(len(z['i']),bool) if sel is None else sel[z['i']]; O,V,T,F,I=[z[q][k] for q in('O','V','T','F','i')]; T=T.copy()
    if FOOT: Tf=z['Tf'][k]; q=np.isfinite(Tf); T[q]=Tf[q]
    M,strong=model_map(G,z['S'],z['So'],hb); _,_,d0=depth_map(G,O,V,T,F); half=M>.5*maximum_filter(M,int(.3/RS)|1)
    def model(d): m=half&(((M>LOW)&(edt(~d)*RS<NEAR))|((M>HIGH)&strong)); return drop_short(m,.12)
    m=model(d0); f,_=seen_faces(G,m,path); Sx=G.xy(f); cs=[]
    if cal:
        for c in np.unique(z['cam']): q=z['cam'][I]==c; r=calibrate(O[q],V[q],T[q],Sx,(-.15,-.12,-.09,-.06,-.03,0,.03,.06) if FOOT else (-.06,-.03,0,.03,.06)); cs.append(r); T[q]=r[1]*T[q]+r[2]
        if PHOTO: T=T*per_photo(O,V,T,I,Sx)
    h,p,dm=depth_map(G,O,V,T,F); m=model(dm); Dl=ridge(dm)
    if SNAP: Pd=snap(G,G.xy(Dl),O,V,T,path); W_=G.zero(); G.add(W_,Pd,np.ones(len(Pd))); Dl=ridge(W_>0); dm=dm|(edt(~Dl)*RS<.05)
    far=edt(~m)*RS>NEAR; dl=Dl&far   # 奥行きだけの壁は、3Dモデルに壁がない所にだけ足す
    f,free=seen_faces(G,m|dl,path,dm); f=drop_short(f,.12); n=lambda q:G.xy(q); conf=f&(edt(~dm)*RS<.12); return dict(G=G,wall=n(f),both=n(f&m&conf),model_only=n(f&m&~conf),depth_only=n(f&dl),S=n(f&m),D=n(Dl),free=free,cal=cs,M=M,dm=dm)
# ---- 段階3: 偽の短い壁を減らし、切れた壁をつなぐ ----
PIECE=.10; GAP=.8; TURN=40; CHAIN=.6; CHAIN_D=1.0; CLEAR=.10; FILL=.18
def pieces(P):   # 点の集まり -> 近いものどうしのかたまり
    from scipy.sparse.csgraph import connected_components
    n=len(P); q=cKDTree(P).query_pairs(.05,output_type='ndarray'); from scipy.sparse import coo_matrix; return connected_components(coo_matrix((np.ones(len(q)),(q[:,0],q[:,1])),(n,n)),directed=False)[1]
def ends(X):   # かたまりの両端の点と、外へ向かう向き
    c=X.mean(0); d=np.linalg.svd(X-c,full_matrices=False)[2][0]; s=(X-c)@d; o=[]
    for g in(1,-1):
        e=X[np.argmax(g*s)]; N=X[np.linalg.norm(X-e,axis=1)<.35]; v=np.linalg.svd(N-N.mean(0),full_matrices=False)[2][0] if len(N)>4 else d; v=v*np.sign(v@(e-c) or 1); o.append((e,v))
    return o,np.ptp(s)
def link(A,B): n=max(2,int(np.linalg.norm(B-A)/RS)+1); return A+(B-A)*np.linspace(0,1,n)[:,None]
def clean(r,z,rounds=3):
    G=r['G']; path=z['path']; Tp=cKDTree(path); P=np.r_[r['both'],r['model_only'],r['depth_only']]; src=np.r_[np.zeros(len(r['both'])),np.ones(len(r['model_only'])),np.full(len(r['depth_only']),2)].astype(int); dm=r['dm']
    k=Tp.query(P)[0]>CLEAR; P,src=P[k],src[k]   # 車が通った所に壁はない
    for rd in range(rounds):
        if rd==1 and FILL:   # 1回目で埋まらなかった切れ目には、奥行きの線を戻す
            D=r['D']; D=D[(cKDTree(P).query(D)[0]>FILL)&(Tp.query(D)[0]>CLEAR)]; P=np.r_[P,D]; src=np.r_[src,np.full(len(D),2)]
        lab=pieces(P); n=lab.max()+1; X=[P[lab==i] for i in range(n)]; E=[ends(x) if len(x)>2 else ([(x[0],np.zeros(2))]*2,0.) for x in X]; ok=[i for i in range(n) if E[i][1]>=PIECE]; N=[(i,j,*E[i][0][j]) for i in ok for j in(0,1)]; C=[]
        for a in range(len(N)):
            for b in range(a+1,len(N)):
                i,_,p,u=N[a]; j,_,q,v=N[b]
                if i==j: continue
                g=np.linalg.norm(q-p)
                if g>GAP: continue
                w=(q-p)/max(g,1e-6); cu,cv=u@w,-(v@w)
                if g>.12 and min(cu,cv)<np.cos(np.radians(TURN)): continue
                L=link(p,q)
                if Tp.query(L)[0].min()<CLEAR+.03: continue
                if g>.25 and G.at(dm,L).mean()<.5: continue   # 長い切れ目は、奥行きも壁と言っている時だけつなぐ
                C.append((g*(2-min(cu,cv)),a,b,L))
        C.sort(key=lambda c:c[0]); used=set(); par=list(range(n)); LK=[]
        def find(i):
            while par[i]!=i: i=par[i]
            return i
        for _,a,b,L in C:
            if a in used or b in used: continue
            used|={a,b}; par[find(N[a][0])]=find(N[b][0]); LK.append((N[a][0],L))
        root=np.array([find(i) for i in range(n)]); ln=np.zeros(n); cf=np.zeros(n)
        for i in range(n): ln[root[i]]+=E[i][1]; cf[root[i]]+=E[i][1]*np.mean(src[lab==i]==0)
        need=np.where(cf>.4*ln,CHAIN,CHAIN_D); keep=ln>=need   # つながった全体の長さで残すか決める。奥行きだけの壁には厳しく
        k=keep[root[lab]]; LK=[l for i,l in LK if keep[root[i]]]; Q=np.concatenate(LK) if LK else np.zeros((0,2)); P=np.r_[P[k],Q]; src=np.r_[src[k],np.full(len(Q),3)]
        m=G.zero(); G.add(m,P,np.ones(len(P))); m=gaussian_filter((m>0).astype(float),.8)>.15; f,free=seen_faces(G,m,path); s=cKDTree(G.xy(f)).query(P)[0]<.045; P,src=P[s],src[s]   # つないだ壁の裏は見えないはず
    return dict(G=G,wall=P,sure=P[src!=3],both=P[(src==0)|(src==3)],src=src,free=free)
