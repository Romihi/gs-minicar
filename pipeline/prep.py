"""録画から写真を選ぶ(自己位置の記録は使わない)。車体マスク・取り付け位置・照合する組も作る。python prep.py <courses/名前.json>  出力 work/<名前>/recon"""
import sys,os,json,cv2,numpy as np; from concurrent.futures import ThreadPoolExecutor; from scipy.spatial.transform import Rotation as Ro
cv2.setNumThreads(1); cf=json.load(open(sys.argv[1],encoding='utf8')); RT=os.path.dirname(os.path.dirname(os.path.abspath(sys.argv[1]))); D=os.path.join(RT,cf['data'])+'/'; cams=cf['cams']; W,H=cf['size']; O=RT+f"/work/{cf['name']}/recon"; os.makedirs(O+'/input',exist_ok=True)
man=open(D+'manifest.json').read().splitlines(); p=json.loads(man[4]); dl=set(p.get('deleted_indexes',[])); R=[json.loads(l) for q in p['paths'] for l in open(D+q)]; key=lambda c:(f'{c}/image_array'); R=[r for r in R if r['_index'] not in dl and all(r.get(key(c)) for c in cams)]; BP=cf.get('body_poly',{})
if len(R)<100: sys.exit(f'{cams} の写真がそろった行が {len(R)} 行しかありません。カメラの選び方を確かめてください')
rd=lambda r,c:cv2.imread(D+'images/'+r[key(c)])
h0,w0=rd(R[0],cams[0]).shape[:2]; px=lambda v:int(round(v*h0/224)); print('元の画素',w0,'x',h0); ex=ThreadPoolExecutor(12); th=lambda r:np.stack([cv2.resize(cv2.cvtColor(rd(r,c),6),(32,32),interpolation=cv2.INTER_AREA) for c in cams]); sh=lambda r:np.mean([np.log(cv2.Laplacian(cv2.GaussianBlur(cv2.cvtColor(rd(r,c),6),(0,0),.8),cv2.CV_32F)[px(20):px(130)].var()+1) for c in cams])
Th=np.array(list(ex.map(th,R))).astype('f4'); Q=np.array(list(ex.map(sh,R))); mv=np.r_[1,np.abs(np.diff(Th,axis=0)).mean((1,2,3))]; mv=np.convolve(mv,np.ones(9)/9,'same'); mov=mv>cf.get('still',.25)*np.median(mv)
I=np.nonzero(mov)[0]; n=cf['steps']; sel=[]; 
for w in np.array_split(I,n): sel.append(w[np.argmax(Q[w])])
sel=np.unique(sel); n=len(sel); ix=np.array([R[i]['_index'] for i in sel]); np.save(O+'/sel.npy',ix); print(cf['name'],'写真',len(R),'動いている',len(I),'選んだ時刻',n,'鮮明さ(選/全) %.2f / %.2f'%(np.median(Q[sel]),np.median(Q)))
def wr(k):
    for j,c in enumerate(cams): cv2.imwrite(f'{O}/input/c{j}_{k:05d}.png',cv2.resize(rd(R[sel[k]],c),(W,H),interpolation=cv2.INTER_CUBIC))
list(ex.map(wr,range(n)))
rng=np.random.default_rng(0); vis=[]; nobody=[]
for j,c in enumerate(cams):
    M=np.stack(list(ex.map(lambda i:cv2.GaussianBlur(cv2.cvtColor(rd(R[i],c),6),(0,0),1.),rng.choice(I,240,replace=False)))).astype('f4'); m=np.median(M,0); e=np.hypot(*np.gradient(m)); b=(e>max(3.,cf.get('body_k',4)*np.median(e[px(120):]))).astype('u1'); b[:cf.get('body_top',[px(95)]*9)[j]]=0; b=cv2.morphologyEx(np.pad(b,((0,13),(0,0)),mode='edge'),cv2.MORPH_CLOSE,np.ones((13,13),'u1'))[:h0]; nl,lab,st,_=cv2.connectedComponentsWithStats(b); mk=np.full((h0,w0),255,'u1')
    if c in BP:   # 手で決めた車体の輪郭(画像の幅と高さを1とした割合)
        for q in BP[c]: cv2.fillPoly(mk,[np.round(np.array(q)*[w0,h0]).astype(np.int32)],0)
    elif j in cf['body']:
        for q in range(1,nl):
            if st[q,4]>300 and (lab[-12:]==q).any(): h=cv2.convexHull(np.argwhere(lab==q)[:,::-1].astype(np.int32)); cv2.fillPoly(mk,[h],0)
        mk=cv2.erode(mk,np.ones((9,9),'u1'))
    if cf.get('circle'): yy,xx=np.mgrid[:h0,:w0]; cx,cy,rx,ry=cf['circle']; mk[((xx-cx)/rx)**2+((yy-cy)/ry)**2>1]=0
    cv2.imwrite(f'{O}/mask{j}.png',cv2.resize(mk,(W,H),interpolation=cv2.INTER_NEAREST)); e_=rd(R[sel[n//3]],c); e2=e_.copy(); e2[mk==0]//=3; vis.append(np.hstack([np.repeat(m[...,None],3,2).astype('u1'),e_,e2])); print(' ',c,'隠す割合 %.2f'%(mk==0).mean()); j in cf['body'] and (mk==0).mean()<.01 and nobody.append(c)
cv2.imwrite(O+'/bodychk.png',np.vstack(vis))
if nobody: sys.exit(f'車体を隠す所が見つかりません: {nobody}。設定の body_poly に輪郭を入れるか、車体が写らないカメラなら body から外してください')
if len(cams)>1:   # 取り付け位置(設定の mount。基準は1番目のカメラ)
    q=cf['mount']
    json.dump([{'cameras':[{'image_prefix':'c0_','ref_sensor':True}]+[{'image_prefix':f'c{j}_','cam_from_rig_rotation':q[c]['rotation_wxyz'],'cam_from_rig_translation':q[c]['translation_m']} for j,c in enumerate(cams) if j]}],open(O+'/rig.json','w'))
# 照合の組: 時間が近いもの + 見た目が似た時刻(別の周)。
F=Th[sel]; F=F-F.mean((2,3),keepdims=True); F/=F.std((2,3),keepdims=True)+5; F=F[:,:,:20].reshape(n,-1); F/=np.linalg.norm(F,axis=1)[:,None]; S=F@F.T; P=set(); add=lambda c,a,d,b:P.add(tuple(sorted((f'c{c}_{a:05d}.png',f'c{d}_{b:05d}.png')))) if (c,a)!=(d,b) else None; SEQ=cf.get('seq',5); K=cf.get('near',12)
for k in range(n):
    s=S[k].copy(); s[max(0,k-SEQ):k+SEQ+1]=-9; N=[]
    for j in np.argsort(-s)[:200]:
        if all(abs(j-x)>1 for x in N): N.append(j)
        if len(N)==K: break
    for c in range(len(cams)):
        for d in range(1,SEQ+1):
            if k+d<n: add(c,k,c,k+d)
        for j in N: add(c,k,c,j)
        for c2 in range(len(cams)):
            if c2!=c:
                for d in (-6,-4,-2,-1,0,1,2,4,6) if len(cams)>1 else ():
                    if 0<=k+d<n: add(c,k,c2,k+d)
                for j in N[:3]: add(c,k,c2,j)
open(O+'/pairs.txt','w',newline='\n').write('\n'.join(' '.join(p) for p in sorted(P))+'\n'); [open(f'{O}/list{c}.txt','w',newline='\n').write(''.join(f'c{c}_{k:05d}.png\n' for k in range(n))) for c in range(len(cams))]; print('組',len(P))
