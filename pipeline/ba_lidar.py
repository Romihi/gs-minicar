"""広いコース用の位置の仕上げ。車の走行線(地図の座標、m)と、測ったカメラの取り付けを初期値にして、写真で合わせる。
python ba_lidar.py <courses/名前.json>    先に sfm.sh で recon/db.db(特徴点と照合)を作っておく。出力 recon/baD, used.txt, lidar_fit.json
設定: "traj" = 走行線の CSV(列 t,x_m,y_m,yaw_rad。t は写真の t_acq と同じ時計) か "record"(録画の自己位置 fused/slam)
      "rig"  = {カメラ名: {pos_m:[前,左,上], yaw_deg(左+), pitch_deg(下+), roll_deg}}、"cam_lag_s" = 写真の時刻が実際の撮影より遅れている秒数"""
import sys,os,json,glob,time,sqlite3,numpy as np,pycolmap as pc; from scipy.spatial.transform import Rotation as Ro
cf=json.load(open(sys.argv[1],encoding='utf8')); RT=os.path.dirname(os.path.dirname(os.path.abspath(sys.argv[1]))); G=f"{RT}/work/{cf['name']}/recon/"; D=os.path.join(RT,cf['data'])+'/'; CN=cf['cams']; NC=len(CN); W,H=cf['size']; RIG=[cf['rig'][c] for c in CN]; MP=np.array([r['pos_m'] for r in RIG],float); t0=time.time()
rows={}
for f in glob.glob(D+'catalog_*.catalog'):
    for l in open(f,encoding='utf8'):
        if l.strip(): r=json.loads(l); rows[r['_index']]=r
sel=np.load(G+'sel.npy'); ts0=lambda r:r['_timestamp_ms']/1000.; T0=np.array([[rows[k].get(f'{c}/t_acq') or ts0(rows[k]) for c in CN] for k in sel],float); lag=float(cf.get('cam_lag_s',0.)); own=[f'{c}/t_acq' in rows[int(sel[0])] for c in CN]
if not all(own): print('写真ごとの時刻がないカメラは、行の時刻で代用します',[c for c,o in zip(CN,own) if not o])
if cf['traj']=='record':
    K=sorted(rows); src=next((p for p in('fused','slam') if sum(rows[k].get(p+'/x') is not None for k in K)>len(K)*.5),None)
    if not src: sys.exit('録画に自己位置(fused / slam)がありません。走行線の CSV を指定してください')
    a=np.array([[ts0(rows[k])-(rows[k].get('slam/pose_lag_ms') or 0)/1e3*(src=='slam'),*[rows[k].get(f'{src}/{q}') if rows[k].get(f'{src}/{q}') is not None else np.nan for q in('x','y','theta')]] for k in K],float); a=a[np.isfinite(a).all(1)]; J=dict(t=a[:,0],x=a[:,1],y=a[:,2],a=a[:,3]); print('走行線: 録画の',src,len(a),'行')
else: p=os.path.join(RT,cf['traj']); a=np.genfromtxt(p,delimiter=',',names=True); J=dict(t=a['t'],x=a['x_m'],y=a['y_m'],a=a['yaw_rad']); print('走行線:',os.path.basename(os.path.dirname(p)),len(a),'行')
ts,i=np.unique(J['t'],return_index=True); X,Y,YA=J['x'][i],J['y'][i],np.unwrap(J['a'][i]); out=(T0[:,0]<ts[0]-.1)|(T0[:,0]>ts[-1]+.1)
if out.mean()>.05: sys.exit(f'走行線と写真の時刻が合いません(範囲の外が {100*out.mean():.0f}%)。別の録画の走行線ではありませんか')
def base(q): return np.stack([np.interp(q,ts,v) for v in(X,Y,YA)],-1)
def setlag(l):
    global A,gap,lag; lag=l; T=T0-l; A=base(T); i=np.searchsorted(ts,T).clip(1,len(ts)-1); g=ts[i]-ts[i-1]; gap=g*(g>.2)
setlag(lag); F=np.array([[0,-1,0],[0,0,-1],[1,0,0]]).T; MR=[Ro.from_matrix(Ro.from_euler('zy',[r['yaw_deg'],r['pitch_deg']],degrees=True).as_matrix()@F)*Ro.from_euler('z',r.get('roll_deg',0),degrees=True) for r in RIG]; MR0=list(MR)
cx=lambda im:(int(im.name[1]),int(im.name[3:8])); bR=lambda k,c:Ro.from_euler('z',A[k,c,2])
def cen(k,c): return np.r_[A[k,c,:2],0]+bR(k,c).apply(MP[c])
DB=G+'db.db'; db=sqlite3.connect(DB); cams=dict(db.execute('select name,camera_id from images')); ids=dict(db.execute('select name,image_id from images')); c2={}
for n,ci in cams.items(): c2[ci]=int(n[1])
lens={c:list(map(float,(cf['lens'][c]+[0]*8)[:8])) for c in range(NC)}; db.close()
def write(poses,m):
    os.makedirs(m,exist_ok=True); [os.remove(m+'/'+f) for f in os.listdir(m)]
    open(m+'/cameras.txt','w').write(''.join(f'{ci} OPENCV_FISHEYE {W} {H} '+' '.join(map(str,lens[c]))+'\n' for ci,c in c2.items())); open(m+'/points3D.txt','w').close()
    with open(m+'/images.txt','w') as f:
        for n,(R,C) in poses.items(): w=R.inv(); q=w.as_quat(); t=-w.apply(C); f.write(f'{ids[n]} {q[3]} {q[0]} {q[1]} {q[2]} {t[0]} {t[1]} {t[2]} {cams[n]} {n}\n\n')
def good(B): return [im for im in B.images.values() if im.has_pose and im.num_points3D>=40]
def mount(B):   # 今の向きから、取り付けの向きを出し直す
    R=[[] for _ in range(NC)]
    for im in good(B):
        c,k=cx(im)
        if gap[k,c]==0: R[c].append((bR(k,c).inv()*Ro.from_matrix(im.cam_from_world().rotation.matrix()).inv()).as_quat())
    o=[]
    for c in range(NC):
        if len(R[c])<20: print(f'   {CN[c]} 使える写真が少ないので、取り付けは設定のまま'); o.append(MR[c]); continue
        q=Ro.from_quat(R[c]); M=q.mean()
        for _ in range(10): e=(M.inv()*q).magnitude(); M=q[e<=np.median(e)*2.5].mean()
        f=M.apply([0,0,1]); r=M.apply([1,0,0]); print(f'   {CN[c]} の向き 左{np.degrees(np.arctan2(f[1],f[0])):.1f} 下{-np.degrees(np.arcsin(f[2])):.1f}度  設定との差 {np.degrees((MR0[c].inv()*M).magnitude()):.1f}度 ばらつき {np.degrees(np.median((M.inv()*q).magnitude())):.2f}'); o.append(M)
    return o
def relag(B):   # 写真の位置が走行線に一番よく乗る時刻のずれ
    S=[]
    for c in range(NC):
        I=[im for im in good(B) if int(im.name[1])==c and gap[cx(im)[1],c]==0]
        if len(I)>=30: S.append((c,T0[[cx(im)[1] for im in I],c],np.array([im.projection_center()[:2] for im in I])))
    def cost(l):
        r=[]
        for c,t,C in S: P=base(t-l); co,s=np.cos(P[:,2]),np.sin(P[:,2]); r.append(np.hypot(P[:,0]+co*MP[c,0]-s*MP[c,1]-C[:,0],P[:,1]+s*MP[c,0]+co*MP[c,1]-C[:,1]))
        return np.median(np.concatenate(r))
    L=np.arange(-.05,.2001,.005); v=[cost(l) for l in L]; i=int(np.argmin(v)); return (float(L[i]),v[i],cost(lag)) if S and 0<i<len(L)-1 else (lag,cost(lag) if S else np.nan,np.nan)
STAT={}
def ba(B,sxy,sz,ri,it,TH,sc):
    pr=[]
    for im in B.images.values():
        if not im.has_pose: continue
        c,k=cx(im); p=pc.PosePrior(); p.position=cen(k,c); s=sxy+.6*gap[k,c]; p.position_covariance=np.diag([s*s,s*s,sz**2]); p.coordinate_system=pc.PosePriorCoordinateSystem.CARTESIAN; p.corr_data_id=im.data_id; p.pose_prior_id=im.image_id; pr.append(p)
    o=pc.BundleAdjustmentOptions(); o.refine_focal_length=o.refine_extra_params=o.refine_principal_point=ri; o.print_summary=False; o.ceres.loss_function_type=pc.LossFunctionType.SOFT_L1; o.ceres.loss_function_scale=sc; o.ceres.solver_options.max_num_iterations=it; o.ceres.solver_options.num_threads=min(12,os.cpu_count() or 8)
    q=pc.PosePriorBundleAdjustmentOptions(); q.alignment_ransac.max_error=.5; q.alignment_ransac.max_num_trials=1000; q.ceres.prior_position_loss_function_type=pc.LossFunctionType.CAUCHY; g=pc.BundleAdjustmentConfig(); [g.add_image(i.image_id) for i in B.images.values() if i.has_pose]; pc.create_pose_prior_bundle_adjuster(o,q,g,pr,B).solve(); E=[[] for _ in range(NC)]; Dd=[[] for _ in range(NC)]
    for im in list(B.images.values()):
        if not im.has_pose: continue
        idx=[k for k,p in enumerate(im.points2D) if p.has_point3D()]
        if not idx: continue
        w=im.cam_from_world(); X_=np.array([B.points3D[im.points2D[k].point3D_id].xyz for k in idx])@w.rotation.matrix().T+w.translation; e=np.linalg.norm(np.asarray(B.cameras[im.camera_id].img_from_cam(X_)).reshape(-1,2)-np.array([im.points2D[k].xy for k in idx]),axis=1); c,k0=cx(im); E[c].append(e); Dd[c].append(np.linalg.norm(im.projection_center()-cen(k0,c)))
        for k,v in zip(idx,e):
            if not v<TH and im.points2D[k].has_point3D(): B.delete_observation(im.image_id,k)
    d=np.concatenate([np.array(q) for q in Dd]); STAT.update(px=float(np.nanmedian(np.concatenate([x for e in E for x in e]))),d50=float(np.median(d)),d90=float(np.percentile(d,90))); print('   ずれ px',[round(float(np.nanmedian(np.concatenate(e))),2) if e else None for e in E],'点',len(B.points3D),'走行線との差 cm 50/90%% %.1f/%.1f'%(100*STAT['d50'],100*STAT['d90']),'%.0f秒'%(time.time()-t0),flush=True)
def reset(B):   # 大きく外れた写真は、走行線からの見当へ戻す
    P,bad={},0; I={im.name:im for im in good(B)} if B else {}
    for n in ids:
        c,k=int(n[1]),int(n[3:8]); R0=bR(k,c)*MR[c]; im=I.get(n)
        if im is not None:
            R=Ro.from_matrix(im.cam_from_world().rotation.matrix()).inv(); C=im.projection_center()
            if (R0.inv()*R).magnitude()<np.radians(8) and np.linalg.norm(C-cen(k,c))<.4+gap[k,c]: P[n]=(R,C); continue
        P[n]=(R0,cen(k,c)); bad+=1
    if B: print('   見当へ戻した写真',bad,'/',len(ids),flush=True)
    return P
poses=reset(None); RD=[(6,3,.03,.006,False,25,5,2.),(3,1.5,.05,.01,True,25,3,2.)]; r=0; again=False
while r<len(RD):
    px,an,sxy,sz,ri,it,TH,sc=RD[r]; write(poses,G+'m0'); o=pc.IncrementalPipelineOptions(); T=o.triangulation; T.create_max_angle_error=T.continue_max_angle_error=an; T.merge_max_reproj_error=T.complete_max_reproj_error=px; T.min_angle=1.; o.mapper.filter_max_reproj_error=px; o.ba_global_max_num_iterations=1; o.ba_global_max_refinements=1; o.extract_colors=r==len(RD)-1; os.makedirs(G+'tri',exist_ok=True)
    B=pc.triangulate_points(pc.Reconstruction(G+'m0'),DB,G+'input',G+'tri',options=o,refine_intrinsics=False); print(f'回{r+1} 点 {len(B.points3D)} ずれ {B.compute_mean_reprojection_error():.2f} px {time.time()-t0:.0f}秒',flush=True); ba(B,sxy,sz,ri,it,TH,sc); MR=mount(B)
    for ci,c in c2.items(): lens[c]=B.cameras[ci].params.tolist()
    l,v,v0=relag(B); print('   写真の時刻の遅れ %.0f ms が最も合う (設定 %.0f ms、差の中央 %.1f → %.1f cm)'%(1e3*l,1e3*lag,100*v0,100*v),flush=True); STAT['lag_best']=l
    if r==0 and not again and abs(l-lag)>=.02 and v<.8*v0: print('   時刻のずれを直して、やり直します'); setlag(l); again=True; poses=reset(None); continue
    poses=reset(B); r+=1
bad=[]
for im in list(B.images.values()):
    if not im.has_pose: continue
    c,k=cx(im); R=Ro.from_matrix(im.cam_from_world().rotation.matrix()).inv(); d=np.linalg.norm(im.projection_center()-cen(k,c))
    if im.num_points3D<40 or np.degrees(((bR(k,c)*MR[c]).inv()*R).magnitude())>4.5 or d>.35+.6*gap[k,c]: bad.append(im.frame_id)
[B.deregister_frame(f) for f in set(bad)]; [B.delete_point3D(i) for i in [i for i,p in B.points3D.items() if p.track.length()<3]]; reg=[B.images[i] for i in B.reg_image_ids()]
if len(reg)<50: sys.exit(f'位置が決まった写真が {len(reg)} 枚しかありません。取り付け(rig)、走行線、車体の隠し方を確かめてください')
P=np.array([p.xyz for p in B.points3D.values()]); C=np.array([im.projection_center() for im in reg]); from scipy.spatial import cKDTree; m=(cKDTree(C[:,:2]).query(P[:,:2])[0]<2)&(abs(P[:,2])<.12); h,e=np.histogram(P[m,2],np.arange(-.12,.1201,.01)); fz=float(e[h.argmax()]+.005)
os.makedirs(G+'baD',exist_ok=True); B.write_binary(G+'baD'); open(G+'used.txt','w',newline='\n').write('\n'.join(sorted(im.name for im in reg))); STAT.update(share=len(reg)/len(ids),floor_z=fz,lag=lag,n=len(reg),lens={CN[c]:lens[c] for c in range(NC)}); json.dump(STAT,open(G+'lidar_fit.json','w',encoding='utf8'),indent=1); print('使う写真',len(reg),'/',len(ids),'点',len(B.points3D),'床の高さ %.0f cm'%(100*fz))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; q=(P[:,2]>.03)&(P[:,2]<.6); fig,ax=plt.subplots(figsize=(12,10)); ax.scatter(P[q,0],P[q,1],c=P[q,2],s=2,cmap='turbo'); ax.plot(X,Y,'-',c='.6',lw=.6); ax.plot(C[:,0],C[:,1],'r.',ms=2); lo,hi=C.min(0)-3,C.max(0)+3; ax.set_xlim(lo[0],hi[0]); ax.set_ylim(lo[1],hi[1]); ax.set_aspect('equal'); plt.tight_layout(); plt.savefig(G+'diag.png',dpi=60)
if STAT['d50']>.10: sys.exit('走行線との差が中央 %.0f cm あります(目安 10 cm 以下)。走行線がゆがんでいるか、取り付けの値が違います'%(100*STAT['d50']))
