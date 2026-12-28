"""位置の仕上げ。前カメラは床から一定の高さを走る、という条件だけを足す(自己位置の記録は使わない)。python ba.py <作業フォルダ> <入力> <出力> <内部値も直す0/1> [カメラの高さm] """
import sys,os,json,time,numpy as np,pycolmap as pc
os.chdir(sys.argv[1]); src,out,ri=sys.argv[2],sys.argv[3],sys.argv[4]=='1'; h=float(sys.argv[5]) if len(sys.argv)>5 else None; B=pc.Reconstruction(src); cam=lambda im:int(im.name[1]); reg=lambda:{i:B.images[i] for i in B.reg_image_ids()}; ref=lambda:[im for im in reg().values() if cam(im)==0]
def stat(t):
    e={}; l=[]
    for im in reg().values():
        P=[p for p in im.points2D if p.has_point3D()]; l.append(len(P))
        if len(P)<3: continue
        w=im.cam_from_world(); q=np.asarray(B.cameras[im.camera_id].img_from_cam(np.array([B.points3D[p.point3D_id].xyz for p in P])@w.rotation.matrix().T+w.translation)); e.setdefault(cam(im),[]).append(np.linalg.norm(q-np.array([p.xy for p in P]),axis=1))
    C=np.array([im.projection_center() for im in ref()]); print(t,'写真',len(reg()),'ずれ px',{c:round(float(np.nanmedian(np.concatenate(v))),2) for c,v in sorted(e.items())},'点/枚',np.percentile(l,[5,50]),'高さのばらつき cm %.1f'%(100*C[:,2].std()),'広さ m',np.ptp(C,0).round(2),flush=True)
def level():   # 前カメラの通った面を水平にする。上向きは写真の上
    C=np.array([im.projection_center() for im in ref()]); U=np.mean([-im.cam_from_world().rotation.matrix()[1] for im in ref()],0); w=np.ones(len(C))
    for _ in range(50): m=np.average(C,0,w); u=np.linalg.svd((C-m)*np.sqrt(w)[:,None],full_matrices=False)[2][2]; w=1/np.maximum(abs((C-m)@u),1e-3)
    u=u if u@U>0 else -u; a=np.cross(u,[1.,0,0]); a/=np.linalg.norm(a); Q=np.stack([np.cross(a,u),a,u]); Q[0]=np.cross(Q[1],Q[2]); B.transform(pc.Sim3d(1.,pc.Rotation3d(Q),-Q@m)); return np.degrees(np.arccos(np.clip(u@U/np.linalg.norm(U),-1,1)))
print('通った面と写真の上の差 %.1f度'%level()); stat('水平化後')
def floor():   # 床の点: 走った線の近くで、下にある点が一番集まる高さ
    X=np.array([p.xyz for p in B.points3D.values() if p.track.length()>=3]); C=np.array([im.projection_center() for im in ref()]); from scipy.spatial import cKDTree; d=cKDTree(C[:,:2]).query(X[:,:2])[0]; s=np.ptp(C[:,:2],0).max(); z=X[(d<.12*s)&(X[:,2]<-.002*s)&(X[:,2]>-.12*s),2]; H,e=np.histogram(z,160); H=np.convolve(H,np.ones(5),'same'); k=H.argmax(); q=(e[k]+e[k+1])/2; z=z[abs(z-q)<.006*s]; return np.median(z),len(z)
f,n=floor(); print('床までの高さ %.3f (点 %d)'%(-f,n))
if h and n>300: B.transform(pc.Sim3d(h/-f,pc.Rotation3d(),np.zeros(3))); print('縮尺 x%.4f'%(h/-f))
sd=np.array([im.projection_center() for im in ref()])[:,2].std(); STG=[(3.,b,sd>.05 and ri) for b in (.6,.2,.07,.03) if b<2*sd]+[(1.,.03,False),(1.,.006,ri),(1.,.006,ri)]; STG=[(1.,.03,True),(1.,.02,True),(1.,.01,True),(1.,.01,True)] if os.environ.get('LOOSE') else STG; TH=[25,10,6,4] if os.environ.get('LOOSE') else [6]*(len(STG)-2)+[4,4]; rj=np.random.default_rng(0)
for st,(a,b,r) in enumerate(STG):
    level(); pr=[]
    for i,im in reg().items():
        if cam(im): continue
        c=im.projection_center(); p=pc.PosePrior(); p.position=np.array([c[0],c[1],rj.uniform(-.004,.004)]); p.position_covariance=np.diag([a*a,a*a,b*b]); p.coordinate_system=pc.PosePriorCoordinateSystem.CARTESIAN; p.corr_data_id=im.data_id; p.pose_prior_id=i; pr.append(p)
    o=pc.BundleAdjustmentOptions(); o.refine_focal_length=o.refine_extra_params=o.refine_principal_point=r; o.refine_sensor_from_rig=True; o.refine_rig_from_world=True; o.print_summary=False; o.ceres.loss_function_type=pc.LossFunctionType.SOFT_L1; o.ceres.loss_function_scale=1.; o.ceres.solver_options.max_num_iterations=40; o.ceres.solver_options.num_threads=8
    q=pc.PosePriorBundleAdjustmentOptions(); q.alignment_ransac.max_error=.5; q.alignment_ransac.max_num_trials=2000; q.ceres.prior_position_loss_function_type=pc.LossFunctionType.CAUCHY; cfg=pc.BundleAdjustmentConfig(); [cfg.add_image(i) for i in B.reg_image_ids()]; t0=time.time(); pc.create_pose_prior_bundle_adjuster(o,q,cfg,pr,B).solve(); stat('段 %d %.0fs'%(st,time.time()-t0)); n=0
    for im in list(reg().values()):
        w=im.cam_from_world(); idx=[k for k,p in enumerate(im.points2D) if p.has_point3D()]
        if not idx: continue
        e=np.linalg.norm(np.asarray(B.cameras[im.camera_id].img_from_cam(np.array([B.points3D[im.points2D[k].point3D_id].xyz for k in idx])@w.rotation.matrix().T+w.translation))-np.array([im.points2D[k].xy for k in idx]),axis=1)
        for k,v in zip(idx,e):
            if not v<TH[st] and im.points2D[k].has_point3D(): B.delete_observation(im.image_id,k); n+=1
# 点が少ない時刻は捨てる
K={}
for im in reg().values(): K.setdefault(im.frame_id,[]).append(sum(p.has_point3D() for p in im.points2D))
bad=[f_ for f_,v in K.items() if sum(v)<15*len(v)**.5]
for f_ in bad: B.deregister_frame(f_)
for i in [i for i,p in B.points3D.items() if p.track.length()<3]: B.delete_point3D(i)
f,n=floor(); print('床までの高さ %.3f (点 %d)'%(-f,n),'捨てた時刻',len(bad)); s=h/-f if h else 1.; B.transform(pc.Sim3d(s,pc.Rotation3d(),np.array([0,0,-f*s]))); stat('仕上がり')
for r in B.rigs.values():
    for s_ in r.non_ref_sensors: print('  取り付け',np.round(r.sensor_from_rig(s_).inverse().translation,3))
[print('  ',x.camera_id,np.round(x.params,3).tolist()) for x in B.cameras.values()]; os.makedirs(out,exist_ok=True); B.write_binary(out); open('used.txt','w',newline='\n').write('\n'.join(sorted(im.name for im in reg().values())))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
C=np.array([im.projection_center() for im in ref()]); P=np.array([p.xyz for p in B.points3D.values() if p.track.length()>=4]); fig,ax=plt.subplots(1,2,figsize=(20,9)); m=(P[:,2]>-.3)&(P[:,2]<1); ax[0].scatter(P[m,0],P[m,1],c=P[m,2],s=2,cmap='turbo',vmin=-.1,vmax=.6); ax[0].plot(*C[:,:2].T,'k.',ms=2); lo,hi=C.min(0)-2,C.max(0)+2; ax[0].set_xlim(lo[0],hi[0]); ax[0].set_ylim(lo[1],hi[1]); ax[0].set_aspect('equal'); ax[1].hist(P[:,2],200,range=(-.5,3)); plt.savefig('diag.png',dpi=55)
