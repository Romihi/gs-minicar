"""1台カメラ用。一周で傾きがたまって閉じない形を、平らな床の上を走った形へ戻す。各写真の「上」をそろえ、高さを0にしてから点を計算し直す。python flatten.py <作業フォルダ> <入力> <出力>"""
import sys,os,numpy as np,pycolmap as pc; os.chdir(sys.argv[1]); B=pc.Reconstruction(sys.argv[2]); I=sorted((B.images[i] for i in B.reg_image_ids()),key=lambda i:i.name); C=np.array([i.projection_center() for i in I]); R=np.array([i.cam_from_world().rotation.matrix() for i in I]); m=C.mean(0); n=np.linalg.svd(C-m,full_matrices=False)[2][2]; n*=np.sign(n@(-R[:,1]).mean(0)); g=-np.eye(3)[1]
from scipy.spatial import cKDTree
# 近くの走行点に合わせた局所の面の向き = その場所での本当の上。カメラから見た上 g は全部の写真で同じはず
seq=np.array([int(i.name[3:8]) for i in I]); jump=np.linalg.norm(np.diff(C,axis=0),axis=1); L=[]
for k in range(len(I)):
    q=abs(seq-seq[k])<=6; X=C[q]; d=np.linalg.svd(X-X.mean(0),full_matrices=False)[2][0]; L.append(d*np.sign(d@R[k][2]))
L=np.array(L); f=np.einsum('nij,nj->ni',R,L)   # 進む向きを、カメラから見た向きで。上はこれに直交する
f0=np.median(f,0); f0/=np.linalg.norm(f0); a=g-(g@f0)*f0; g=a/np.linalg.norm(a); print('カメラから見た上',g.round(3),'下向き角 %.1f'%np.degrees(np.arcsin(-g[2])),'進む向きのばらつき 度 %.1f'%np.degrees(np.median(np.arccos(np.clip(f@f0,-1,1)))))
up=np.einsum('nji,j->ni',R,g); e1=np.linalg.svd(C-m,full_matrices=False)[2][0]; Q=np.stack([e1,np.cross(n,e1),n]); up=up@Q.T; Rn=np.array([r@Q.T for r in R]); X=(C-m)@Q.T; print('局所の上と全体の上の差 度',np.degrees(np.percentile(np.arccos(np.clip(up[:,2],-1,1)),[50,90,100])).round(1)); out=[]
for k in range(len(I)):
    v=np.cross([0,0,1.],up[k]); s=np.linalg.norm(v); c=up[k][2]; K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]); A=np.eye(3)+K+K@K/(1+c); r=Rn[k]@A   # z -> 局所の上
    p=np.array([X[k][0],X[k][1],0]); T=pc.Rigid3d(pc.Rotation3d(r),-r@p); B.frames[I[k].frame_id].set_cam_from_world(I[k].camera_id,T)
os.makedirs(sys.argv[3],exist_ok=True); [B.delete_point3D(i) for i in list(B.points3D)]; B.write_binary(sys.argv[3]); print('書き出し',len(I))
