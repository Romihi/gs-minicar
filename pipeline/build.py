"""コース1つ分をまとめて作る。python build.py courses/<名前>.json
前提: work/<名前>/ に poses.npz と depth.npz(README参照)。出力: work/<名前>/walls.json, map.png, map.yaml, report.json。正解は使わない。"""
import sys,json,os,subprocess,numpy as np
from PIL import Image
from walls import *
f=os.path.abspath(sys.argv[1]); H=os.path.dirname(os.path.dirname(f)); cf=json.load(open(f,encoding='utf8')); D=f"{H}/work/{cf['name']}"
subprocess.run([sys.executable,os.path.dirname(os.path.abspath(__file__))+'/rays.py',f],check=True)
z=dict(np.load(D+'/rays.npz')); hb=cf['wall_height_m']; r0=build(z,hb); r=clean(r0,z); G=r['G']; r.update({k:r['wall'][r['src']==i] for i,k in enumerate(('both','model_only','depth_only','linked'))}); r['cal']=r0['cal']; n=len(z['path']); A,B=[build(z,hb,s,cal=False)['D'] for s in(np.arange(n)<n//2,np.arange(n)>=n//2)]
d=np.r_[cKDTree(B).query(A)[0],cKDTree(A).query(B)[0]]; W=r['wall']; rep=dict(course=cf['name'],unit_m=cf['unit_m'],unit_source=cf['unit_source'],camera_height_m=[round(float(h),3) for h in z['hs']],depth_correction=[[round(float(v),3) for v in q[1:]] for q in r['cal']],share_confirmed=round(len(r['both'])/len(W),3),share_check=round(1-len(r['both'])/len(W),3),driven_line_on_wall=round(float(np.mean(cKDTree(W).query(z['path'])[0]<.08)),4),halves_disagree_over_15cm=round(float(np.mean(d>.15)),3))
json.dump(dict(unit='m',map_from_model=z['M'].tolist(),confirmed=r['both'].round(3).tolist(),check_model_only=r['model_only'].round(3).tolist(),check_depth_only=r['depth_only'].round(3).tolist(),check_linked=r['linked'].round(3).tolist()),open(D+'/walls.json','w')); json.dump(rep,open(D+'/report.json','w',encoding='utf8'),ensure_ascii=False,indent=1)
im=np.full(r['free'].shape,205,'u1'); im[r['free']]=254
for k in('both','model_only','depth_only','linked'): P=r[k]; im[((P[:,1]-G.lo[1])/RS).astype(int),((P[:,0]-G.lo[0])/RS).astype(int)]=0
Image.fromarray(im[::-1]).save(D+'/map.png'); open(D+'/map.yaml','w').write(f'image: map.png\nresolution: {RS}\norigin: [{G.lo[0]:.4f}, {G.lo[1]:.4f}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n'); print(json.dumps(rep,ensure_ascii=False))
