"""写真 -> 奥行き (Depth Anything V2)。どのコースも同じ。python depth.py work/<名前> <モデルのフォルダ>"""
import sys,os,numpy as np,torch
from PIL import Image
from transformers import AutoModelForDepthEstimation
from concurrent.futures import ThreadPoolExecutor
D,M=sys.argv[1:3]; z=np.load(D+'/poses.npz'); W=322; f0=161.; YW=(-35,0,35); t=lambda a:torch.tensor(np.asarray(a),dtype=torch.float32).cuda(); gs=torch.nn.functional.grid_sample
def rot(y): y=np.radians(-y); return np.array([[np.cos(y),0,np.sin(y)],[0,1,0],[-np.sin(y),0,np.cos(y)]])
u,v=np.meshgrid(np.arange(W)+.5-W/2,np.arange(W)+.5-W/2); d=np.stack([u/f0,v/f0,np.ones_like(u)],-1); G=[];MK=[]
for c,((fx,fy,cx,cy,*k),(w,h)) in enumerate(zip(z['K'],z['size'])):
    g=[]
    for y in YW: q=d@rot(y); r=np.hypot(q[...,0],q[...,1])+1e-9; th=np.arctan2(r,q[...,2]); rd=th*(1+k[0]*th**2+k[1]*th**4+k[2]*th**6+k[3]*th**8); g.append(np.stack([(fx*q[...,0]/r*rd+cx)/(w/2)-1,(fy*q[...,1]/r*rd+cy)/(h/2)-1],-1))
    G.append(t(np.array(g))); MK.append((gs((t(z[f'mask{c}'])/255)[None,None].expand(3,-1,-1,-1),G[c],align_corners=False)[:,0]>.99)[:,::2,::2].cpu().numpy())
net=AutoModelForDepthEstimation.from_pretrained(M).cuda().eval().half(); mu=t([.485,.456,.406])[None,:,None,None]; sd=t([.229,.224,.225])[None,:,None,None]; O=[]
with torch.no_grad(),ThreadPoolExecutor(6) as ex:
    for c,a in zip(z['cam'],ex.map(lambda f:np.asarray(Image.open(os.path.join(D,f)).convert('RGB')),z['img'])):
        x=gs((t(a).permute(2,0,1)[None]/255).expand(3,-1,-1,-1),G[c],mode='bicubic',align_corners=False).clamp(0,1); q=net(((torch.nn.functional.interpolate(x,(518,518),mode='bicubic')-mu)/sd).half()).predicted_depth.float(); O.append(torch.nn.functional.interpolate(q[:,None],(161,161),mode='area')[:,0].cpu().numpy().astype('f2'))
np.savez(D+'/depth.npz',Q=np.array(O),MK=np.array(MK),YW=YW,f=f0/2); print('depth',D,len(O))
