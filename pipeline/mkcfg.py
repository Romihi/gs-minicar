"""画面や手元の値から、courses/local_<名前>.json を作る。  from mkcfg import make"""
import os,re,json,numpy as np; from scipy.spatial.transform import Rotation as Ro
RT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 狭い: 写真だけで位置を出す。広い: LiDAR の走行線を初期値にし、学習の予定表を12倍に延ばす(presets.json)
PRESET=json.load(open(RT+'/pipeline/presets.json',encoding='utf8'))['presets']
def make(name,mode,data,rig,cams=None,traj=None,steps=None,train_x=None,unit_m=1.,hide_people=True,overwrite=False):
    """rig: rigs/*.json の中身。cams: 使うカメラ(先頭が前向き)。返り: 書いたファイル"""
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,40}',name): raise ValueError('名前は英数字と _ - だけにしてください')
    if mode not in PRESET: raise ValueError('コースの広さは narrow か wide です')
    if not os.path.isfile(os.path.join(data,'manifest.json')): raise ValueError(f'録画(manifest.json のあるフォルダ)がありません: {data}')
    P=PRESET[mode]; cams=list(cams or rig['cams']); W,H=rig['size']; R={}
    if not cams: raise ValueError('使うカメラを1つ以上選んでください')
    for c in cams:
        if c not in rig['cams']: raise ValueError(f'取り付けの設定に {c} がありません')
    if abs(rig['cams'][cams[0]]['yaw_deg'])>30: raise ValueError('先頭のカメラは前向きの物にしてください')
    if mode=='wide' and not traj: raise ValueError('広いコースは、走行線(走行後に作った地図の CSV)か、録画の自己位置が要ります')
    if mode=='wide' and traj!='record' and not os.path.isfile(traj): raise ValueError(f'走行線がありません: {traj}')
    F=np.array([[0,-1,0],[0,0,-1],[1,0,0]]).T; q=lambda r:(Ro.from_matrix(Ro.from_euler('zy',[r['yaw_deg'],r['pitch_deg']],degrees=True).as_matrix()@F)*Ro.from_euler('z',r.get('roll_deg',0),degrees=True))
    a=rig['cams'][cams[0]]; A=q(a); mt={}
    for c in cams[1:]:
        b=rig['cams'][c]; B=q(b); r=(B.inv()*A).as_quat(); t=B.inv().apply(np.array(a['pos_m'])-np.array(b['pos_m'])); mt[c]=dict(rotation_wxyz=[round(float(v),6) for v in(r[3],*r[:3])],translation_m=[round(float(v),6) for v in t])
    V=[]
    for i,c in enumerate(cams): V+=[f'{i}:-22:0',f'{i}:22:0'] if i==0 or len(cams)==1 else [f'{i}:0:0']
    k=min(rig['cams'][cams[0]]['lens'][0]/263.,W/480.);   # 切り出しの大きさは前カメラの焦点距離に合わせる(写真の細かさを落とさない)
    cf=dict(name=name,mode=mode,data=os.path.abspath(data).replace('\\','/'),cams=cams,size=[W,H],steps=int(steps or P['steps']),body=[i for i,c in enumerate(cams) if rig['cams'][c].get('body_visible',True)],body_poly={c:rig['cams'][c]['body'] for c in cams if rig['cams'][c].get('body')},lens=[rig['cams'][c]['lens'] for c in cams],mount=mt,crop=[int(round(v*k/16)*16) for v in(384,240)]+[round(225*k)],crop_views=V,unit_m=float(unit_m),wall_height_m=[.05,.25],max_range_m=P['max_range_m'],floor_at_z0=True,floor_z=0.,train_x=int(train_x or P['train_x']),hide_people=bool(hide_people))
    if mode=='wide': cf.update(traj=traj if traj=='record' else os.path.abspath(traj).replace('\\','/'),cam_lag_s=rig.get('cam_lag_s',0.),rig={c:{k:rig['cams'][c].get(k,0) for k in('pos_m','yaw_deg','pitch_deg','roll_deg')} for c in cams},unit_source='走行線の座標(m)')
    f=f'{RT}/courses/local_{name}.json'
    if not overwrite and (os.path.exists(f) or os.path.exists(f'{RT}/work/{name}')): raise ValueError(f'{name} はもうあります。別の名前にしてください')
    json.dump(cf,open(f,'w',encoding='utf8'),ensure_ascii=False,indent=1); return f
