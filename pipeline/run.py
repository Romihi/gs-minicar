"""録画から3Dまでの進行役(Windows でも Linux でも)。計算だけの段はこの Python で、GPU の段は Linux(Windows では WSL)で動かす。
python pipeline/run.py <courses/名前.json> [始める段] [終わる段] [--stdin-stop]     段の一覧は --list、環境の点検は --check
設定作り --make <値.json>(mkcfg.make の引数)。始める段に resume と書くと、終わっていない段から続ける
出力の行: 「=== 段」「--- 段 秒」「PROGRESS 済 全部」「RESULT {...}」。--stdin-stop を付けると、標準入力(パイプ)が閉じるか何か書かれた時に、動かしている物を全部止めて終わる
環境変数: GSM_HOME(Linux 側の環境の場所)  GSM_WSL(WSL の名前)"""
import sys,os,json,subprocess as sp,threading,time,re,shutil,signal
RT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); WIN=os.name=='nt'; DIST=os.environ.get('GSM_WSL','Ubuntu-24.04'); W_=['wsl','-d',DIST,'-e'] if WIN else []
NAMES={k:v[0] for k,v in json.load(open(RT+'/pipeline/presets.json',encoding='utf8'))['steps'].items()}
STEPS=list(NAMES); CORE='check'   # 3Dだけなら check まで
CUR=[None,None]; STOP=threading.Event(); LOCK=threading.Lock()
def lx(p):   # Windows のパス -> WSL のパス
    p=os.path.abspath(p).replace('\\','/'); return f'/mnt/{p[0].lower()}{p[2:]}' if WIN else p
def kill():
    STOP.set()
    with LOCK:
        p,g=CUR
        if p is None or p.poll() is not None: return
        if g and WIN: sp.run(W_+['kill','-TERM','--',f'-{g}'],stdout=sp.DEVNULL,stderr=sp.DEVNULL); time.sleep(1.5); sp.run(W_+['kill','-KILL','--',f'-{g}'],stdout=sp.DEVNULL,stderr=sp.DEVNULL)
        if WIN: sp.run(['taskkill','/PID',str(p.pid),'/T','/F'],stdout=sp.DEVNULL,stderr=sp.DEVNULL)
        else:
            try: os.killpg(p.pid,signal.SIGTERM); time.sleep(1.5); os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError: pass
NOISE=re.compile(r'^\s*$|^[IWEF]\d{8} |^\[ ?WARN|^\[\s*\d+/|Warning|bogus. expect trouble')
def go(cmd,env=None,name='',tail=25):
    if STOP.is_set(): raise SystemExit(3)
    e=dict(os.environ,PYTHONUTF8='1',PYTHONUNBUFFERED='1',MPLBACKEND='Agg'); e.update({k:str(v) for k,v in (env or {}).items()}); kw=dict(creationflags=0x08000000) if WIN else dict(start_new_session=True)   # 窓を出さない
    with LOCK: CUR[:]=[sp.Popen(cmd,cwd=RT,env=e,stdin=sp.DEVNULL,stdout=sp.PIPE,stderr=sp.STDOUT,**kw),None]
    p=CUR[0]; last=[]
    for b in p.stdout:
        s=b.decode('utf8','replace').rstrip()
        if s.startswith('PGID '): CUR[1]=int(s[5:]); STOP.is_set() and threading.Thread(target=kill).start(); continue
        last=(last+[s])[-tail:]
        if not NOISE.search(s): print(s,flush=True)
    r=p.wait(); CUR[:]=[None,None]
    if STOP.is_set(): print('止めました',flush=True); raise SystemExit(3)
    if r:
        if all(NOISE.search(s) for s in last[-3:]): print('\n'.join(last[-8:]),flush=True)
        print(f'失敗: {name} (終了コード {r})',flush=True); raise SystemExit(1)
def cpu(script,*a,**env): go([sys.executable,'-u',os.path.join(RT,script),*map(str,a)],env,script)
def gpu(line,**env):   # env.sh を読んでから動かす。組番号を先に出し、止める時は組ごと止める
    for k in('GSM_HOME','GSM_MAMBA'):
        if os.environ.get(k): env.setdefault(k,os.environ[k].replace('~','$HOME',1) if os.environ[k].startswith('~') else os.environ[k])
    x=''.join(f'export {k}="{v}"; ' for k,v in env.items()); s=f'echo "PGID $(ps -o pgid= $$ | tr -d " ")"; {x}cd "{lx(RT)}"; . ./env.sh; set -eo pipefail; {line}'
    go((W_+['setsid','-w'] if WIN else [])+['bash','-c',s],name=line.split()[1] if line.startswith('bash ') else 'Linux 側の処理')
def asked():   # 標準入力に何か来たか、閉じたか。Windows で読み待ちにすると numpy などの読み込みが止まるので、覗くだけにする
    if WIN:
        import ctypes,msvcrt; from ctypes import wintypes as w; n=w.DWORD(); return not ctypes.windll.kernel32.PeekNamedPipe(w.HANDLE(msvcrt.get_osfhandle(0)),None,0,None,ctypes.byref(n),None) or n.value>0
    import select; return bool(select.select([0],[],[],0)[0])
def main():
    A=[a for a in sys.argv[1:] if not a.startswith('--')]; O=[a for a in sys.argv[1:] if a.startswith('--')]
    if '--list' in O: print(json.dumps(NAMES,ensure_ascii=False)); return
    if '--stdin-stop' in O:
        def watch():
            while not DONE.is_set():
                if asked(): kill(); return
                time.sleep(.3)
        threading.Thread(target=watch,daemon=True).start()
    if '--check' in O: return check()
    if '--make' in O:
        from mkcfg import make
        try: print('CONFIG '+make(**json.load(open(A[0],encoding='utf8'))),flush=True)
        except (ValueError,TypeError,KeyError) as e: print(f'失敗: {e}',flush=True); raise SystemExit(1)
        return
    cf=os.path.abspath(A[0]); c=json.load(open(cf,encoding='utf8')); n=c['name']; frm=A[1] if len(A)>1 else 'prep'; to=A[2] if len(A)>2 else CORE; DN=f'{RT}/work/{n}/steps.json'; done=json.load(open(DN)) if os.path.exists(DN) else []
    if frm=='resume':
        frm=STEPS[min(max([STEPS.index(q) for q in done],default=-1)+1,len(STEPS)-1)]   # 途中の段から始めた記録でも、最後に終わった段の次から
        if STEPS.index(frm)>STEPS.index(to): frm=to
    assert frm in STEPS and to in STEPS,'段は '+' '.join(STEPS); R=f'work/{n}/recon'; rel=os.path.relpath(cf,RT).replace('\\','/'); wide=bool(c.get('traj')); V=','.join(c['crop_views']); K=','.join(map(str,c['crop'])); todo=STEPS[STEPS.index(frm):STEPS.index(to)+1]; os.makedirs(os.path.join(RT,R),exist_ok=True); os.path.exists(f'{RT}/{R}/input') and frm=='prep' and shutil.rmtree(f'{RT}/{R}/input')
    used=f'{RT}/{R}/used.txt'; sg='seg' if c.get('hide_people',True) else 'none'
    for i,s in enumerate(todo):
        t=time.time(); done=STEPS[:STEPS.index(s)]; json.dump(done,open(DN,'w')); print(f'=== {s} {NAMES[s]}',flush=True); print(f'PROGRESS {i} {len(todo)}',flush=True)
        if s=='prep':
            cpu('pipeline/prep.py',cf)
            if c.get('mask_tight'): cpu('pipeline/mask_tight.py',R,*c['mask_tight'])
        elif s=='sfm': gpu(f'bash pipeline/sfm.sh "{rel}"')
        elif s=='ba':
            shutil.rmtree(f'{RT}/{R}/baD',ignore_errors=True)
            if wide: cpu('pipeline/ba_lidar.py',cf)
            elif len(c['cams'])>1: cpu('pipeline/ba.py',R,'sfm','baD',1)
            else: cpu('pipeline/flatten.py',R,'sfm','fl0'); gpu(f'bash pipeline/retri.sh {n} fl0 fl1 60 15'); cpu('pipeline/ba.py',R,'fl1','baF',1,LOOSE=1); gpu(f'bash pipeline/retri.sh {n} baF fl2 5 3'); cpu('pipeline/ba.py',R,'fl2','baD',1)
        elif s=='gain': cpu('pipeline/gain.py',R,'baD')
        elif s=='seg':
            if sg=='none': print('設定により、人は隠しません')
            else: shutil.rmtree(f'{RT}/{R}/seg',ignore_errors=True); gpu(f'W=$GSM_HOME/data/{n}; rm -rf $W/seg; cd $W; "$PYA" $GSM_ROOT/pipeline/seg.py input seg 1 $GSM_ROOT/{R}/used.txt 2>&1 | tee seg.log | grep --line-buffered images; [ ${{PIPESTATUS[0]}} = 0 ]; cp -r seg $GSM_ROOT/{R}/seg',HF_HUB_OFFLINE=1)
        elif s=='rect': cpu('pipeline/rect.py',R,'baD',sg,'d_m',K,V)
        elif s=='train': gpu(f'bash pipeline/train.sh {n}',TRAIN_X=c.get('train_x',1))
        elif s=='check': gpu(f'"$PYA" pipeline/sheet.py {n}'); verdict(c,R)
        elif s=='depth': cpu('pipeline/export_poses.py',R,'baD'); gpu(f'"$PYA" pipeline/depth.py work/{n} "$DAV" 2>&1 | tail -2')
        elif s=='walls': cpu('pipeline/build.py',cf)
        elif s=='bev': cpu('pipeline/export_poses.py',R,'baD',STEP=1,OUT='poses_all.npz'); cpu('wall_lines/bev.py',n)
        elif s=='map': cpu('wall_lines/export_map.py',n)
        done.append(s); json.dump(done,open(DN,'w')); print(f'--- {s} {time.time()-t:.0f}秒',flush=True)
    print(f'PROGRESS {len(todo)} {len(todo)}'); print('RESULT '+json.dumps(dict(name=n,ply=os.path.abspath(f'{RT}/work/{n}/model_raw.ply'),work=os.path.abspath(f'{RT}/work/{n}')),ensure_ascii=False),flush=True)
def verdict(c,R):   # 使ってよいかの目安。数だけでは決めず、check.jpg も見る
    W=f"{RT}/work/{c['name']}"; s=json.load(open(W+'/score.json')); B=[]; nall=sum(len(open(f'{RT}/{R}/list{i}.txt').read().split()) for i in range(len(c['cams']))); nu=len(open(f'{RT}/{R}/used.txt').read().split()); ok=[]
    ok.append(('位置が決まった写真',f'{100*nu/nall:.0f}%',nu/nall>=.9)); ok.append(('学習に使っていない写真との近さ',f"{s['psnr_visible']:.1f} dB",s['psnr_visible']>=24.)); aligned=False
    if c.get('traj'): q=json.load(open(f'{RT}/{R}/lidar_fit.json')); aligned=q['d50']<=.10; ok+=[('走行線との差(中央)',f"{100*q['d50']:.1f} cm",aligned),('床の高さ',f"{100*q['floor_z']:.0f} cm",abs(q['floor_z'])<=.03)]; aligned=aligned and abs(q['floor_z'])<=.03
    else: ok.append(('座標','3Dだけの座標(地図と別)。戻すデータ作りには使えません',None))
    good=all(v is not False for *_,v in ok); [print(f"  {'OK ' if v else '-- ' if v is None else 'NG '} {a}: {b}") for a,b,v in ok]; json.dump(dict(ok=good,aligned=bool(aligned),items=[dict(name=a,value=b,ok=v) for a,b,v in ok]),open(W+'/check.json','w',encoding='utf8'),ensure_ascii=False,indent=1); print('判定:','使えます(check.jpg で実写と見比べてください)' if good else '基準に届かない項目があります',flush=True)
def check():
    bad=0
    def r(n,ok,m): nonlocal bad; bad+=not ok; print(('OK  ' if ok else 'NG  ')+n+'  '+m,flush=True)
    try: import pycolmap,cv2,scipy,matplotlib; r('計算用の Python',True,f'pycolmap {pycolmap.__version__}')
    except ImportError as e: r('計算用の Python',False,f'{e}。setup/requirements-cpu.txt を入れた Python で動かしてください')
    f=shutil.disk_usage(RT).free/2**30; r('空き容量',f>=15,f'{f:.0f} GB (15 GB 以上)')
    try: gpu('bash setup/check.sh 2>&1 | grep -v cpu | grep -E "^(OK|NG)  " || true; u=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | head -1); echo "GPU のメモリ 使用中 $u MB"')
    except SystemExit: r('Linux 側の環境',False,'動きません'); 
    print('点検が終わりました')
DONE=threading.Event()
if __name__=='__main__':
    try: main()
    finally: DONE.set()
