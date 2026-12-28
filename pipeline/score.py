"""隠した画素(車体、人、他の車)を除いて画質を測る。python score.py <InstantGSの出力> <切り出した学習データ d_m> <結果.json>
InstantGS の results.json は隠した画素も数えるので、低く出る。試験用の写真(名前順で8枚に1枚)だけを使う"""
import sys,glob,os,json,numpy as np,cv2
O,D,J=sys.argv[1:]; G=sorted(glob.glob(O+'/test/*/gt/*.png')); N=sorted(os.listdir(D+'/images'))[::8]; assert G and len(G)==len(N),(len(G),len(N)); P=[]; F=[]
for g,n in zip(G,N):
    a=cv2.imread(g).astype('f8'); b=cv2.imread(g.replace('/gt/','/renders/')).astype('f8'); assert np.abs(a-cv2.imread(f'{D}/images/{n}')).mean()<2,('写真の順番が合いません',n)
    k=cv2.imread(f'{D}/mask/{n}',0)==0; F.append(1-k.mean())
    if k.sum()>=100: P.append(-10*np.log10((((a-b)[k]/255)**2).mean()))
r=dict(psnr_visible=round(float(np.mean(P)),2),images=len(P),hidden_share=round(float(np.mean(F)),3)); json.dump(r,open(J,'w')); print('見える所だけの画質 %.2f dB (%d枚、隠した割合 %.2f)'%(r['psnr_visible'],r['images'],r['hidden_share']))
