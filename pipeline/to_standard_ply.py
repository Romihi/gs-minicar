"""InstantGS PLY (int8 f_rest + shared exponent per 32 splats) -> standard float32 3DGS PLY.
usage: python to_standard_ply.py in.ply out.ply"""
import sys, numpy as np
T={'float':'<f4','char':'i1'}
def read(path):
    b=open(path,'rb').read(); e=b.index(b'end_header\n')+11; els=[]
    for l in b[:e].decode().splitlines():
        w=l.split()
        if w[0]=='element': els.append((w[1],int(w[2]),[]))
        elif w[0]=='property': els[-1][2].append((w[2],T[w[1]]))
    out={}
    for n,c,d in els:
        d=np.dtype(d); out[n]=np.frombuffer(b,d,c,e); e+=c*d.itemsize
    assert e==len(b); return out
if __name__=='__main__':
    p=read(sys.argv[1]); v=p['vertex']; names=v.dtype.names; n=len(v)
    out=np.zeros(n,[(k,'<f4') for k in names])
    for k in names:
        out[k]=v[k] if v.dtype[k].kind=='f' else np.ldexp(v[k].astype('<f4'),p['f_rest_exponent'][k].astype(int)[np.arange(n)//32])
    with open(sys.argv[2],'wb') as f:
        f.write(('ply\nformat binary_little_endian 1.0\nelement vertex %d\n'%n+''.join(f'property float {k}\n' for k in names)+'end_header\n').encode()); f.write(out.tobytes())
    print(n,'splats; |f_rest| max',max(np.abs(out[k]).max() for k in names if k.startswith('f_rest')))
