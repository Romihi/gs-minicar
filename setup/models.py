"""使うAIモデルを、試した版で取る。python models.py <Depth Anything の置き場所>"""
import sys,os,hashlib
from huggingface_hub import snapshot_download as get
P=dict(allow_patterns=['*.json','*.txt','*.safetensors'])
for r,v in (('facebook/sam2.1-hiera-small','ee5bba1d82bb8749febdf90f45e84b687142ba03'),('IDEA-Research/grounding-dino-tiny','a2bb814dd30d776dcf7e30523b00659f4f141c71')): get(r,revision=v,**P); print(r,'OK')
d=sys.argv[1]; f=d+'/model.safetensors'
if not os.path.exists(f): get('depth-anything/Depth-Anything-V2-Small-hf',revision='5426e4f0f36572d16453bbda7a8389317b1bef99',local_dir=d,**P)
h=hashlib.sha256(open(f,'rb').read()).hexdigest(); assert h=='3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70','Depth Anything V2 Small の中身が、試した版と違います: '+h; print('Depth-Anything-V2-Small-hf OK')
