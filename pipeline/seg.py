"""text-prompted boxes (Grounding DINO tiny) -> SAM 2.1 small masks. usage: seg.py img_dir out_dir [every_n]"""
import sys,os,json,time,numpy as np,torch
from PIL import Image
from scipy.ndimage import binary_dilation
from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection,Sam2Model,Sam2Processor
src,out=sys.argv[1:3]; ev=int(sys.argv[3]) if len(sys.argv)>3 else 1; os.makedirs(out,exist_ok=True); D='cuda'; torch.cuda.set_per_process_memory_fraction(min(1.,2.6e9/torch.cuda.get_device_properties(0).total_memory))
g='IDEA-Research/grounding-dino-tiny'; s='facebook/sam2.1-hiera-small'
rg,rs='a2bb814dd30d776dcf7e30523b00659f4f141c71','ee5bba1d82bb8749febdf90f45e84b687142ba03'; gp=AutoProcessor.from_pretrained(g,revision=rg); gm=AutoModelForZeroShotObjectDetection.from_pretrained(g,revision=rg).to(D).half().eval(); sp=Sam2Processor.from_pretrained(s,revision=rs); sm=Sam2Model.from_pretrained(s,revision=rs).to(D).half().eval()
USED=set(open(sys.argv[4]).read().split()); N=[n for n in sorted(os.listdir(src))[::ev] if n in USED and not os.path.exists(out+'/'+n)]; T='person. toy car.'; info={}; t0=time.time(); BS=2
for k in range(0,len(N),BS):
    nm=N[k:k+BS]; im=[Image.open(f'{src}/{n}').convert('RGB') for n in nm]; W,H=im[0].size; big=[i.resize((W*2,H*2),3) for i in im]
    with torch.no_grad(),torch.autocast('cuda',torch.float16):
        q=gp(images=big,text=[T]*len(big),return_tensors='pt',size=dict(shortest_edge=480,longest_edge=960)).to(D); q['pixel_values']=q['pixel_values'].half(); o=gm(**q)
    o.logits=o.logits.float(); o.pred_boxes=o.pred_boxes.float()
    R=gp.post_process_grounded_object_detection(o,q.input_ids,threshold=.27,text_threshold=.25,target_sizes=[(H*2,W*2)]*len(big))
    if k%50==0: print(k,'%.0fs'%(time.time()-t0),'GB %.1f'%(torch.cuda.max_memory_reserved()/1e9),flush=True)
    for n,b,r in zip(nm,big,R):
        lab=r.get('text_labels',r['labels']); keep=[i for i,(x,l) in enumerate(zip(r['boxes'].tolist(),lab)) if (x[2]-x[0])*(x[3]-x[1])<.5*W*H*4 and l and not any(w in l for w in('orange','duct','tube'))]
        m=np.zeros((H*2,W*2),bool); info[n]=[(lab[i],round(float(r['scores'][i]),2),[round(v/2) for v in r['boxes'][i].tolist()]) for i in keep]
        if keep:
            q=sp(images=b,input_boxes=[[r['boxes'][i].tolist() for i in keep]],return_tensors='pt').to(D); q['pixel_values']=q['pixel_values'].half()
            with torch.no_grad(),torch.autocast('cuda',torch.float16): o=sm(**q,multimask_output=False)
            m=(sp.post_process_masks(o.pred_masks.float().cpu(),q['original_sizes'].cpu())[0][:,0]>0).numpy(); ok=[k for k in range(len(m)) if m[k].any()]; info[n]=[info[n][k] for k in ok]; m=m[ok].any(0) if ok else np.zeros((H*2,W*2),bool)
        m=np.asarray(Image.fromarray(m).resize((W,H),Image.BOX).convert('L'))>40; m=binary_dilation(m,iterations=3)
        Image.fromarray((m*255).astype(np.uint8)).save(f'{out}/{n}')
json.dump(info,open(out.rstrip('/')+'.json','w')); print(len(N),'images %.0fs'%(time.time()-t0),'peak GB %.1f'%(torch.cuda.max_memory_allocated()/1e9))
